#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.dataset import (
    CoNLL2003Dataset,
    build_dataloader,
    build_vocabs,
    load_conll2003,
    load_glove_embeddings,
)
from src.evaluate import evaluate_model, print_report, predict_tags
from src.model import BiLSTM_CNN_CRF
from src.utils import get_device, save_checkpoint, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BiLSTM-CNN-CRF on CoNLL-2003")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--glove-path", type=Path, default=Path("data/glove.6B.100d.txt"))
    parser.add_argument(
        "--preset",
        choices=["paper"],
        default=None,
        help="Use Ma & Hovy (2016) style hyper-parameters",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--word-emb-dim", type=int, default=100)
    parser.add_argument("--char-emb-dim", type=int, default=30)
    parser.add_argument("--char-num-filters", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--word-dropout", type=float, default=0.0, help="Randomly drop word embeddings")
    parser.add_argument("--max-word-len", type=int, default=20)
    parser.add_argument("--min-word-freq", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--freeze-word-embeddings", action="store_true")
    parser.add_argument("--no-glove", action="store_true", help="Skip GloVe even if file exists")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience on dev F1")
    parser.add_argument(
        "--lr-decay",
        type=float,
        default=0.0,
        help="Multiply lr by (1 - lr_decay) when dev F1 plateaus (paper uses 0.05)",
    )
    parser.add_argument("--lr-patience", type=int, default=2, help="Epochs before lr decay")
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 20
    apply_preset(args)
    return args


def apply_preset(args: argparse.Namespace) -> None:
    if args.preset != "paper":
        return
    args.optimizer = "sgd"
    args.lr = 0.015
    args.momentum = 0.9
    args.weight_decay = 0.0
    args.epochs = 50
    if args.patience == 5:
        args.patience = 8
    args.lr_decay = 0.05
    args.lr_patience = 2
    args.min_lr = 1e-4
    args.dropout = 0.5
    args.word_dropout = 0.05
    args.freeze_word_embeddings = True
    print(
        "[preset=paper] SGD lr=0.015, momentum=0.9, frozen GloVe, "
        "word_dropout=0.05, lr_decay=0.05, epochs=50"
    )


def build_optimizer(model: BiLSTM_CNN_CRF, args: argparse.Namespace) -> torch.optim.Optimizer:
    params = filter(lambda p: p.requires_grad, model.parameters())
    if args.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    return torch.optim.Adam(
        params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return optimizer.param_groups[0]["lr"]


def train_one_epoch(
    model: BiLSTM_CNN_CRF,
    data_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_batches = 0

    for batch in tqdm(data_loader, desc="Training", leave=False):
        word_ids = batch["word_ids"].to(device)
        char_ids = batch["char_ids"].to(device)
        char_mask = batch["char_mask"].to(device)
        tags = batch["tags"].to(device)
        word_mask = batch["word_mask"].to(device)
        lengths = batch["lengths"].to(device)

        optimizer.zero_grad()
        loss = model(word_ids, char_ids, char_mask, tags, word_mask, lengths)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Using device: {device}")
    print(
        f"Optimizer={args.optimizer}, lr={args.lr}, dropout={args.dropout}, "
        f"word_dropout={args.word_dropout}, freeze_glove={args.freeze_word_embeddings}"
    )

    splits = load_conll2003(args.data_dir)
    word_vocab, char_vocab, tag_vocab = build_vocabs(
        splits["train"],
        min_word_freq=args.min_word_freq,
    )

    train_dataset = CoNLL2003Dataset(
        splits["train"], word_vocab, char_vocab, tag_vocab, max_word_len=args.max_word_len
    )
    dev_dataset = CoNLL2003Dataset(
        splits["validation"], word_vocab, char_vocab, tag_vocab, max_word_len=args.max_word_len
    )
    test_dataset = CoNLL2003Dataset(
        splits["test"], word_vocab, char_vocab, tag_vocab, max_word_len=args.max_word_len
    )

    train_loader = build_dataloader(train_dataset, args.batch_size, shuffle=True)
    dev_loader = build_dataloader(dev_dataset, args.batch_size, shuffle=False)
    test_loader = build_dataloader(test_dataset, args.batch_size, shuffle=False)

    word_embeddings = None
    if not args.no_glove:
        word_embeddings = load_glove_embeddings(args.glove_path, word_vocab, args.word_emb_dim)

    model = BiLSTM_CNN_CRF(
        word_vocab_size=len(word_vocab),
        char_vocab_size=len(char_vocab),
        tag_size=len(tag_vocab),
        word_emb_dim=args.word_emb_dim,
        char_emb_dim=args.char_emb_dim,
        char_num_filters=args.char_num_filters,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        word_embeddings=word_embeddings,
        freeze_word_embeddings=args.freeze_word_embeddings,
        word_dropout=args.word_dropout,
    ).to(device)

    optimizer = build_optimizer(model, args)
    scheduler = None
    if args.lr_decay > 0:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=1.0 - args.lr_decay,
            patience=args.lr_patience,
            min_lr=args.min_lr,
        )

    best_f1 = -1.0
    patience_counter = 0
    best_path = args.output_dir / "best_model.pt"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, args.grad_clip)
        dev_metrics = evaluate_model(model, dev_loader, tag_vocab.itos, device, split_name="dev")
        nll = -train_loss if train_loss < 0 else train_loss

        if scheduler is not None:
            scheduler.step(dev_metrics["f1"])

        print(
            f"Epoch {epoch:02d} | train_nll={nll:.4f} | lr={current_lr(optimizer):.6f} | "
            f"dev P={dev_metrics['precision']:.4f} R={dev_metrics['recall']:.4f} F1={dev_metrics['f1']:.4f}"
        )

        if dev_metrics["f1"] > best_f1:
            best_f1 = dev_metrics["f1"]
            patience_counter = 0
            save_checkpoint(
                best_path,
                model,
                word_vocab.stoi,
                word_vocab.itos,
                char_vocab.stoi,
                char_vocab.itos,
                tag_vocab.itos,
                vars(args),
            )
            print(f"Saved new best model to {best_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    if not best_path.exists():
        print("No checkpoint was saved. Training may have ended before any dev improvement.")
        return

    print("\nEvaluating best checkpoint on test set...")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate_model(model, test_loader, tag_vocab.itos, device, split_name="test")

    y_true, y_pred = predict_tags(model, test_loader, tag_vocab.itos, device)
    print_report(y_true, y_pred)
    print(
        f"\nFinal test metrics: "
        f"Precision={test_metrics['precision']:.4f} "
        f"Recall={test_metrics['recall']:.4f} "
        f"F1={test_metrics['f1']:.4f}"
    )

    summary = {
        "output_dir": str(args.output_dir),
        "best_dev_f1": best_f1,
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "config": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
        },
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
