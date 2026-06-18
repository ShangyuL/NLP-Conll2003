#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.dataset import CoNLL2003Dataset, Vocab, build_dataloader, load_conll2003
from src.evaluate import evaluate_model, print_report, predict_tags
from src.model import BiLSTM_CNN_CRF
from src.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained BiLSTM-CNN-CRF checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    train_args = checkpoint["args"]
    word_vocab = Vocab(stoi=checkpoint["word_stoi"], itos=checkpoint["word_itos"])
    char_vocab = Vocab(stoi=checkpoint["char_stoi"], itos=checkpoint["char_itos"])
    tag_itos = checkpoint["tag_itos"]
    tag_vocab = Vocab(
        stoi={tag: idx for idx, tag in enumerate(tag_itos)},
        itos=tag_itos,
    )

    splits = load_conll2003(args.data_dir)
    dataset = CoNLL2003Dataset(
        splits[args.split],
        word_vocab,
        char_vocab,
        tag_vocab,
        max_word_len=train_args.get("max_word_len", 20),
    )
    data_loader = build_dataloader(dataset, args.batch_size, shuffle=False)

    model = BiLSTM_CNN_CRF(
        word_vocab_size=len(word_vocab),
        char_vocab_size=len(char_vocab),
        tag_size=len(tag_vocab),
        word_emb_dim=train_args.get("word_emb_dim", 100),
        char_emb_dim=train_args.get("char_emb_dim", 30),
        char_num_filters=train_args.get("char_num_filters", 50),
        hidden_dim=train_args.get("hidden_dim", 256),
        dropout=train_args.get("dropout", 0.5),
        word_dropout=train_args.get("word_dropout", 0.0),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = evaluate_model(model, data_loader, tag_itos, device, split_name=args.split)
    y_true, y_pred = predict_tags(model, data_loader, tag_itos, device)
    print_report(y_true, y_pred)
    print(
        f"\n{args.split} metrics: "
        f"Precision={metrics['precision']:.4f} "
        f"Recall={metrics['recall']:.4f} "
        f"F1={metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
