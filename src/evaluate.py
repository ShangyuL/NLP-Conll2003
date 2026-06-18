from __future__ import annotations

from typing import Iterable

import torch
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model import BiLSTM_CNN_CRF


@torch.no_grad()
def predict_tags(
    model: BiLSTM_CNN_CRF,
    data_loader: DataLoader,
    tag_itos: list[str],
    device: torch.device,
) -> tuple[list[list[str]], list[list[str]]]:
    model.eval()
    y_true: list[list[str]] = []
    y_pred: list[list[str]] = []

    for batch in tqdm(data_loader, desc="Evaluating", leave=False):
        word_ids = batch["word_ids"].to(device)
        char_ids = batch["char_ids"].to(device)
        tags = batch["tags"].to(device)
        word_mask = batch["word_mask"].to(device)
        lengths = batch["lengths"].to(device)

        char_mask = batch["char_mask"].to(device)
        pred_ids = model.decode(word_ids, char_ids, char_mask, word_mask, lengths)

        for i in range(word_ids.size(0)):
            length = int(lengths[i].item())
            true_tags = [tag_itos[t] for t in tags[i, :length].tolist()]
            pred_tags = [tag_itos[t] for t in pred_ids[i][:length]]
            y_true.append(true_tags)
            y_pred.append(pred_tags)

    return y_true, y_pred


def compute_metrics(y_true: list[list[str]], y_pred: list[list[str]]) -> dict[str, float]:
    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def print_report(y_true: list[list[str]], y_pred: list[list[str]]) -> None:
    print(classification_report(y_true, y_pred, digits=4))


def evaluate_model(
    model: BiLSTM_CNN_CRF,
    data_loader: DataLoader,
    tag_itos: list[str],
    device: torch.device,
    split_name: str = "dev",
) -> dict[str, float]:
    y_true, y_pred = predict_tags(model, data_loader, tag_itos, device)
    metrics = compute_metrics(y_true, y_pred)
    print(f"\n[{split_name}] Precision={metrics['precision']:.4f} "
          f"Recall={metrics['recall']:.4f} F1={metrics['f1']:.4f}")
    return metrics
