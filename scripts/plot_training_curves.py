#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt

EPOCH_RE = re.compile(
    r"Epoch (\d+) \| train_nll=([\d.]+) \| lr=([\d.e+-]+) \| "
    r"dev P=([\d.]+) R=([\d.]+) F1=([\d.]+)"
)


def parse_training_log(path: Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = EPOCH_RE.search(line)
        if not match:
            continue
        epoch, train_nll, lr, precision, recall, f1 = match.groups()
        rows.append(
            {
                "epoch": int(epoch),
                "train_nll": float(train_nll),
                "lr": float(lr),
                "dev_precision": float(precision),
                "dev_recall": float(recall),
                "dev_f1": float(f1),
            }
        )
    return rows


def collect_logs(log_dir: Path) -> list[tuple[str, Path]]:
    if log_dir.is_file():
        return [(log_dir.stem, log_dir)]

    logs = sorted(log_dir.glob("*.log"))
    if logs:
        return [(path.stem, path) for path in logs]

    nested = sorted(log_dir.glob("**/*.log"))
    return [(path.stem, path) for path in nested]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot dev F1 curves from training logs")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("logs/sweep_20260612_170740"),
        help="Directory of *.log files or a single log file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("figures/training_curves.png"),
        help="Output figure path",
    )
    parser.add_argument(
        "--metric",
        choices=["dev_f1", "dev_precision", "dev_recall", "train_nll"],
        default="dev_f1",
    )
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_entries = collect_logs(args.log_dir)
    if not log_entries:
        raise SystemExit(f"No log files found under {args.log_dir}")

    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = 0

    for label, log_path in log_entries:
        rows = parse_training_log(log_path)
        if not rows:
            continue
        epochs = [row["epoch"] for row in rows]
        values = [float(row[args.metric]) for row in rows]
        ax.plot(epochs, values, marker="o", markersize=3, linewidth=1.5, label=label)
        plotted += 1

    if plotted == 0:
        raise SystemExit("No epoch metrics found in the provided logs.")

    metric_labels = {
        "dev_f1": "Dev F1",
        "dev_precision": "Dev Precision",
        "dev_recall": "Dev Recall",
        "train_nll": "Train NLL",
    }
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric_labels[args.metric])
    ax.set_title(args.title or f"Training curves ({metric_labels[args.metric]})")
    ax.grid(True, alpha=0.3)
    if plotted > 1:
        ax.legend(fontsize=8, loc="best")
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi)
    print(f"Saved figure to {args.output} ({plotted} runs)")


if __name__ == "__main__":
    main()
