#!/usr/bin/env python3
"""Run multiple NER training configs sequentially and summarize test F1."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
TRAIN = ROOT / "train.py"

EXPERIMENTS: list[tuple[str, list[str]]] = [
    (
        "01_freeze_adam_30ep",
        ["--freeze-word-embeddings", "--epochs", "30", "--patience", "8", "--lr", "0.001"],
    ),
    (
        "02_freeze_adam_wd",
        [
            "--freeze-word-embeddings",
            "--epochs", "40",
            "--patience", "8",
            "--lr", "0.0005",
            "--word-dropout", "0.05",
            "--lr-decay", "0.05",
        ],
    ),
    (
        "03_freeze_adam_bs16",
        [
            "--freeze-word-embeddings",
            "--epochs", "30",
            "--patience", "8",
            "--batch-size", "16",
        ],
    ),
    (
        "04_freeze_dropout03",
        [
            "--freeze-word-embeddings",
            "--epochs", "30",
            "--patience", "8",
            "--dropout", "0.3",
        ],
    ),
    (
        "05_finetune_adam_slow",
        [
            "--epochs", "30",
            "--patience", "8",
            "--lr", "0.0005",
        ],
    ),
    (
        "06_paper_sgd_full",
        ["--preset", "paper"],
    ),
    (
        "07_freeze_sgd_lr01",
        [
            "--optimizer", "sgd",
            "--lr", "0.01",
            "--momentum", "0.9",
            "--freeze-word-embeddings",
            "--word-dropout", "0.05",
            "--lr-decay", "0.05",
            "--epochs", "50",
            "--patience", "8",
        ],
    ),
    (
        "08_freeze_hidden300",
        [
            "--freeze-word-embeddings",
            "--hidden-dim", "300",
            "--epochs", "30",
            "--patience", "8",
        ],
    ),
]


def run_one(name: str, extra_args: list[str], log_dir: Path, ckpt_root: Path) -> dict:
    out_dir = ckpt_root / name
    log_path = log_dir / f"{name}.log"
    cmd = [
        PYTHON,
        str(TRAIN),
        "--output-dir",
        str(out_dir),
        *extra_args,
    ]

    header = f"\n{'=' * 72}\n[{datetime.now().isoformat(timespec='seconds')}] {name}\nCMD: {' '.join(cmd)}\n{'=' * 72}\n"
    print(header)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(header)
        log_file.flush()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        output_chunks: list[str] = []
        for line in proc.stdout:
            log_file.write(line)
            log_file.flush()
            output_chunks.append(line)
        proc.wait()
        proc_stdout = "".join(output_chunks)

    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    return {
        "output_dir": str(out_dir),
        "test_f1": None,
        "error": f"exit_code={proc.returncode}, metrics.json missing",
        "log": str(log_path),
    }


def summarize(results: list[dict], summary_path: Path) -> None:
    ranked = sorted(
        results,
        key=lambda item: (item.get("test_f1") is not None, item.get("test_f1") or 0.0),
        reverse=True,
    )

    lines = [
        "CoNLL-2003 NER sweep summary",
        f"Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"{'Rank':<5} {'Test F1':<10} {'Dev F1':<10} {'Run name'}",
        "-" * 60,
    ]
    for idx, item in enumerate(ranked, start=1):
        name = Path(item.get("output_dir", "")).name
        test_f1 = item.get("test_f1")
        dev_f1 = item.get("best_dev_f1")
        test_str = f"{test_f1:.4f}" if isinstance(test_f1, (int, float)) else "N/A"
        dev_str = f"{dev_f1:.4f}" if isinstance(dev_f1, (int, float)) else "N/A"
        lines.append(f"{idx:<5} {test_str:<10} {dev_str:<10} {name}")

    if ranked and isinstance(ranked[0].get("test_f1"), (int, float)):
        best = ranked[0]
        lines.extend(
            [
                "",
                "Best run:",
                f"  name: {Path(best['output_dir']).name}",
                f"  test F1: {best['test_f1']:.4f}",
                f"  checkpoint: {best['output_dir']}/best_model.pt",
            ]
        )

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary_path.with_suffix(".json").write_text(
        json.dumps(ranked, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n".join(lines))
    print(f"\nSaved summary to {summary_path}")


def main() -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "logs" / f"sweep_{stamp}"
    ckpt_root = ROOT / "checkpoints" / f"sweep_{stamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    print(f"Sweep logs: {log_dir}")
    print(f"Sweep checkpoints: {ckpt_root}")
    print(f"Total experiments: {len(EXPERIMENTS)}")

    results: list[dict] = []
    for name, extra_args in EXPERIMENTS:
        result = run_one(name, extra_args, log_dir, ckpt_root)
        result["run_name"] = name
        results.append(result)

    summarize(results, log_dir / "summary.txt")


if __name__ == "__main__":
    main()
