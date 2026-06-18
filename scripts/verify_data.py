#!/usr/bin/env python3
"""Quick sanity checks for CoNLL-2003 loading and label format."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import load_conll2003


def main() -> None:
    splits = load_conll2003()
    print("Split sizes:", {name: len(items) for name, items in splits.items()})

    train = splits["train"]
    print("\nSample sentence:")
    print(" tokens:", train[0].tokens[:10])
    print(" tags:  ", train[0].tags[:10])

    tag_counts = Counter(tag for ex in train for tag in ex.tags)
    print("\nTag distribution (should include B-PER, balanced B-/I-):")
    for tag, count in sorted(tag_counts.items()):
        print(f"  {tag:8s} {count}")

    starts_with_i = sum(
        1
        for ex in train
        for i, tag in enumerate(ex.tags)
        if tag.startswith("I-") and (i == 0 or ex.tags[i - 1] == "O" or ex.tags[i - 1][2:] != tag[2:])
    )
    print(f"\nInvalid IOB2 starts (I- after O/different type): {starts_with_i}")
    if starts_with_i > 0:
        print("[warn] Labels still look like raw IO format.")
    else:
        print("[ok] Labels are valid IOB2.")

    b_per = tag_counts.get("B-PER", 0)
    if b_per == 0:
        print("[warn] Missing B-PER tags.")
    else:
        print(f"[ok] Found B-PER={b_per}.")


if __name__ == "__main__":
    main()
