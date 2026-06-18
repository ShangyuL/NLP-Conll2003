#!/usr/bin/env python3
"""Download CoNLL-2003 raw files into data/."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URLS = {
    "eng.train": "https://raw.githubusercontent.com/glample/tagger/master/dataset/eng.train",
    "eng.testa": "https://raw.githubusercontent.com/glample/tagger/master/dataset/eng.testa",
    "eng.testb": "https://raw.githubusercontent.com/glample/tagger/master/dataset/eng.testb",
}


def download_file(url: str, dest: Path) -> None:
    print(f"Downloading {dest.name} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    print(f"Saved to {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CoNLL-2003 files")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    for filename, url in URLS.items():
        download_file(url, args.data_dir / filename)

    print("Done. You can train with: python train.py --data-dir data --no-glove")


if __name__ == "__main__":
    main()
