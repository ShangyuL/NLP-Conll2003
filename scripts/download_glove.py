#!/usr/bin/env python3
"""Download and extract GloVe 6B 100d vectors."""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

GLOVE_ZIP_URL = "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip"
GLOVE_ZIP_NAME = "glove.6B.zip"
GLOVE_100D_NAME = "glove.6B.100d.txt"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    print(f"  -> {dest} (this may take several minutes, ~862MB zip)")

    def report(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        pct = min(downloaded * 100 / total_size, 100.0)
        print(f"\r  progress: {pct:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=report)
    print()


def extract_100d(zip_path: Path, output_path: Path) -> None:
    print(f"Extracting {GLOVE_100D_NAME} from {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        if GLOVE_100D_NAME not in archive.namelist():
            raise RuntimeError(f"{GLOVE_100D_NAME} not found inside {zip_path}")
        with archive.open(GLOVE_100D_NAME) as source, output_path.open("wb") as target:
            target.write(source.read())
    print(f"Saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GloVe 6B 100d")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--keep-zip", action="store_true", help="Keep the downloaded zip file")
    args = parser.parse_args()

    data_dir = args.data_dir
    output_path = data_dir / GLOVE_100D_NAME
    zip_path = data_dir / GLOVE_ZIP_NAME

    if output_path.exists():
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"[ok] {output_path} already exists ({size_mb:.1f} MB)")
        return

    try:
        download_file(GLOVE_ZIP_URL, zip_path)
        extract_100d(zip_path, output_path)
    finally:
        if zip_path.exists() and not args.keep_zip:
            zip_path.unlink()
            print(f"Removed temporary file {zip_path}")

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Done. GloVe ready at {output_path} ({size_mb:.1f} MB)")
    print("Train with: python train.py")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
