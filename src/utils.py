from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device: str | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    word_stoi: dict[str, int],
    word_itos: list[str],
    char_stoi: dict[str, int],
    char_itos: list[str],
    tag_itos: list[str],
    args: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "word_stoi": word_stoi,
            "word_itos": word_itos,
            "char_stoi": char_stoi,
            "char_itos": char_itos,
            "tag_itos": tag_itos,
            "args": args,
        },
        path,
    )


def load_checkpoint(path: Path, model: torch.nn.Module, map_location: str | torch.device) -> dict:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint
