#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from src.inference import format_prediction, load_tagger, predict_tokens, tokenize_text
from src.utils import get_device

DEFAULT_CHECKPOINT = Path("checkpoints/best/best_model.pt")

DEMO_SENTENCES = [
    "EU rejects German call to boycott British lamb .",
    "Peter Blackburn works for Reuters in Brussels .",
    "CRICKET - LEICESTERSHIRE TAKE OVER AT TOP AFTER INNINGS VICTORY .",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NER inference with a trained checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Path to best_model.pt",
    )
    parser.add_argument("--text", type=str, default=None, help="Single sentence to tag")
    parser.add_argument("--interactive", action="store_true", help="Read sentences from stdin")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def run_one(
    text: str,
    model,
    word_vocab,
    char_vocab,
    tag_itos,
    train_args,
    device,
) -> None:
    tokens = tokenize_text(text)
    tags, entities = predict_tokens(
        model,
        tokens,
        word_vocab,
        char_vocab,
        tag_itos,
        device,
        max_word_len=train_args.get("max_word_len", 20),
    )
    print(f"\nInput: {text}")
    print(format_prediction(tokens, tags, entities))


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    model, word_vocab, char_vocab, tag_itos, train_args = load_tagger(args.checkpoint, device)
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Device: {device}")

    if args.text:
        run_one(args.text, model, word_vocab, char_vocab, tag_itos, train_args, device)
        return

    if args.interactive:
        print("Interactive mode. Enter a sentence (empty line to quit).")
        while True:
            try:
                text = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                break
            run_one(text, model, word_vocab, char_vocab, tag_itos, train_args, device)
        return

    print("\nDemo sentences:")
    for sentence in DEMO_SENTENCES:
        run_one(sentence, model, word_vocab, char_vocab, tag_itos, train_args, device)


if __name__ == "__main__":
    main()
