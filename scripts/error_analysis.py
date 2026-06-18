#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import CoNLL2003Dataset, Vocab, build_dataloader, load_conll2003
from src.inference import Entity, bio_to_entities, load_tagger
from src.utils import get_device

DEFAULT_CHECKPOINT = Path("checkpoints/best/best_model.pt")


@dataclass
class ErrorExample:
    sentence: str
    error_type: str
    gold: str
    pred: str
    tokens: list[str]
    gold_tags: list[str]
    pred_tags: list[str]


def entity_key(entity: Entity) -> tuple[int, int, str]:
    return (entity.start, entity.end, entity.label)


def compare_entities(
    tokens: list[str],
    gold_tags: list[str],
    pred_tags: list[str],
) -> list[ErrorExample]:
    gold_entities = bio_to_entities(tokens, gold_tags)
    pred_entities = bio_to_entities(tokens, pred_tags)
    gold_by_span = {(e.start, e.end): e for e in gold_entities}
    pred_by_span = {(e.start, e.end): e for e in pred_entities}
    gold_keys = {entity_key(e) for e in gold_entities}
    pred_keys = {entity_key(e) for e in pred_entities}

    errors: list[ErrorExample] = []
    sentence = " ".join(tokens)

    for key in pred_keys - gold_keys:
        start, end, label = key
        pred_ent = next(e for e in pred_entities if entity_key(e) == key)
        gold_ent = gold_by_span.get((start, end))
        if gold_ent is None:
            error_type = "false_positive"
            gold_text = "-"
            pred_text = f"{label}: {pred_ent.text!r}"
        else:
            error_type = "wrong_type"
            gold_text = f"{gold_ent.label}: {gold_ent.text!r}"
            pred_text = f"{label}: {pred_ent.text!r}"
        errors.append(
            ErrorExample(
                sentence=sentence,
                error_type=error_type,
                gold=gold_text,
                pred=pred_text,
                tokens=tokens,
                gold_tags=gold_tags,
                pred_tags=pred_tags,
            )
        )

    for key in gold_keys - pred_keys:
        start, end, label = key
        gold_ent = next(e for e in gold_entities if entity_key(e) == key)
        pred_ent = pred_by_span.get((start, end))
        if pred_ent is None:
            error_type = "false_negative"
            gold_text = f"{label}: {gold_ent.text!r}"
            pred_text = "-"
        else:
            continue
        errors.append(
            ErrorExample(
                sentence=sentence,
                error_type=error_type,
                gold=gold_text,
                pred=pred_text,
                tokens=tokens,
                gold_tags=gold_tags,
                pred_tags=pred_tags,
            )
        )

    return errors


def format_example(example: ErrorExample, index: int) -> str:
    lines = [
        f"[{index}] {example.error_type.upper()}",
        f"  sentence: {example.sentence}",
        f"  gold: {example.gold}",
        f"  pred: {example.pred}",
        "  alignment:",
    ]
    for token, gold_tag, pred_tag in zip(example.tokens, example.gold_tags, example.pred_tags):
        marker = " *" if gold_tag != pred_tag else ""
        lines.append(f"    {token:15s} gold={gold_tag:8s} pred={pred_tag}{marker}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze NER errors on CoNLL-2003 test set")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--entity-type", type=str, default=None, help="Filter by entity type, e.g. MISC or ORG")
    parser.add_argument("--max-examples", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None, help="Save JSON report")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    model, word_vocab, char_vocab, tag_itos, train_args = load_tagger(args.checkpoint, device)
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

    all_errors: list[ErrorExample] = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f"Analyzing {args.split}"):
            word_ids = batch["word_ids"].to(device)
            char_ids = batch["char_ids"].to(device)
            tags = batch["tags"].to(device)
            word_mask = batch["word_mask"].to(device)
            lengths = batch["lengths"].to(device)
            char_mask = batch["char_mask"].to(device)
            pred_ids = model.decode(word_ids, char_ids, char_mask, word_mask, lengths)

            for i in range(word_ids.size(0)):
                length = int(lengths[i].item())
                tokens = [
                    word_vocab.itos[word_id]
                    for word_id in word_ids[i, :length].tolist()
                ]
                gold_tags = [tag_itos[t] for t in tags[i, :length].tolist()]
                pred_tags = [tag_itos[t] for t in pred_ids[i][:length]]
                all_errors.extend(compare_entities(tokens, gold_tags, pred_tags))

    if args.entity_type:
        ent = args.entity_type.upper()
        all_errors = [
            err
            for err in all_errors
            if ent in err.gold or ent in err.pred
        ]

    type_counts = Counter(err.error_type for err in all_errors)
    label_counts: Counter[str] = Counter()
    for err in all_errors:
        for field in (err.gold, err.pred):
            if field != "-" and ":" in field:
                label_counts[field.split(":", 1)[0].strip()] += 1

    grouped: dict[str, list[ErrorExample]] = defaultdict(list)
    for err in all_errors:
        grouped[err.error_type].append(err)

    print(f"\nCheckpoint: {args.checkpoint}")
    print(f"Split: {args.split} ({len(dataset)} sentences)")
    print(f"Total errors: {len(all_errors)}")
    print("By error type:")
    for error_type, count in type_counts.most_common():
        print(f"  {error_type}: {count}")
    print("By entity label (gold/pred mentions in errors):")
    for label, count in label_counts.most_common():
        print(f"  {label}: {count}")

    shown = 0
    for error_type in ("false_negative", "false_positive", "wrong_type"):
        examples = grouped.get(error_type, [])
        if not examples:
            continue
        print(f"\n{'=' * 72}")
        print(f"{error_type.upper()} examples (showing up to {args.max_examples} total across types)")
        for example in examples:
            if shown >= args.max_examples:
                break
            print(format_example(example, shown + 1))
            print()
            shown += 1
        if shown >= args.max_examples:
            break

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "entity_type_filter": args.entity_type,
            "total_errors": len(all_errors),
            "by_error_type": dict(type_counts),
            "by_entity_label": dict(label_counts),
            "examples": [asdict(err) for err in all_errors[: args.max_examples]],
        }
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved report to {args.output}")


if __name__ == "__main__":
    main()
