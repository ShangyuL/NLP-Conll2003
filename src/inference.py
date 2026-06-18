from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from src.dataset import PAD_TOKEN, Vocab, collate_batch
from src.model import BiLSTM_CNN_CRF


@dataclass
class Entity:
    start: int
    end: int
    label: str
    text: str


def load_tagger(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[BiLSTM_CNN_CRF, Vocab, Vocab, list[str], dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    train_args = checkpoint["args"]
    word_vocab = Vocab(stoi=checkpoint["word_stoi"], itos=checkpoint["word_itos"])
    char_vocab = Vocab(stoi=checkpoint["char_stoi"], itos=checkpoint["char_itos"])
    tag_itos = checkpoint["tag_itos"]
    tag_vocab = Vocab(
        stoi={tag: idx for idx, tag in enumerate(tag_itos)},
        itos=tag_itos,
    )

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
    model.eval()
    return model, word_vocab, char_vocab, tag_itos, train_args


def tokenize_text(text: str) -> list[str]:
    return text.strip().split()


def bio_to_entities(tokens: list[str], tags: list[str]) -> list[Entity]:
    entities: list[Entity] = []
    start: int | None = None
    label: str | None = None

    def flush(end: int) -> None:
        nonlocal start, label
        if start is None or label is None:
            return
        entities.append(
            Entity(
                start=start,
                end=end,
                label=label,
                text=" ".join(tokens[start:end]),
            )
        )
        start = None
        label = None

    for idx, tag in enumerate(tags):
        if tag == "O":
            flush(idx)
            continue
        if tag.startswith("B-"):
            flush(idx)
            start = idx
            label = tag[2:]
        elif tag.startswith("I-"):
            ent_type = tag[2:]
            if start is None or label != ent_type:
                flush(idx)
                start = idx
                label = ent_type
        else:
            flush(idx)

    flush(len(tags))
    return entities


def _encode_chars(token: str, char_vocab: Vocab, max_word_len: int) -> torch.Tensor:
    chars = list(token[:max_word_len])
    return torch.tensor([char_vocab.encode(char) for char in chars], dtype=torch.long)


def _build_batch_item(
    tokens: list[str],
    word_vocab: Vocab,
    char_vocab: Vocab,
    max_word_len: int,
) -> dict[str, torch.Tensor]:
    word_ids = torch.tensor(word_vocab.encode_sentence(tokens), dtype=torch.long)
    char_ids = [_encode_chars(token, char_vocab, max_word_len) for token in tokens]
    return {
        "word_ids": word_ids,
        "char_ids": char_ids,
        "tags": torch.zeros(len(tokens), dtype=torch.long),
        "length": torch.tensor(len(tokens), dtype=torch.long),
    }


@torch.no_grad()
def predict_tokens(
    model: BiLSTM_CNN_CRF,
    tokens: list[str],
    word_vocab: Vocab,
    char_vocab: Vocab,
    tag_itos: list[str],
    device: torch.device,
    max_word_len: int = 20,
) -> tuple[list[str], list[Entity]]:
    if not tokens:
        return [], []

    batch_item = _build_batch_item(tokens, word_vocab, char_vocab, max_word_len)
    batch = collate_batch(
        [batch_item],
        pad_word_id=word_vocab.stoi[PAD_TOKEN],
        pad_char_id=char_vocab.stoi[PAD_TOKEN],
        pad_tag_id=0,
    )

    word_ids = batch["word_ids"].to(device)
    char_ids = batch["char_ids"].to(device)
    char_mask = batch["char_mask"].to(device)
    word_mask = batch["word_mask"].to(device)
    lengths = batch["lengths"].to(device)

    pred_ids = model.decode(word_ids, char_ids, char_mask, word_mask, lengths)
    length = int(lengths[0].item())
    tags = [tag_itos[t] for t in pred_ids[0][:length]]
    entities = bio_to_entities(tokens, tags)
    return tags, entities


def format_prediction(tokens: list[str], tags: list[str], entities: list[Entity]) -> str:
    lines = ["Tokens and tags:"]
    lines.extend(f"  {token:15s} {tag}" for token, tag in zip(tokens, tags))
    lines.append("\nEntities:")
    if not entities:
        lines.append("  (none)")
    else:
        for ent in entities:
            lines.append(f"  [{ent.label}] {ent.text!r} ({ent.start}-{ent.end})")
    return "\n".join(lines)
