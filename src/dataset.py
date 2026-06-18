from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: list[str]

    @classmethod
    def build(
        cls,
        tokens: Iterable[str],
        min_freq: int = 1,
        specials: list[str] | None = None,
        default_specials: list[str] | None = None,
    ) -> Vocab:
        if specials is None:
            specials = default_specials if default_specials is not None else [PAD_TOKEN, UNK_TOKEN]
        counter = Counter(tokens)
        itos = list(specials)
        for token, freq in counter.items():
            if freq >= min_freq and token not in itos:
                itos.append(token)
        stoi = {token: idx for idx, token in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, token: str) -> int:
        if token in self.stoi:
            return self.stoi[token]
        if UNK_TOKEN in self.stoi:
            return self.stoi[UNK_TOKEN]
        raise KeyError(f"Unknown token {token!r} and no <UNK> in vocab")

    def encode_sentence(self, tokens: list[str]) -> list[int]:
        return [self.encode(token) for token in tokens]


@dataclass
class NERExample:
    tokens: list[str]
    tags: list[str]


def io_to_iob2(tags: list[str]) -> list[str]:
    """Convert CoNLL IO / mixed tags to standard IOB2 (B-/I-)."""
    converted: list[str] = []
    prev = "O"
    for tag in tags:
        if tag == "O":
            converted.append("O")
        elif tag.startswith("B-"):
            converted.append(tag)
        elif tag.startswith("I-"):
            ent_type = tag[2:]
            prev_type = prev[2:] if prev != "O" else None
            converted.append(f"B-{ent_type}" if prev_type != ent_type else tag)
        else:
            converted.append(tag)
        prev = converted[-1]
    return converted


def normalize_example(example: NERExample) -> NERExample:
    return NERExample(tokens=example.tokens, tags=io_to_iob2(example.tags))


def _parse_conll_file(path: Path) -> list[NERExample]:
    examples: list[NERExample] = []
    tokens: list[str] = []
    tags: list[str] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                if tokens:
                    examples.append(normalize_example(NERExample(tokens=tokens, tags=tags)))
                    tokens, tags = [], []
                continue
            if line.startswith("-DOCSTART-"):
                continue
            parts = line.split()
            if len(parts) != 4:
                continue
            tokens.append(parts[0])
            tags.append(parts[-1])

    if tokens:
        examples.append(normalize_example(NERExample(tokens=tokens, tags=tags)))
    return examples


def _local_data_ready(data_dir: Path) -> bool:
    required = ["eng.train", "eng.testa", "eng.testb"]
    return data_dir.exists() and all((data_dir / name).exists() for name in required)


def _load_from_hf() -> dict[str, list[NERExample]]:
    from datasets import load_dataset

    dataset = load_dataset("conll2003")
    tag_names = dataset["train"].features["ner_tags"].feature.names

    splits: dict[str, list[NERExample]] = {}
    for split_name, hf_split in dataset.items():
        examples: list[NERExample] = []
        for item in hf_split:
            tags = [tag_names[tag_id] for tag_id in item["ner_tags"]]
            examples.append(normalize_example(NERExample(tokens=item["tokens"], tags=tags)))
        splits[split_name] = examples
    return splits


def _load_from_local(data_dir: Path) -> dict[str, list[NERExample]]:
    mapping = {
        "train": data_dir / "eng.train",
        "validation": data_dir / "eng.testa",
        "test": data_dir / "eng.testb",
    }
    return {split: _parse_conll_file(path) for split, path in mapping.items()}


def load_conll2003(data_dir: Path | None = None) -> dict[str, list[NERExample]]:
    data_dir = data_dir or Path("data")
    if _local_data_ready(data_dir):
        print(f"[info] Loading CoNLL-2003 from {data_dir}")
        return _load_from_local(data_dir)
    try:
        print("[info] Loading CoNLL-2003 from HuggingFace")
        return _load_from_hf()
    except Exception as exc:
        raise RuntimeError(
            "Failed to load CoNLL-2003. Run `python scripts/download_data.py` to fetch local files, "
            "or check your network access for HuggingFace."
        ) from exc


def build_vocabs(
    train_examples: list[NERExample],
    min_word_freq: int = 1,
) -> tuple[Vocab, Vocab, Vocab]:
    all_words = [word for example in train_examples for word in example.tokens]
    all_chars = [char for example in train_examples for word in example.tokens for char in word]
    all_tags = sorted({tag for example in train_examples for tag in example.tags})

    word_vocab = Vocab.build(all_words, min_freq=min_word_freq)
    char_vocab = Vocab.build(all_chars, min_freq=1, default_specials=[PAD_TOKEN, UNK_TOKEN])
    tag_vocab = Vocab.build(all_tags, min_freq=1, default_specials=[PAD_TOKEN])
    return word_vocab, char_vocab, tag_vocab


def load_glove_embeddings(
    glove_path: Path,
    word_vocab: Vocab,
    embedding_dim: int,
) -> torch.Tensor:
    vectors = torch.empty(len(word_vocab), embedding_dim)
    torch.nn.init.uniform_(vectors, -0.25, 0.25)
    vectors[word_vocab.stoi[PAD_TOKEN]].zero_()

    if not glove_path.exists():
        print(
            f"[warn] GloVe file not found at {glove_path}. "
            "Run `python scripts/download_glove.py` or train with --no-glove."
        )
        return vectors

    glove_lookup: dict[str, torch.Tensor] = {}
    with glove_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip().split(" ")
            if len(parts) <= embedding_dim:
                continue
            word = parts[0]
            values = torch.tensor([float(v) for v in parts[1 : 1 + embedding_dim]], dtype=torch.float32)
            if values.numel() != embedding_dim:
                continue
            glove_lookup[word] = values

    found = 0
    found_lower = 0
    for word, idx in word_vocab.stoi.items():
        if word in (PAD_TOKEN, UNK_TOKEN):
            continue
        if word in glove_lookup:
            vectors[idx] = glove_lookup[word]
            found += 1
        elif word.lower() in glove_lookup:
            vectors[idx] = glove_lookup[word.lower()]
            found_lower += 1

    total = found + found_lower
    print(
        f"[info] Loaded GloVe for {total}/{len(word_vocab) - 2} vocab words "
        f"(exact={found}, lowercased={found_lower})."
    )
    return vectors


class CoNLL2003Dataset(Dataset):
    def __init__(
        self,
        examples: list[NERExample],
        word_vocab: Vocab,
        char_vocab: Vocab,
        tag_vocab: Vocab,
        max_word_len: int = 20,
    ) -> None:
        self.examples = examples
        self.word_vocab = word_vocab
        self.char_vocab = char_vocab
        self.tag_vocab = tag_vocab
        self.max_word_len = max_word_len

    def __len__(self) -> int:
        return len(self.examples)

    def _encode_chars(self, token: str) -> list[int]:
        chars = list(token[: self.max_word_len])
        return [self.char_vocab.encode(char) for char in chars]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        word_ids = torch.tensor(self.word_vocab.encode_sentence(example.tokens), dtype=torch.long)
        tag_ids = torch.tensor([self.tag_vocab.encode(tag) for tag in example.tags], dtype=torch.long)

        char_ids = [self._encode_chars(token) for token in example.tokens]
        char_ids = [torch.tensor(chars, dtype=torch.long) for chars in char_ids]

        return {
            "word_ids": word_ids,
            "char_ids": char_ids,
            "tags": tag_ids,
            "length": torch.tensor(len(example.tokens), dtype=torch.long),
        }


def collate_batch(
    batch: list[dict[str, torch.Tensor]],
    pad_word_id: int,
    pad_char_id: int,
    pad_tag_id: int,
) -> dict[str, torch.Tensor]:
    lengths = torch.stack([item["length"] for item in batch])
    word_ids = pad_sequence([item["word_ids"] for item in batch], batch_first=True, padding_value=pad_word_id)
    tags = pad_sequence([item["tags"] for item in batch], batch_first=True, padding_value=pad_tag_id)

    max_seq_len = word_ids.size(1)
    max_char_len = max(char_tensor.size(0) for item in batch for char_tensor in item["char_ids"])

    batch_size = len(batch)
    char_ids = torch.full((batch_size, max_seq_len, max_char_len), pad_char_id, dtype=torch.long)
    char_mask = torch.zeros(batch_size, max_seq_len, max_char_len, dtype=torch.bool)

    for batch_idx, item in enumerate(batch):
        for word_idx, word_chars in enumerate(item["char_ids"]):
            char_len = word_chars.size(0)
            char_ids[batch_idx, word_idx, :char_len] = word_chars
            char_mask[batch_idx, word_idx, :char_len] = True

    word_mask = torch.arange(max_seq_len).unsqueeze(0) < lengths.unsqueeze(1)
    return {
        "word_ids": word_ids,
        "char_ids": char_ids,
        "char_mask": char_mask,
        "tags": tags,
        "word_mask": word_mask,
        "lengths": lengths,
    }


def build_dataloader(
    dataset: CoNLL2003Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    pad_word_id = dataset.word_vocab.stoi[PAD_TOKEN]
    pad_char_id = dataset.char_vocab.stoi[PAD_TOKEN]
    pad_tag_id = dataset.tag_vocab.stoi[PAD_TOKEN]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_batch(batch, pad_word_id, pad_char_id, pad_tag_id),
    )
