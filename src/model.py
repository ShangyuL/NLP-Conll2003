from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchcrf import CRF


class CharCNN(nn.Module):
    """Character-level CNN encoder (Ma & Hovy, 2016)."""

    def __init__(
        self,
        char_vocab_size: int,
        char_emb_dim: int,
        num_filters: int,
        filter_size: int = 3,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.char_embedding = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(
            in_channels=char_emb_dim,
            out_channels=num_filters,
            kernel_size=filter_size,
            padding=filter_size // 2,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, char_ids: torch.Tensor, char_mask: torch.Tensor) -> torch.Tensor:
        # char_ids: (batch, seq_len, max_word_len)
        batch_size, seq_len, max_word_len = char_ids.size()
        flat_chars = char_ids.reshape(batch_size * seq_len, max_word_len)
        char_emb = self.dropout(self.char_embedding(flat_chars))  # (B*S, W, C)
        char_emb = char_emb.transpose(1, 2)  # (B*S, C, W)
        conv_out = torch.relu(self.conv(char_emb))  # (B*S, F, W)

        mask = char_mask.reshape(batch_size * seq_len, max_word_len).unsqueeze(1)
        conv_out = conv_out.masked_fill(~mask, float("-inf"))
        pooled, _ = conv_out.max(dim=2)
        pooled = pooled.masked_fill(torch.isinf(pooled), 0.0)
        return pooled.view(batch_size, seq_len, -1)


class BiLSTM_CNN_CRF(nn.Module):
    """BiLSTM-CNN-CRF tagger for NER."""

    def __init__(
        self,
        word_vocab_size: int,
        char_vocab_size: int,
        tag_size: int,
        word_emb_dim: int = 100,
        char_emb_dim: int = 30,
        char_num_filters: int = 50,
        char_filter_size: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.5,
        word_embeddings: torch.Tensor | None = None,
        freeze_word_embeddings: bool = False,
        word_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.word_dropout = word_dropout
        self.word_embedding = nn.Embedding(word_vocab_size, word_emb_dim, padding_idx=0)
        if word_embeddings is not None:
            self.word_embedding.weight.data.copy_(word_embeddings)
        if freeze_word_embeddings:
            self.word_embedding.weight.requires_grad = False

        self.char_cnn = CharCNN(
            char_vocab_size=char_vocab_size,
            char_emb_dim=char_emb_dim,
            num_filters=char_num_filters,
            filter_size=char_filter_size,
            dropout=dropout,
        )
        input_dim = word_emb_dim + char_num_filters
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, tag_size)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        self.crf = CRF(tag_size, batch_first=True)

    def _encode(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        char_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        word_emb = self.word_embedding(word_ids)
        if self.training and self.word_dropout > 0:
            drop_mask = torch.empty_like(word_ids, dtype=torch.float, device=word_ids.device).bernoulli_(
                1.0 - self.word_dropout
            )
            word_emb = word_emb * drop_mask.unsqueeze(-1)
        word_emb = self.dropout(word_emb)
        char_repr = self.char_cnn(char_ids, char_mask)
        emb = torch.cat([word_emb, char_repr], dim=-1)

        packed = pack_padded_sequence(
            emb,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(packed_out, batch_first=True)
        return self.dropout(lstm_out)

    def forward(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        char_mask: torch.Tensor,
        tags: torch.Tensor,
        word_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        emissions = self.classifier(
            self._encode(word_ids, char_ids, char_mask, lengths)
        )
        return -self.crf(emissions, tags, mask=word_mask, reduction="mean")

    @torch.no_grad()
    def decode(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        char_mask: torch.Tensor,
        word_mask: torch.Tensor,
        lengths: torch.Tensor,
    ) -> list[list[int]]:
        emissions = self.classifier(
            self._encode(word_ids, char_ids, char_mask, lengths)
        )
        return self.crf.decode(emissions, mask=word_mask)
