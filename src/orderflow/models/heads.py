"""Input embedding and output heads shared by teacher and student."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from ..data.schema import TOKEN_FIELDS
from ..data.tokenizer import VOCAB_SIZES


class FactorisedEmbedding(nn.Module):
    """Sum of one embedding per token field."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.tables = nn.ModuleDict(
            {name: nn.Embedding(VOCAB_SIZES[name], dim) for name in TOKEN_FIELDS})
        for table in self.tables.values():
            nn.init.normal_(table.weight, std=0.02 if dim > 128 else 0.1)

    def forward(self, tokens: Tensor) -> Tensor:
        out = self.tables[TOKEN_FIELDS[0]](tokens[..., 0])
        for column, name in enumerate(TOKEN_FIELDS[1:], start=1):
            out = out + self.tables[name](tokens[..., column])
        return out


class NextEventHead(nn.Module):
    """Predict each field of the next message.

    Fields are predicted independently given the hidden state. That ignores
    within-message dependence, which is acceptable for a pretraining objective
    whose only job is to shape the representation.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.sizes = [VOCAB_SIZES[name] for name in TOKEN_FIELDS]
        self.proj = nn.Linear(dim, sum(self.sizes))

    def forward(self, hidden: Tensor) -> dict[str, Tensor]:
        logits = self.proj(hidden).split(self.sizes, dim=-1)
        return dict(zip(TOKEN_FIELDS, logits))


class ReturnHead(nn.Module):
    """Scalar forward-return estimate in units of the training label scale."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.fc2.bias)
        with torch.no_grad():
            self.fc2.weight.mul_(0.1)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.fc2(torch.relu(self.fc1(hidden))).squeeze(-1)
