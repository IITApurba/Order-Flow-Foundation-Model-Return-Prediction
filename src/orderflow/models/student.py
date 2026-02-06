"""The ~100K parameter student that runs in C++.

A single GRU layer has O(1) state per symbol and constant cost per event, and
its forward pass is four matrix-vector products plus elementwise work, which
maps directly onto SIMD. The next-event head is a training-time auxiliary and
is not exported.
"""
from __future__ import annotations

from torch import Tensor, nn

from ..config import StudentConfig
from .heads import FactorisedEmbedding, NextEventHead, ReturnHead


class StudentModel(nn.Module):
    def __init__(self, cfg: StudentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = FactorisedEmbedding(cfg.d_embed)
        self.gru = nn.GRU(cfg.d_embed, cfg.d_hidden, batch_first=True)
        self.returns = ReturnHead(cfg.d_hidden, cfg.d_head)
        self.aux = NextEventHead(cfg.d_hidden)
        self._init_gru()

    def _init_gru(self) -> None:
        hidden = self.cfg.d_hidden
        for name, param in self.gru.named_parameters():
            if "weight_hh" in name:
                for chunk in param.chunk(3, dim=0):
                    nn.init.orthogonal_(chunk)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.zeros_(param)
                # Bias the update gate towards remembering (z -> 1 keeps h).
                param.data[hidden:2 * hidden].fill_(1.0)

    def forward(self, tokens: Tensor, state: Tensor | None = None):
        """Returns ``(predictions, hidden_sequence, final_state)``."""
        hidden, state = self.gru(self.embed(tokens), state)
        return self.returns(hidden), hidden, state

    def inference_parameters(self) -> int:
        modules = (self.embed, self.gru, self.returns)
        return sum(p.numel() for m in modules for p in m.parameters())
