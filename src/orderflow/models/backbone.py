"""The ~10M parameter teacher: factorised embedding -> Mamba stack -> heads."""
from __future__ import annotations

from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..config import TeacherConfig
from .heads import FactorisedEmbedding, NextEventHead, ReturnHead
from .mamba import MambaBlock, RMSNorm


class OrderFlowModel(nn.Module):
    def __init__(self, cfg: TeacherConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = FactorisedEmbedding(cfg.d_model)
        self.blocks = nn.ModuleList(
            MambaBlock(cfg.d_model, cfg.d_state, cfg.d_conv, cfg.expand,
                       cfg.dropout, cfg.use_cuda_kernels)
            for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model)
        self.next_event = NextEventHead(cfg.d_model)
        self.returns = ReturnHead(cfg.d_model, cfg.d_model // 2)
        self._rescale_residual_outputs()

    def _rescale_residual_outputs(self) -> None:
        """Shrink residual-branch outputs by 1/sqrt(depth) (GPT-2 style)."""
        scale = self.cfg.n_layers ** -0.5
        for block in self.blocks:
            out_proj = getattr(block.mixer, "out_proj", None)
            if out_proj is not None:
                out_proj.weight.data.mul_(scale)

    def encode(self, tokens: Tensor) -> Tensor:
        """(B, L, 5) -> (B, L, d_model). Strictly causal in L."""
        x = self.embed(tokens)
        for block in self.blocks:
            if self.cfg.grad_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.norm(x)

    def forward(self, tokens: Tensor, task: str = "return"):
        hidden = self.encode(tokens)
        if task == "next_event":
            return self.next_event(hidden)
        if task == "return":
            return self.returns(hidden)
        raise ValueError(f"unknown task {task!r}")

    def layer_groups(self) -> list[list[nn.Parameter]]:
        """Parameters ordered from input to output, for layer-wise LR decay."""
        groups = [list(self.embed.parameters())]
        groups += [list(block.parameters()) for block in self.blocks]
        groups.append(list(self.norm.parameters()))
        return groups


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
