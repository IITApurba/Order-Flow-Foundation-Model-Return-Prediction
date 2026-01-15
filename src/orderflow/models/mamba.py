"""Selective state-space (Mamba) block.

On CUDA hosts with ``mamba-ssm`` installed the fused CUDA kernels are used.
Otherwise the reference implementation below runs the recurrence with a
parallel scan in plain PyTorch. Parameter names match ``mamba_ssm.Mamba`` so
checkpoints move between the two back ends.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _try_cuda_mamba():
    try:
        from mamba_ssm import Mamba  # type: ignore

        return Mamba
    except ImportError:
        return None


def parallel_scan(a: Tensor, b: Tensor) -> Tensor:
    """Solve ``h_t = a_t * h_{t-1} + b_t`` along dim 1 with ``h_{-1} = 0``.

    Adjacent steps compose associatively:
    ``(a2, b2) o (a1, b1) = (a2*a1, a2*b1 + b2)``. Solving the half-length
    system gives the odd positions, from which the even ones follow. Depth is
    O(log L) and total work O(L).
    """
    length = a.shape[1]
    if length == 1:
        return b
    pairs = length // 2
    a_even, a_odd = a[:, 0:2 * pairs:2], a[:, 1:2 * pairs:2]
    b_even, b_odd = b[:, 0:2 * pairs:2], b[:, 1:2 * pairs:2]
    h_odd = parallel_scan(a_odd * a_even, a_odd * b_even + b_odd)

    # Even positions t = 2, 4, ... follow from h_{t-1}.
    n_rest = (length - 1) // 2
    h_rest = a[:, 2::2][:, :n_rest] * h_odd[:, :n_rest] + b[:, 2::2][:, :n_rest]
    h_even = torch.cat([b[:, :1], h_rest], dim=1)

    interleaved = torch.stack([h_even[:, :pairs], h_odd], dim=2).flatten(1, 2)
    if length % 2:
        interleaved = torch.cat([interleaved, h_even[:, pairs:]], dim=1)
    return interleaved


class SelectiveSSM(nn.Module):
    """Reference Mamba-1 block."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2) -> None:
        super().__init__()
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state,
                                bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        steps = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(torch.log(steps).repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self._init_dt()

    def _init_dt(self, dt_min: float = 1e-3, dt_max: float = 0.1) -> None:
        """Initialise the step size log-uniformly, via the inverse softplus."""
        scale = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -scale, scale)
        u = torch.rand(self.d_inner)
        dt = torch.exp(u * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u = self.conv1d(u.transpose(1, 2))[..., :length].transpose(1, 2)  # causal
        u = F.silu(u)

        dt_low, b_coef, c_coef = self.x_proj(u).split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt_low))           # (B, L, D)
        decay_rate = -torch.exp(self.A_log.float())     # (D, N)
        # Discretise in float32: exp underflows badly in fp16.
        with torch.autocast(device_type=x.device.type, enabled=False):
            dt32 = dt.float()
            a = torch.exp(dt32.unsqueeze(-1) * decay_rate)
            drive = (dt32 * u.float()).unsqueeze(-1) * b_coef.float().unsqueeze(2)
            states = parallel_scan(a, drive)            # (B, L, D, N)
            y = (states * c_coef.float().unsqueeze(2)).sum(-1)
        y = y + u.float() * self.D
        y = y.to(gate.dtype) * F.silu(gate)
        return self.out_proj(y)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class MambaBlock(nn.Module):
    """Pre-norm residual wrapper choosing the back end at construction."""

    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int,
                 dropout: float, use_cuda_kernels: bool) -> None:
        super().__init__()
        cuda_cls = _try_cuda_mamba() if use_cuda_kernels else None
        if cuda_cls is not None and torch.cuda.is_available():
            self.mixer = cuda_cls(d_model=d_model, d_state=d_state,
                                  d_conv=d_conv, expand=expand)
        else:
            self.mixer = SelectiveSSM(d_model, d_state, d_conv, expand)
        self.norm = RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.drop(self.mixer(self.norm(x)))
