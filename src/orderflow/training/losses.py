"""Loss functions for the three training stages."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ..data.schema import TOKEN_FIELDS


def next_event_loss(logits: dict[str, Tensor], tokens: Tensor,
                    weights: dict[str, float]) -> tuple[Tensor, dict[str, float]]:
    """Cross-entropy of position t's logits against the message at t+1."""
    total = tokens.new_zeros((), dtype=torch.float32)
    parts: dict[str, float] = {}
    for column, name in enumerate(TOKEN_FIELDS):
        prediction = logits[name][:, :-1].reshape(-1, logits[name].shape[-1])
        target = tokens[:, 1:, column].reshape(-1)
        loss = F.cross_entropy(prediction.float(), target)
        total = total + weights.get(name, 1.0) * loss
        parts[name] = float(loss.detach())
    return total, parts


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    weight = mask.to(values.dtype)
    return (values * weight).sum() / weight.sum().clamp_min(1.0)


def masked_huber(pred: Tensor, target: Tensor, mask: Tensor,
                 delta: float) -> Tensor:
    loss = F.huber_loss(pred.float(), target, reduction="none", delta=delta)
    return masked_mean(loss, mask)


def masked_mse(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    return masked_mean((pred.float() - target.float()) ** 2, mask)


def pearson_loss(pred: Tensor, target: Tensor, mask: Tensor,
                 eps: float = 1e-8) -> Tensor:
    """1 - correlation over all valid positions in the batch."""
    weight = mask.float()
    count = weight.sum()
    if count < 2:
        return pred.sum() * 0.0
    p = pred.float()
    t = target.float()
    p = p - (p * weight).sum() / count
    t = t - (t * weight).sum() / count
    cov = (p * t * weight).sum()
    var = (p * p * weight).sum() * (t * t * weight).sum()
    return 1.0 - cov / torch.sqrt(var + eps)


def finetune_loss(pred: Tensor, target: Tensor, mask: Tensor, delta: float,
                  ic_weight: float) -> Tensor:
    """Huber for calibration plus a correlation term aligned with the metric."""
    loss = masked_huber(pred, target, mask, delta)
    if ic_weight > 0:
        loss = loss + ic_weight * pearson_loss(pred, target, mask)
    return loss


def distill_loss(student: Tensor, teacher: Tensor, target: Tensor,
                 mask: Tensor, alpha: float, delta: float = 1.0) -> Tensor:
    """Blend of teacher matching and ground truth.

    The teacher target is a denoised version of a very noisy label, so most of
    the weight goes to it.
    """
    soft = masked_mse(student, teacher, mask)
    hard = masked_huber(student, target, mask, delta)
    return alpha * soft + (1.0 - alpha) * hard
