"""Batched inference that returns one prediction per shard row."""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from ..data.dataset import WindowDataset, make_loader


@torch.no_grad()
def predict_rows(forward: Callable[[torch.Tensor], torch.Tensor],
                 dataset: WindowDataset, device: torch.device,
                 batch_size: int, num_workers: int = 0) -> np.ndarray:
    """Predictions aligned with ``dataset.all_labels()``.

    Rows without a prediction (burn-in, shard tails) are NaN. Where windows
    overlap, the later window wins because its position has more history.
    """
    out = np.full(dataset.total_rows(), np.nan, dtype=np.float32)
    loader = make_loader(dataset, batch_size, shuffle=False,
                         num_workers=num_workers)
    for batch in loader:
        tokens = batch["tokens"].to(device)
        preds = forward(tokens).float().cpu().numpy() * dataset.label_scale
        for row, start in zip(preds, batch["start"].tolist()):
            skip = dataset.burn_in
            # The first window of a shard has no earlier window to cover it,
            # but its burn-in stays unscored, matching training.
            out[start + skip:start + len(row)] = row[skip:]
    return out
