"""Forward-return labels.

The label of the event at time ``t`` is the change in mid, in basis points,
from just after that event to the last mid at or before ``t + horizon``. Events
whose horizon extends past the data are NaN rather than truncated.
"""
from __future__ import annotations

import numpy as np

from .schema import NS_PER_SECOND


def forward_returns_bps(ts: np.ndarray, mid: np.ndarray,
                        horizon_seconds: float) -> np.ndarray:
    ts = np.asarray(ts, dtype=np.int64)
    mid = np.asarray(mid, dtype=np.float64)
    out = np.full(len(ts), np.nan, dtype=np.float32)
    if len(ts) == 0:
        return out
    target = ts + int(horizon_seconds * NS_PER_SECOND)
    future = np.searchsorted(ts, target, side="right") - 1
    valid = (target <= ts[-1]) & np.isfinite(mid) & (mid > 0)
    future_mid = mid[future]
    valid &= np.isfinite(future_mid) & (future_mid > 0)
    out[valid] = ((future_mid[valid] / mid[valid]) - 1.0) * 1e4
    return out


def label_end_times(ts: np.ndarray, horizon_seconds: float) -> np.ndarray:
    """Time at which each label becomes known. Used for purging."""
    return np.asarray(ts, dtype=np.int64) + int(horizon_seconds * NS_PER_SECOND)


class RunningScale:
    """Streaming RMS of the labels, fit on training data only."""

    def __init__(self) -> None:
        self.count = 0
        self.sum_sq = 0.0

    def update(self, labels: np.ndarray, clip: float = 100.0) -> None:
        finite = labels[np.isfinite(labels)]
        clipped = np.clip(finite.astype(np.float64), -clip, clip)
        self.count += clipped.size
        self.sum_sq += float(np.square(clipped).sum())

    @property
    def scale(self) -> float:
        if self.count == 0:
            return 1.0
        return max(1e-6, (self.sum_sq / self.count) ** 0.5)
