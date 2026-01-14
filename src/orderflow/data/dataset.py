"""Windowed torch datasets over memory-mapped shards.

A window never crosses a symbol-day boundary. Shards are opened lazily per
worker process so that file handles are not shared across forks.
"""
from __future__ import annotations

import bisect
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .labels import RunningScale, forward_returns_bps
from .schema import SHARD_TOKEN_COLUMNS
from .shards import ShardInfo, ShardStore


def stack_tokens(rows: np.ndarray) -> np.ndarray:
    """Structured shard rows -> int64 array of shape (len, 5)."""
    out = np.empty((len(rows), len(SHARD_TOKEN_COLUMNS)), dtype=np.int64)
    for column, name in enumerate(SHARD_TOKEN_COLUMNS):
        out[:, column] = rows[name]
    return out


class WindowDataset(Dataset):
    """Fixed-length windows of tokens, optionally with labels.

    Items:
      tokens  (seq_len, 5) int64
      label   (seq_len,)   float32, label / scale, only when ``horizon`` is set
      mask    (seq_len,)   bool, positions that may contribute to the loss
      start   int          global index of the first row, for joining predictions
    """

    def __init__(self, store: ShardStore, shards: Sequence[ShardInfo],
                 seq_len: int, stride: int | None = None,
                 horizon: float | None = None, label_scale: float = 1.0,
                 burn_in: int = 0) -> None:
        if seq_len <= burn_in:
            raise ValueError("seq_len must exceed burn_in")
        self.store = store
        self.shards = [s for s in shards if s.events >= seq_len]
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.horizon = horizon
        self.label_scale = label_scale
        self.burn_in = burn_in
        counts = [(s.events - seq_len) // self.stride + 1 for s in self.shards]
        self.cumulative = np.cumsum([0] + counts).tolist()
        self.row_offsets = np.cumsum([0] + [s.events for s in self.shards]).tolist()
        self._cache: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}

    def __len__(self) -> int:
        return self.cumulative[-1]

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_cache"] = {}
        return state

    def _open(self, shard_index: int) -> tuple[np.ndarray, np.ndarray | None]:
        cached = self._cache.get(shard_index)
        if cached is None:
            rows = self.store.load(self.shards[shard_index])
            labels = None
            if self.horizon is not None:
                labels = forward_returns_bps(rows["ts"], rows["mid"], self.horizon)
            cached = (rows, labels)
            self._cache[shard_index] = cached
        return cached

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_index = bisect.bisect_right(self.cumulative, index) - 1
        start = (index - self.cumulative[shard_index]) * self.stride
        rows, labels = self._open(shard_index)
        window = rows[start:start + self.seq_len]
        item = {
            "tokens": torch.from_numpy(stack_tokens(window)),
            "start": torch.tensor(self.row_offsets[shard_index] + start),
        }
        if labels is not None:
            target = labels[start:start + self.seq_len] / self.label_scale
            mask = np.isfinite(target)
            mask[: self.burn_in] = False
            item["label"] = torch.from_numpy(
                np.nan_to_num(target, nan=0.0).astype(np.float32))
            item["mask"] = torch.from_numpy(mask)
        return item

    def total_rows(self) -> int:
        return self.row_offsets[-1]

    def column(self, name: str) -> np.ndarray:
        """Concatenate one shard column in the order used by ``start``."""
        parts = [np.asarray(self.store.load(s)[name]) for s in self.shards]
        return np.concatenate(parts) if parts else np.empty(0)

    def all_labels(self) -> np.ndarray:
        if self.horizon is None:
            raise RuntimeError("dataset was built without a horizon")
        parts = []
        for shard in self.shards:
            rows = self.store.load(shard)
            parts.append(forward_returns_bps(rows["ts"], rows["mid"], self.horizon))
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)


def fit_label_scale(store: ShardStore, shards: Sequence[ShardInfo],
                    horizon: float) -> float:
    scale = RunningScale()
    for info in shards:
        rows = store.load(info)
        scale.update(forward_returns_bps(rows["ts"], rows["mid"], horizon))
    return scale.scale


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool,
                num_workers: int = 0, sampler=None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle and len(dataset) >= batch_size,  # type: ignore[arg-type]
        persistent_workers=num_workers > 0,
    )
