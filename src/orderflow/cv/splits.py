"""Purged walk-forward splits with an unseen-stock holdout.

Each fold trains on days strictly before validation, and validates strictly
before testing. Labels look ``horizon`` seconds ahead, so samples whose label
window reaches into the next block are purged, with an extra embargo. Symbols
in the holdout are never used for pretraining, fitting or model selection.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..config import CVConfig
from ..data.schema import NS_PER_SECOND


@dataclass(frozen=True)
class Fold:
    index: int
    train_days: tuple[str, ...]
    valid_days: tuple[str, ...]
    test_days: tuple[str, ...]

    def check(self) -> None:
        if not (self.train_days and self.valid_days and self.test_days):
            raise ValueError(f"fold {self.index} has an empty block")
        if not max(self.train_days) < min(self.valid_days):
            raise ValueError("training overlaps validation")
        if not max(self.valid_days) < min(self.test_days):
            raise ValueError("validation overlaps test")


def walk_forward(days: Sequence[str], cfg: CVConfig) -> list[Fold]:
    """Expanding-window folds. ``days`` must sort chronologically (YYYYMMDD)."""
    ordered = sorted(set(days))
    first_test = cfg.min_train_days + cfg.valid_days
    folds: list[Fold] = []
    # Anchor the last fold to the most recent data.
    start = max(first_test, len(ordered) - cfg.n_folds * cfg.test_days)
    while start + cfg.test_days <= len(ordered) and len(folds) < cfg.n_folds:
        valid_start = start - cfg.valid_days
        fold = Fold(
            index=len(folds),
            train_days=tuple(ordered[:valid_start]),
            valid_days=tuple(ordered[valid_start:start]),
            test_days=tuple(ordered[start:start + cfg.test_days]),
        )
        fold.check()
        folds.append(fold)
        start += cfg.test_days
    if not folds:
        need = first_test + cfg.test_days
        raise ValueError(f"need at least {need} days, have {len(ordered)}")
    return folds


def unseen_symbols(symbols: Sequence[str], fraction: float,
                   seed: int) -> set[str]:
    """Deterministic holdout chosen by hashing.

    Ranking by hash rather than thresholding gives an exact count, and a
    symbol's rank does not depend on which other symbols exist.
    """
    unique = sorted(set(symbols))
    if fraction <= 0 or len(unique) < 2:
        return set()

    def key(symbol: str) -> str:
        return hashlib.sha256(f"{seed}:{symbol}".encode()).hexdigest()

    count = max(1, round(fraction * len(unique)))
    return set(sorted(unique, key=key)[:min(count, len(unique) - 1)])


def purge_mask(label_start: np.ndarray, label_end: np.ndarray,
               test_start: int, test_end: int,
               embargo_seconds: float) -> np.ndarray:
    """True for samples safe to train on, on a single continuous time axis.

    A sample is dropped if ``[start, end]`` intersects
    ``[test_start, test_end + embargo]``.
    """
    embargo = int(embargo_seconds * NS_PER_SECOND)
    before = label_end < test_start
    after = label_start > test_end + embargo
    return before | after


def session_purge_mask(ts: np.ndarray, horizon_seconds: float,
                       session_end_seconds: float,
                       embargo_seconds: float) -> np.ndarray:
    """Drop the tail of a training day whose labels approach the block edge."""
    limit = session_end_seconds - horizon_seconds - embargo_seconds
    return np.asarray(ts) <= int(limit * NS_PER_SECOND)


def describe(folds: Sequence[Fold], holdout: set[str]) -> str:
    lines = [f"unseen symbols ({len(holdout)}): {', '.join(sorted(holdout))}"]
    for f in folds:
        lines.append(
            f"fold {f.index}: train {f.train_days[0]}..{f.train_days[-1]} "
            f"({len(f.train_days)}d)  valid {f.valid_days[0]}..{f.valid_days[-1]}"
            f"  test {f.test_days[0]}..{f.test_days[-1]}")
    return "\n".join(lines)
