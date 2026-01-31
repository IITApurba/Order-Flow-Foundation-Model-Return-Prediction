"""Information-coefficient metrics and their uncertainty.

Predictions on consecutive events are heavily autocorrelated and their 10 s
labels overlap, so naive standard errors are far too small. Uncertainty is
therefore computed by resampling whole symbol-days.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.schema import NS_PER_SECOND


def _finite_pair(pred: np.ndarray, label: np.ndarray):
    pred = np.asarray(pred, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    keep = np.isfinite(pred) & np.isfinite(label)
    return pred[keep], label[keep]


def information_coefficient(pred: np.ndarray, label: np.ndarray) -> float:
    """Pearson correlation over finite pairs; NaN if undefined."""
    p, y = _finite_pair(pred, label)
    if p.size < 2 or p.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(p, y)[0, 1])


def _ranks(values: np.ndarray) -> np.ndarray:
    """Average ranks, so ties (common: zero returns) are handled correctly."""
    _, inverse, counts = np.unique(values, return_inverse=True,
                                   return_counts=True)
    upper = np.cumsum(counts)
    return (upper - (counts - 1) / 2.0)[inverse]


def rank_ic(pred: np.ndarray, label: np.ndarray) -> float:
    p, y = _finite_pair(pred, label)
    if p.size < 2:
        return float("nan")
    return information_coefficient(_ranks(p), _ranks(y))


def grouped_ic(pred: np.ndarray, label: np.ndarray,
               groups: np.ndarray) -> dict[str, float]:
    out = {}
    for key in np.unique(groups):
        chosen = groups == key
        out[str(key)] = information_coefficient(pred[chosen], label[chosen])
    return out


@dataclass
class ICSummary:
    pooled: float
    rank: float
    mean_group: float
    t_stat: float
    ci_low: float
    ci_high: float
    n_obs: int
    n_groups: int


def block_bootstrap_ci(pred: np.ndarray, label: np.ndarray, groups: np.ndarray,
                       n_boot: int = 500, seed: int = 0,
                       level: float = 0.95) -> tuple[float, float]:
    """Resample groups with replacement using per-group sufficient statistics."""
    stats = []
    for key in np.unique(groups):
        chosen = groups == key
        p, y = _finite_pair(pred[chosen], label[chosen])
        if p.size:
            stats.append((p.size, p.sum(), y.sum(), (p * p).sum(),
                          (y * y).sum(), (p * y).sum()))
    if len(stats) < 2:
        return float("nan"), float("nan")
    table = np.asarray(stats)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(table), size=(n_boot, len(table)))
    n, sp, sy, spp, syy, spy = table[picks].sum(axis=1).T
    cov = spy / n - (sp / n) * (sy / n)
    var_p = spp / n - (sp / n) ** 2
    var_y = syy / n - (sy / n) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.sqrt(var_p * var_y)
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.nanpercentile(corr, [tail, 100.0 - tail])
    return float(low), float(high)


def summarise_ic(pred: np.ndarray, label: np.ndarray,
                 groups: np.ndarray) -> ICSummary:
    per_group = np.array(
        [v for v in grouped_ic(pred, label, groups).values() if np.isfinite(v)])
    mean = float(per_group.mean()) if per_group.size else float("nan")
    if per_group.size > 1 and per_group.std(ddof=1) > 0:
        t_stat = mean / (per_group.std(ddof=1) / np.sqrt(per_group.size))
    else:
        t_stat = float("nan")
    low, high = block_bootstrap_ci(pred, label, groups)
    p, _ = _finite_pair(pred, label)
    return ICSummary(
        pooled=information_coefficient(pred, label),
        rank=rank_ic(pred, label),
        mean_group=mean,
        t_stat=float(t_stat),
        ci_low=low,
        ci_high=high,
        n_obs=int(p.size),
        n_groups=int(per_group.size),
    )


def ic_by_time_of_day(pred: np.ndarray, label: np.ndarray, ts: np.ndarray,
                      bucket_minutes: int = 30) -> dict[str, float]:
    minutes = (np.asarray(ts) // (60 * NS_PER_SECOND)).astype(np.int64)
    buckets = (minutes // bucket_minutes) * bucket_minutes
    out = {}
    for value in np.unique(buckets):
        chosen = buckets == value
        name = f"{value // 60:02d}:{value % 60:02d}"
        out[name] = information_coefficient(pred[chosen], label[chosen])
    return out


def r_squared(pred: np.ndarray, label: np.ndarray) -> float:
    """Out-of-sample R^2 against predicting zero return."""
    p, y = _finite_pair(pred, label)
    denominator = float(np.square(y).sum())
    if denominator == 0:
        return float("nan")
    return float(1.0 - np.square(y - p).sum() / denominator)


def hit_rate(pred: np.ndarray, label: np.ndarray,
             quantile: float = 0.9) -> float:
    """Sign agreement among the strongest signals that saw a price move."""
    p, y = _finite_pair(pred, label)
    if p.size == 0:
        return float("nan")
    chosen = (np.abs(p) >= np.quantile(np.abs(p), quantile)) & (y != 0)
    if not chosen.any():
        return float("nan")
    return float(np.mean(np.sign(p[chosen]) == np.sign(y[chosen])))
