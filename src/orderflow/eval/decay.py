"""How fast does the signal fade, and what does latency cost?

Both analyses reuse saved predictions and recompute returns from the shards:

* horizon decay: IC of the 10 s signal against returns over other horizons;
* latency: return earned if the position is entered ``delay`` after the event.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.labels import forward_returns_bps
from ..data.schema import NS_PER_SECOND
from ..data.shards import ShardStore
from .metrics import information_coefficient

HORIZONS = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
DELAYS = (0.0, 10e-6, 100e-6, 1e-3, 10e-3, 100e-3, 1.0)


def delayed_returns_bps(ts: np.ndarray, mid: np.ndarray, delay_seconds: float,
                        horizon_seconds: float) -> np.ndarray:
    """Return from ``t + delay`` to ``t + horizon``.

    The entry price is the mid prevailing at ``t + delay``, i.e. after the last
    event at or before that instant. The exit time does not move with delay.
    """
    if delay_seconds >= horizon_seconds:
        raise ValueError("delay must be shorter than the horizon")
    ts = np.asarray(ts, dtype=np.int64)
    mid = np.asarray(mid, dtype=np.float64)
    out = np.full(len(ts), np.nan)
    if len(ts) == 0:
        return out
    entry_time = ts + int(delay_seconds * NS_PER_SECOND)
    exit_time = ts + int(horizon_seconds * NS_PER_SECOND)
    entry = np.searchsorted(ts, entry_time, side="right") - 1
    leave = np.searchsorted(ts, exit_time, side="right") - 1
    valid = exit_time <= ts[-1]
    out[valid] = (mid[leave[valid]] / mid[entry[valid]] - 1.0) * 1e4
    return out


def load_by_group(store: ShardStore, group: str) -> np.ndarray:
    """``group`` is the ``day/SYMBOL`` key saved with predictions."""
    day, symbol = group.split("/", 1)
    matches = store.select([day], [symbol])
    if not matches:
        raise KeyError(f"no shard for {group}")
    return np.asarray(store.load(matches[0]))


def _per_group(pred: np.ndarray, groups: np.ndarray):
    """Yield each group's predictions in their saved (row) order."""
    order = np.argsort(groups, kind="stable")
    keys, starts = np.unique(groups[order], return_index=True)
    bounds = list(starts) + [len(order)]
    for key, low, high in zip(keys, bounds[:-1], bounds[1:]):
        yield str(key), pred[order[low:high]]


@dataclass
class Curve:
    name: str
    x: list[float]
    y: list[float]


def horizon_decay(store: ShardStore, pred: np.ndarray, groups: np.ndarray,
                  horizons=HORIZONS) -> Curve:
    preds: list[np.ndarray] = []
    labels: list[list[np.ndarray]] = [[] for _ in horizons]
    for key, p in _per_group(pred, groups):
        rows = load_by_group(store, key)
        if len(rows) != len(p):
            raise ValueError(f"{key}: predictions do not match the shard")
        preds.append(p)
        for i, horizon in enumerate(horizons):
            labels[i].append(
                forward_returns_bps(rows["ts"], rows["mid"], horizon))
    joined = np.concatenate(preds)
    ics = [information_coefficient(joined, np.concatenate(l)) for l in labels]
    return Curve("ic_by_horizon_seconds", list(horizons), ics)


def latency_decay(store: ShardStore, pred: np.ndarray, groups: np.ndarray,
                  horizon_seconds: float, quantile: float = 0.9,
                  delays=DELAYS) -> Curve:
    """Mean signed return (bps) of the strongest signals at each entry delay."""
    delays = [d for d in delays if d < horizon_seconds]
    finite = np.abs(pred[np.isfinite(pred)])
    if finite.size == 0:
        raise ValueError("no finite predictions")
    threshold = float(np.quantile(finite, quantile))
    totals = np.zeros(len(delays))
    counts = np.zeros(len(delays))
    for key, p in _per_group(pred, groups):
        rows = load_by_group(store, key)
        if len(rows) != len(p):
            raise ValueError(f"{key}: predictions do not match the shard")
        strong = np.isfinite(p) & (np.abs(p) >= threshold)
        for i, delay in enumerate(delays):
            returns = delayed_returns_bps(rows["ts"], rows["mid"], delay,
                                          horizon_seconds)
            chosen = strong & np.isfinite(returns)
            totals[i] += float((np.sign(p[chosen]) * returns[chosen]).sum())
            counts[i] += int(chosen.sum())
    means = np.divide(totals, counts, out=np.full(len(delays), np.nan),
                      where=counts > 0)
    return Curve("signed_bps_by_delay_seconds", list(delays), means.tolist())


def format_curve(curve: Curve) -> str:
    lines = [curve.name]
    lines += [f"  {x:>10g}  {y: .5f}" for x, y in zip(curve.x, curve.y)]
    return "\n".join(lines)
