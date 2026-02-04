"""Break-even trading cost of a signal.

The simulated policy holds +1, -1 or 0 units: it goes long above an entry
threshold, short below its negative, and flattens at the end of a holding
period. The break-even cost is gross PnL divided by turnover, i.e. the one-way
cost per unit traded at which net PnL is zero.

This marks at mid and ignores queue position, latency and impact, so it is an
upper bound on what is achievable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.schema import NS_PER_SECOND


@dataclass
class CostResult:
    threshold: float
    trades: int
    turnover: float
    gross_bps: float
    breakeven_bps: float

    def net_bps(self, cost_bps: float) -> float:
        return self.gross_bps - cost_bps * self.turnover


def simulate(pred: np.ndarray, label: np.ndarray, ts: np.ndarray,
             groups: np.ndarray, threshold: float,
             hold_seconds: float) -> CostResult:
    """Non-overlapping trades: a new position is opened only when flat.

    ``label`` must be the return over ``hold_seconds`` so that each entry's PnL
    is exactly ``side * label``. A round trip is two units of turnover.
    """
    hold = int(hold_seconds * NS_PER_SECOND)
    valid = np.isfinite(pred) & np.isfinite(label) & (np.abs(pred) > threshold)
    candidates = np.flatnonzero(valid)
    gross = 0.0
    trades = 0
    free_at: dict[str, int] = {}
    for index in candidates:
        key = str(groups[index])
        time = int(ts[index])
        if time < free_at.get(key, -1):
            continue
        gross += float(np.sign(pred[index]) * label[index])
        trades += 1
        free_at[key] = time + hold
    turnover = 2.0 * trades
    breakeven = gross / turnover if turnover else float("nan")
    return CostResult(float(threshold), trades, turnover, gross, breakeven)


def threshold_sweep(pred: np.ndarray, label: np.ndarray, ts: np.ndarray,
                    groups: np.ndarray, hold_seconds: float,
                    quantiles=(0.5, 0.75, 0.9, 0.95, 0.99)) -> list[CostResult]:
    """Thresholds are quantiles of ``|pred|``.

    Picking the best row after looking at test results is in-sample selection;
    choose the quantile on validation data.
    """
    finite = np.abs(pred[np.isfinite(pred)])
    if finite.size == 0:
        return []
    return [
        simulate(pred, label, ts, groups, float(np.quantile(finite, q)),
                 hold_seconds)
        for q in quantiles
    ]


def format_sweep(results: list[CostResult]) -> str:
    lines = [f"{'threshold':>10} {'trades':>8} {'gross bps':>10} {'breakeven':>10}"]
    for r in results:
        lines.append(f"{r.threshold:10.4f} {r.trades:8d} {r.gross_bps:10.2f} "
                     f"{r.breakeven_bps:10.3f}")
    return "\n".join(lines)
