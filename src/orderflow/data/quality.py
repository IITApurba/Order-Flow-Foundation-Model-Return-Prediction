"""Per-shard data-quality checks. Bad days are reported before they train a model."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .schema import NS_PER_SECOND
from .shards import ShardInfo, ShardStore


@dataclass
class QualityReport:
    day: str
    symbol: str
    events: int
    unknown_rate: float
    crossed_rate: float
    max_gap_seconds: float
    median_spread_ticks: float
    max_abs_jump_bps: float
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass
class QualityLimits:
    min_events: int = 1000
    max_unknown_rate: float = 0.01
    max_crossed_rate: float = 0.001
    max_gap_seconds: float = 300.0
    max_jump_bps: float = 500.0


def check_shard(store: ShardStore, info: ShardInfo,
                limits: QualityLimits | None = None) -> QualityReport:
    limits = limits or QualityLimits()
    rows = store.load(info)
    total = max(1, info.events + info.unknown_refs + info.crossed)
    unknown_rate = info.unknown_refs / total
    crossed_rate = info.crossed / total
    if len(rows) > 1:
        max_gap = float(np.diff(rows["ts"]).max()) / NS_PER_SECOND
        spread = float(np.median(rows["spread"]))
        mid = np.asarray(rows["mid"])
        max_jump = float(np.abs(np.diff(mid) / mid[:-1]).max() * 1e4)
    else:
        max_gap = spread = max_jump = 0.0

    report = QualityReport(info.day, info.symbol, info.events, unknown_rate,
                           crossed_rate, max_gap, spread, max_jump)
    if info.events < limits.min_events:
        report.problems.append("too few events")
    if unknown_rate > limits.max_unknown_rate:
        report.problems.append("many unknown order references (capture gap?)")
    if crossed_rate > limits.max_crossed_rate:
        report.problems.append("book frequently crossed")
    if max_gap > limits.max_gap_seconds:
        report.problems.append("long silence (halt or gap)")
    if max_jump > limits.max_jump_bps:
        report.problems.append("mid jump (corporate action or bad price)")
    return report


def check_store(store: ShardStore,
                limits: QualityLimits | None = None) -> list[QualityReport]:
    return [check_shard(store, info, limits) for info in store.shards]


def format_reports(reports: list[QualityReport]) -> str:
    bad = [r for r in reports if not r.ok]
    lines = [f"{len(reports)} shards checked, {len(bad)} flagged"]
    for r in bad:
        lines.append(f"  {r.day} {r.symbol}: {'; '.join(r.problems)}")
    return "\n".join(lines)
