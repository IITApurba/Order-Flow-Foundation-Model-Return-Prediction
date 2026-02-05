"""Collect out-of-sample predictions and write a comparison report."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .cost import threshold_sweep
from .metrics import hit_rate, ic_by_time_of_day, r_squared, summarise_ic


@dataclass
class PredictionSet:
    """Pooled out-of-sample predictions for one model and one universe."""

    model: str
    universe: str  # "seen" or "unseen"
    pred: list[np.ndarray] = field(default_factory=list)
    label: list[np.ndarray] = field(default_factory=list)
    ts: list[np.ndarray] = field(default_factory=list)
    groups: list[np.ndarray] = field(default_factory=list)

    def add(self, pred, label, ts, groups) -> None:
        if not (len(pred) == len(label) == len(ts) == len(groups)):
            raise ValueError("misaligned prediction arrays")
        self.pred.append(np.asarray(pred))
        self.label.append(np.asarray(label))
        self.ts.append(np.asarray(ts))
        self.groups.append(np.asarray(groups))

    def arrays(self):
        return tuple(np.concatenate(x) if x else np.empty(0)
                     for x in (self.pred, self.label, self.ts, self.groups))

    def save(self, directory: str | Path) -> Path:
        pred, label, ts, groups = self.arrays()
        path = Path(directory) / f"preds_{self.model}_{self.universe}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, pred=pred, label=label, ts=ts, groups=groups)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "PredictionSet":
        _, model, universe = Path(path).stem.split("_", 2)
        data = np.load(path)
        out = cls(model, universe)
        out.add(data["pred"], data["label"], data["ts"], data["groups"])
        return out


def evaluate(predictions: PredictionSet, hold_seconds: float) -> dict:
    pred, label, ts, groups = predictions.arrays()
    return {
        "model": predictions.model,
        "universe": predictions.universe,
        "ic": asdict(summarise_ic(pred, label, groups)),
        "r_squared": r_squared(pred, label),
        "hit_rate_top_decile": hit_rate(pred, label),
        "ic_by_time": ic_by_time_of_day(pred, label, ts),
        "costs": [asdict(c) for c in
                  threshold_sweep(pred, label, ts, groups, hold_seconds)],
    }


def render_markdown(results: list[dict]) -> str:
    lines = [
        "# Out-of-sample results",
        "",
        "| model | universe | IC | 95% CI | rank IC | R² | hit@10% | best break-even (bps) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        ic = r["ic"]
        costs = [c["breakeven_bps"] for c in r["costs"] if c["trades"] >= 100]
        best = f"{max(costs):.3f}" if costs else "n/a"
        lines.append(
            f"| {r['model']} | {r['universe']} | {ic['pooled']:.4f} | "
            f"[{ic['ci_low']:.4f}, {ic['ci_high']:.4f}] | {ic['rank']:.4f} | "
            f"{r['r_squared']:.5f} | {r['hit_rate_top_decile']:.3f} | {best} |")
    lines += [
        "",
        "Confidence intervals resample whole symbol-days. The best break-even "
        "column picks a threshold on test data and is optimistic.",
    ]
    return "\n".join(lines) + "\n"


def write_report(run_dir: str | Path, hold_seconds: float) -> Path:
    run_dir = Path(run_dir)
    files = sorted(run_dir.glob("preds_*.npz"))
    if not files:
        raise FileNotFoundError(f"no predictions in {run_dir}")
    results = [evaluate(PredictionSet.load(f), hold_seconds) for f in files]
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    out = run_dir / "REPORT.md"
    out.write_text(render_markdown(results))
    return out
