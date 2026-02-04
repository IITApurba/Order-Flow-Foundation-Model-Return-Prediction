"""LightGBM benchmark trained on the same folds, labels and purging."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import Config
from ..cv.splits import Fold, session_purge_mask
from ..data.labels import forward_returns_bps
from ..data.shards import ShardInfo, ShardStore
from .features import build_features


def assemble(cfg: Config, store: ShardStore, shards: Sequence[ShardInfo],
             sample_every: int, purge: bool):
    """Feature matrix, labels, timestamps and groups for a set of shards.

    Features are computed on the full day and subsampled afterwards, so rolling
    windows are unaffected by ``sample_every``.
    """
    xs, ys, times, groups, names = [], [], [], [], []
    for info in shards:
        rows = np.asarray(store.load(info))
        labels = forward_returns_bps(rows["ts"], rows["mid"],
                                     cfg.data.horizon_seconds)
        features, names = build_features(rows)
        keep = np.isfinite(labels)
        if purge:
            keep &= session_purge_mask(
                rows["ts"], cfg.data.horizon_seconds,
                cfg.data.session_end_seconds, cfg.cv.embargo_seconds)
        index = np.flatnonzero(keep)[::sample_every]
        xs.append(features[index])
        ys.append(labels[index])
        times.append(rows["ts"][index])
        groups.append(np.full(len(index), f"{info.day}/{info.symbol}"))
    if not xs:
        raise ValueError("no shards selected")
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(times),
            np.concatenate(groups), names)


def train_lgbm(cfg: Config, store: ShardStore, fold: Fold,
               symbols: Sequence[str], out_dir: str | Path):
    import lightgbm as lgb

    bcfg = cfg.baseline
    x_train, y_train, _, _, names = assemble(
        cfg, store, store.select(fold.train_days, symbols),
        bcfg.sample_every, purge=True)
    x_valid, y_valid, _, _, _ = assemble(
        cfg, store, store.select(fold.valid_days, symbols),
        bcfg.sample_every, purge=False)

    clip = float(np.quantile(np.abs(y_train), 0.999)) or 1.0
    y_train = np.clip(y_train, -clip, clip)

    params = {
        "objective": "huber",
        "alpha": max(1e-3, float(np.std(y_train))),
        "num_leaves": bcfg.num_leaves,
        "learning_rate": bcfg.learning_rate,
        "min_data_in_leaf": bcfg.min_data_in_leaf,
        "feature_fraction": bcfg.feature_fraction,
        "bagging_fraction": bcfg.bagging_fraction,
        "bagging_freq": 1,
        "lambda_l2": bcfg.lambda_l2,
        "seed": cfg.seed,
        "verbosity": -1,
        "metric": "None",
    }

    def ic_metric(preds: np.ndarray, data):
        labels = data.get_label()
        if np.std(preds) == 0:
            return "ic", 0.0, True
        return "ic", float(np.corrcoef(preds, labels)[0, 1]), True

    train_set = lgb.Dataset(x_train, y_train, feature_name=names)
    valid_set = lgb.Dataset(x_valid, y_valid, reference=train_set)
    booster = lgb.train(
        params, train_set, num_boost_round=bcfg.n_estimators,
        valid_sets=[valid_set], feval=ic_metric,
        callbacks=[lgb.early_stopping(bcfg.early_stopping, verbose=False),
                   lgb.log_evaluation(200)])
    out = Path(out_dir) / f"lgbm_fold{fold.index}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out))
    return booster


def score_lgbm(cfg: Config, store: ShardStore, booster,
               days: Sequence[str], symbols: Sequence[str]):
    """Score every event (no subsampling), matching the neural evaluation."""
    preds, labels, times, groups = [], [], [], []
    for info in store.select(days, symbols):
        rows = np.asarray(store.load(info))
        features, _ = build_features(rows)
        preds.append(booster.predict(features,
                                     num_iteration=booster.best_iteration))
        labels.append(forward_returns_bps(rows["ts"], rows["mid"],
                                          cfg.data.horizon_seconds))
        times.append(rows["ts"])
        groups.append(np.full(len(rows), f"{info.day}/{info.symbol}"))
    if not preds:
        empty = np.empty(0)
        return empty, empty, empty, np.empty(0, dtype=str)
    return (np.concatenate(preds), np.concatenate(labels),
            np.concatenate(times), np.concatenate(groups))


def importance_table(booster, top: int = 20) -> list[tuple[str, float]]:
    gains = booster.feature_importance(importance_type="gain")
    pairs = sorted(zip(booster.feature_name(), gains), key=lambda p: -p[1])
    total = float(sum(gains)) or 1.0
    return [(name, float(gain) / total) for name, gain in pairs[:top]]
