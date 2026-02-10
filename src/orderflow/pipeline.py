"""End-to-end stages. Each reads the config and the outputs of earlier stages."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from .config import Config
from .cv.splits import Fold, describe, unseen_symbols, walk_forward
from .data.itch import parse_itch_file
from .data.quality import check_store, format_reports
from .data.shards import ShardStore
from .data.synthetic import generate_day
from .eval.report import PredictionSet, write_report


def open_store(cfg: Config) -> ShardStore:
    store = ShardStore(cfg.data.shard_dir)
    if not store.shards:
        raise SystemExit("no shards found: run `synth` or `ingest` first")
    return store


def plan(cfg: Config, store: ShardStore) -> tuple[list[Fold], list[str], list[str]]:
    """Folds plus the seen and unseen symbol lists, shared by every stage."""
    symbols = cfg.data.symbols or store.symbols()
    holdout = unseen_symbols(symbols, cfg.cv.unseen_fraction, cfg.cv.seed)
    seen = [s for s in symbols if s not in holdout]
    folds = walk_forward(store.days(), cfg.cv)
    return folds, seen, sorted(holdout)


def run_synth(cfg: Config, n_days: int, n_symbols: int, minutes: float) -> None:
    store = ShardStore(cfg.data.shard_dir)
    start = cfg.data.session_start_seconds
    end = min(cfg.data.session_end_seconds, start + minutes * 60)
    for d in range(n_days):
        day = f"2026{1 + d // 28:02d}{1 + d % 28:02d}"
        for s in range(n_symbols):
            symbol = f"SYN{s:02d}"
            messages = generate_day(symbol, d, start, end)
            info = store.write(day, symbol, messages, start,
                               cfg.data.session_end_seconds)
            print(f"{day} {symbol}: {info.events} events")
        store.save_manifest()


def run_ingest(cfg: Config) -> None:
    """Parse every ``<YYYYMMDD>*.itch[.gz]`` file under ``data.raw_dir``."""
    raw = Path(cfg.data.raw_dir)
    files = sorted(p for p in raw.glob("*") if ".itch" in p.name.lower())
    if not files:
        raise SystemExit(f"no ITCH files in {raw}")
    store = ShardStore(cfg.data.shard_dir)
    wanted = set(cfg.data.symbols) or None
    for path in files:
        day = path.name[:8]
        if not day.isdigit():
            raise SystemExit(f"file name must start with YYYYMMDD: {path.name}")
        for symbol, messages in parse_itch_file(path, wanted).items():
            info = store.write(day, symbol, messages,
                               cfg.data.session_start_seconds,
                               cfg.data.session_end_seconds)
            print(f"{day} {symbol}: {info.events} events")
        store.save_manifest()
    print(format_reports(check_store(store)))


def run_pretrain(cfg: Config) -> Path:
    from .training.pretrain import pretrain

    store = open_store(cfg)
    folds, seen, holdout = plan(cfg, store)
    print(describe(folds, set(holdout)))
    # One backbone for all folds, so it may only see the earliest train block.
    shards = store.select(folds[0].train_days, seen)
    print(f"pretraining on {sum(s.events for s in shards):,} events")
    return pretrain(cfg, store, shards, Path(cfg.run_dir) / "backbone.pt")


def run_finetune(cfg: Config) -> None:
    from .training.finetune import score_fold, train_fold

    store = open_store(cfg)
    folds, seen, holdout = plan(cfg, store)
    run_dir = Path(cfg.run_dir)
    backbone = run_dir / "backbone.pt"
    if not backbone.exists():
        print("warning: no pretrained backbone, training from scratch")
    pooled = {u: PredictionSet("teacher", u) for u in ("seen", "unseen")}
    results = []
    for fold in folds:
        result = train_fold(cfg, store, fold, seen,
                            backbone if backbone.exists() else None, run_dir)
        results.append({**asdict(result), "checkpoint": str(result.checkpoint)})
        for universe, symbols in (("seen", seen), ("unseen", holdout)):
            if symbols:
                pooled[universe].add(*score_fold(cfg, store, result,
                                                 fold.test_days, symbols))
    (run_dir / "folds.json").write_text(json.dumps(results, indent=2))
    for predictions in pooled.values():
        if predictions.pred:
            predictions.save(run_dir)


def run_baseline(cfg: Config) -> None:
    from .baselines.lgbm import score_lgbm, train_lgbm

    store = open_store(cfg)
    folds, seen, holdout = plan(cfg, store)
    pooled = {u: PredictionSet("lgbm", u) for u in ("seen", "unseen")}
    for fold in folds:
        booster = train_lgbm(cfg, store, fold, seen, cfg.run_dir)
        for universe, symbols in (("seen", seen), ("unseen", holdout)):
            if symbols:
                pooled[universe].add(*score_lgbm(cfg, store, booster,
                                                 fold.test_days, symbols))
    for predictions in pooled.values():
        if predictions.pred:
            predictions.save(cfg.run_dir)


def run_distill(cfg: Config) -> None:
    """Distil every fold's teacher and score the student out of sample."""
    from .models.student import StudentModel
    from .training.common import default_device, load_checkpoint
    from .training.distill import distill
    from .training.predict import predict_rows
    from .data.dataset import WindowDataset
    import numpy as np

    store = open_store(cfg)
    folds, seen, holdout = plan(cfg, store)
    run_dir = Path(cfg.run_dir)
    device = default_device()
    pooled = {u: PredictionSet("student", u) for u in ("seen", "unseen")}
    for fold in folds:
        teacher = run_dir / f"teacher_fold{fold.index}.pt"
        if not teacher.exists():
            raise SystemExit(f"missing {teacher}: run `finetune` first")
        path = distill(cfg, store, fold, seen, teacher, run_dir)
        student = StudentModel(cfg.student)
        scale = float(load_checkpoint(path, student)["label_scale"])
        student.to(device).eval()
        for universe, symbols in (("seen", seen), ("unseen", holdout)):
            shards = store.select(fold.test_days, symbols) if symbols else []
            dataset = WindowDataset(
                store, shards, cfg.distill.seq_len,
                cfg.distill.seq_len - cfg.distill.burn_in,
                horizon=cfg.data.horizon_seconds, label_scale=scale,
                burn_in=cfg.distill.burn_in)
            if len(dataset) == 0:
                continue
            preds = predict_rows(lambda t: student(t)[0], dataset, device,
                                 cfg.distill.batch_size)
            groups = np.concatenate(
                [np.full(s.events, f"{s.day}/{s.symbol}") for s in dataset.shards])
            pooled[universe].add(preds, dataset.all_labels(),
                                 dataset.column("ts"), groups)
    for predictions in pooled.values():
        if predictions.pred:
            predictions.save(run_dir)


def run_export(cfg: Config, fold: int | None = None) -> Path:
    from .export.weights import export_student

    run_dir = Path(cfg.run_dir)
    checkpoints = sorted(run_dir.glob("student_fold*.pt"),
                         key=lambda p: int(p.stem.rsplit("fold", 1)[1]))
    if not checkpoints:
        raise SystemExit("no student checkpoints: run `distill` first")
    chosen = (checkpoints[-1] if fold is None
              else run_dir / f"student_fold{fold}.pt")
    out = export_student(chosen, cfg.student, run_dir / "student.ofms")
    print(f"exported {chosen.name} -> {out}")
    return out


def run_evaluate(cfg: Config) -> None:
    out = write_report(cfg.run_dir, cfg.data.horizon_seconds)
    print(out.read_text())
