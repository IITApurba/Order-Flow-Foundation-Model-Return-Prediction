"""Command line entry point: ``python -m orderflow.cli <stage> --config ...``."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import pipeline
from .config import Config, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="orderflow")
    sub = parser.add_subparsers(dest="command", required=True)

    def stage(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", default=None, help="YAML config file")
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override, e.g. --set data.seq_len=256")
        return p

    synth = stage("synth", "generate synthetic shards")
    synth.add_argument("--days", type=int, default=40)
    synth.add_argument("--symbols", type=int, default=5)
    synth.add_argument("--minutes", type=float, default=30.0)

    ingest = stage("ingest", "parse ITCH files into shards")
    ingest.add_argument("--workers", type=int, default=1,
                        help="processes, one day each; 0 = half the cores")
    decay = stage("decay", "signal decay over horizon and entry latency")
    decay.add_argument("--predictions", required=True, help="preds_*.npz file")
    stage("quality", "report data-quality problems")
    stage("plan", "show folds and held-out symbols")
    stage("pretrain", "next-event pretraining")
    stage("finetune", "walk-forward fine-tuning and scoring")
    stage("baseline", "LightGBM benchmark")
    stage("distill", "distil teacher into the student")
    export = stage("export", "write C++ weights")
    export.add_argument("--fold", type=int, default=None)
    stage("evaluate", "write REPORT.md")

    parity = stage("parity", "write C++ parity vectors")
    parity.add_argument("--checkpoint", required=True)
    parity.add_argument("--events", type=int, default=5000)
    parity.add_argument("--out", default="runs/parity")
    return parser


def _run_parity(cfg: Config, args: argparse.Namespace) -> None:
    from .data.synthetic import generate_day
    from .export.parity import write_parity_vectors

    start = cfg.data.session_start_seconds
    messages = generate_day("PARITY", 0, start, start + 600)[:args.events]
    out = write_parity_vectors(Path(args.checkpoint), cfg.student, messages,
                               args.out)
    print(f"wrote {out}")


def _run_parallel_ingest(cfg: Config, workers: int) -> None:
    from .data.parallel import ingest_parallel
    from .data.quality import check_store, format_reports

    store = ingest_parallel(cfg.data.raw_dir, cfg.data.shard_dir,
                            cfg.data.symbols, cfg.data.session_start_seconds,
                            cfg.data.session_end_seconds, workers=workers)
    print(format_reports(check_store(store)))


def _run_decay(cfg: Config, predictions: str) -> None:
    from .eval.decay import format_curve, horizon_decay, latency_decay
    from .eval.report import PredictionSet

    store = pipeline.open_store(cfg)
    pred, _, _, groups = PredictionSet.load(predictions).arrays()
    print(format_curve(horizon_decay(store, pred, groups)))
    print(format_curve(latency_decay(store, pred, groups,
                                     cfg.data.horizon_seconds)))


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.set)
    Path(cfg.run_dir).mkdir(parents=True, exist_ok=True)

    if args.command == "synth":
        pipeline.run_synth(cfg, args.days, args.symbols, args.minutes)
    elif args.command == "ingest":
        if args.workers == 1:
            pipeline.run_ingest(cfg)
        else:
            _run_parallel_ingest(cfg, args.workers)
    elif args.command == "decay":
        _run_decay(cfg, args.predictions)
    elif args.command == "quality":
        store = pipeline.open_store(cfg)
        print(pipeline.format_reports(pipeline.check_store(store)))
    elif args.command == "plan":
        store = pipeline.open_store(cfg)
        folds, _, holdout = pipeline.plan(cfg, store)
        print(pipeline.describe(folds, set(holdout)))
    elif args.command == "pretrain":
        cfg.save(Path(cfg.run_dir) / "config.json")
        pipeline.run_pretrain(cfg)
    elif args.command == "finetune":
        pipeline.run_finetune(cfg)
    elif args.command == "baseline":
        pipeline.run_baseline(cfg)
    elif args.command == "distill":
        pipeline.run_distill(cfg)
    elif args.command == "export":
        pipeline.run_export(cfg, args.fold)
    elif args.command == "evaluate":
        pipeline.run_evaluate(cfg)
    elif args.command == "parity":
        _run_parity(cfg, args)


if __name__ == "__main__":
    main()
