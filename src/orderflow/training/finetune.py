"""Fine-tune the pretrained backbone to predict forward returns, one fold at a time."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..config import Config
from ..cv.splits import Fold, session_purge_mask
from ..data.dataset import WindowDataset, fit_label_scale, make_loader
from ..data.shards import ShardStore
from ..eval.metrics import information_coefficient
from ..models.backbone import OrderFlowModel
from .common import (MetricLogger, autocast, default_device, load_checkpoint,
                     save_checkpoint, seed_everything, set_lr, to_device,
                     warmup_cosine)
from .losses import finetune_loss
from .predict import predict_rows


@dataclass
class FoldResult:
    fold: int
    checkpoint: Path
    label_scale: float
    valid_ic: float


class PurgedDataset(WindowDataset):
    """Training windows with the end-of-day tail removed from the loss."""

    def __init__(self, *args, session_end: float, embargo: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.session_end = session_end
        self.embargo = embargo

    def __getitem__(self, index: int):
        item = super().__getitem__(index)
        start = int(item["start"])
        shard = int(np.searchsorted(self.row_offsets, start, side="right")) - 1
        rows, _ = self._open(shard)
        local = start - self.row_offsets[shard]
        keep = session_purge_mask(rows["ts"][local:local + self.seq_len],
                                  self.horizon, self.session_end, self.embargo)
        item["mask"] = item["mask"] & torch.from_numpy(keep)
        return item


def build_optimizer(model: OrderFlowModel, cfg: Config) -> torch.optim.Optimizer:
    """Layer-wise decayed rates: lower layers move less than upper ones."""
    fcfg = cfg.finetune
    groups = model.layer_groups()
    params = []
    for depth, group in enumerate(groups):
        lr = fcfg.lr * fcfg.layer_decay ** (len(groups) - 1 - depth)
        params.append({"params": group, "lr": lr, "base_lr": lr,
                       "backbone": True})
    params.append({"params": list(model.returns.parameters()),
                   "lr": fcfg.head_lr, "base_lr": fcfg.head_lr,
                   "backbone": False})
    return torch.optim.AdamW(params, weight_decay=fcfg.weight_decay)


def set_backbone_trainable(model: OrderFlowModel, trainable: bool) -> None:
    for group in model.layer_groups():
        for param in group:
            param.requires_grad_(trainable)


def train_fold(cfg: Config, store: ShardStore, fold: Fold,
               symbols: Sequence[str], pretrained: str | Path | None,
               out_dir: str | Path) -> FoldResult:
    """Train on ``fold.train_days`` and early-stop on validation IC."""
    fold.check()
    seed_everything(cfg.seed + fold.index)
    fcfg = cfg.finetune
    device = default_device()
    out_dir = Path(out_dir)
    checkpoint = out_dir / f"teacher_fold{fold.index}.pt"

    train_shards = store.select(fold.train_days, symbols)
    valid_shards = store.select(fold.valid_days, symbols)
    scale = fit_label_scale(store, train_shards, cfg.data.horizon_seconds)

    train_set = PurgedDataset(
        store, train_shards, cfg.data.seq_len, cfg.data.stride,
        horizon=cfg.data.horizon_seconds, label_scale=scale,
        burn_in=fcfg.burn_in, session_end=cfg.data.session_end_seconds,
        embargo=cfg.cv.embargo_seconds)
    valid_set = WindowDataset(
        store, valid_shards, cfg.data.seq_len,
        cfg.data.seq_len - fcfg.burn_in, horizon=cfg.data.horizon_seconds,
        label_scale=scale, burn_in=fcfg.burn_in)
    if len(train_set) == 0 or len(valid_set) == 0:
        raise ValueError(f"fold {fold.index}: empty train or validation set")

    model = OrderFlowModel(cfg.teacher)
    if pretrained:
        load_checkpoint(pretrained, model)
    model.to(device)
    optimizer = build_optimizer(model, cfg)
    loader = make_loader(train_set, fcfg.batch_size, shuffle=True,
                         num_workers=cfg.data.num_workers)
    total_steps = len(loader) * fcfg.epochs
    logger = MetricLogger(out_dir / f"finetune_fold{fold.index}.jsonl")
    valid_labels = valid_set.all_labels()

    best_ic, stale, step = -np.inf, 0, 0
    for epoch in range(fcfg.epochs):
        set_backbone_trainable(model, epoch >= fcfg.freeze_epochs)
        model.train()
        running, batches = 0.0, 0
        for batch in loader:
            batch = to_device(batch, device)
            set_lr(optimizer, warmup_cosine(step, total_steps // 20, total_steps))
            with autocast(device, fcfg.amp):
                pred = model(batch["tokens"], task="return")
                loss = finetune_loss(pred, batch["label"], batch["mask"],
                                     fcfg.huber_delta, fcfg.ic_loss_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), fcfg.grad_clip)
            optimizer.step()
            step += 1
            running += float(loss.detach())
            batches += 1

        model.eval()
        preds = predict_rows(lambda t: model(t, task="return"), valid_set,
                             device, fcfg.batch_size)
        ic = information_coefficient(preds, valid_labels)
        logger.log(fold=fold.index, epoch=epoch,
                   train_loss=running / max(1, batches), valid_ic=ic)
        if ic > best_ic:
            best_ic, stale = ic, 0
            save_checkpoint(checkpoint, model, label_scale=scale,
                            valid_ic=float(ic), fold=fold.index)
        else:
            stale += 1
            if stale > fcfg.patience:
                break

    if not checkpoint.exists():
        raise RuntimeError("validation IC was never finite; check the labels")
    return FoldResult(fold.index, checkpoint, scale, float(best_ic))


def score_fold(cfg: Config, store: ShardStore, result: FoldResult,
               days: Sequence[str], symbols: Sequence[str]):
    """Out-of-sample predictions, labels, timestamps and group keys."""
    device = default_device()
    model = OrderFlowModel(cfg.teacher)
    load_checkpoint(result.checkpoint, model)
    model.to(device).eval()
    shards = store.select(days, symbols)
    dataset = WindowDataset(
        store, shards, cfg.data.seq_len,
        cfg.data.seq_len - cfg.finetune.burn_in,
        horizon=cfg.data.horizon_seconds, label_scale=result.label_scale,
        burn_in=cfg.finetune.burn_in)
    preds = predict_rows(lambda t: model(t, task="return"), dataset, device,
                         cfg.finetune.batch_size)
    groups = np.concatenate(
        [np.full(s.events, f"{s.day}/{s.symbol}") for s in dataset.shards]
    ) if dataset.shards else np.empty(0, dtype=str)
    return preds, dataset.all_labels(), dataset.column("ts"), groups
