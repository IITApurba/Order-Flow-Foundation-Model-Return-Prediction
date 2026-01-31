"""Self-supervised next-event pretraining.

Pretraining sees only the days and symbols it is handed. The caller must pass
data that precedes every evaluation window: unlabelled test data still leaks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch

from ..config import Config
from ..data.dataset import WindowDataset, make_loader
from ..data.shards import ShardInfo, ShardStore
from ..models.backbone import OrderFlowModel, count_parameters
from . import distributed
from .common import (MetricLogger, autocast, default_device, load_checkpoint,
                     save_checkpoint, seed_everything, set_lr, split_decay,
                     to_device, warmup_cosine)
from .losses import next_event_loss


def pretrain(cfg: Config, store: ShardStore, shards: Sequence[ShardInfo],
             out_path: str | Path, resume: bool = True) -> Path:
    out_path = Path(out_path)
    pcfg = cfg.pretrain
    distributed.setup()
    seed_everything(cfg.seed + distributed.rank())
    device = default_device()

    dataset = WindowDataset(store, shards, cfg.data.seq_len, cfg.data.stride)
    if len(dataset) == 0:
        raise ValueError("no windows: shards are shorter than data.seq_len")
    sampler = distributed.sampler_for(dataset, shuffle=True, seed=cfg.seed)
    loader = make_loader(dataset, pcfg.batch_size, shuffle=True,
                         num_workers=cfg.data.num_workers, sampler=sampler)

    model = OrderFlowModel(cfg.teacher).to(device)
    optimizer = torch.optim.AdamW(split_decay(model, pcfg.weight_decay),
                                  lr=pcfg.lr, betas=(0.9, 0.98))
    steps_per_epoch = max(1, len(loader) // pcfg.accumulate)
    total_steps = pcfg.max_steps or steps_per_epoch * pcfg.epochs

    step = 0
    latest = out_path.with_name(out_path.stem + ".latest.pt")
    if resume and latest.exists():
        payload = load_checkpoint(latest, model)
        optimizer.load_state_dict(payload["optimizer"])
        step = payload["step"]

    wrapped = distributed.wrap(model, device)
    logger = MetricLogger(Path(cfg.run_dir) / "pretrain.jsonl",
                          quiet=not distributed.is_main())
    logger.log(params=count_parameters(model), windows=len(dataset),
               total_steps=total_steps, start_step=step)

    wrapped.train()
    epoch = step // steps_per_epoch
    micro = 0
    while step < total_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            tokens = to_device(batch, device)["tokens"]
            with autocast(device, pcfg.amp):
                logits = wrapped(tokens, task="next_event")
                loss, parts = next_event_loss(logits, tokens, pcfg.field_weights)
            (loss / pcfg.accumulate).backward()
            micro += 1
            if micro % pcfg.accumulate:
                continue
            multiplier = warmup_cosine(step, pcfg.warmup_steps, total_steps)
            set_lr(optimizer, multiplier)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                  pcfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % pcfg.log_every == 0:
                logger.log(step=step, loss=float(loss.detach()),
                           grad_norm=float(norm), lr=pcfg.lr * multiplier,
                           **parts)
            if step % pcfg.ckpt_every == 0 and distributed.is_main():
                save_checkpoint(latest, model, step=step,
                                optimizer=optimizer.state_dict())
            if step >= total_steps:
                break
        epoch += 1

    if distributed.is_main():
        save_checkpoint(out_path, model, step=step, config=cfg.to_dict())
    distributed.teardown()
    return out_path


@torch.no_grad()
def evaluate_next_event(model: OrderFlowModel, loader, device: torch.device,
                        weights: dict[str, float]) -> dict[str, float]:
    """Held-out per-field cross-entropy, for monitoring representation quality."""
    model.eval()
    totals: dict[str, float] = {}
    batches = 0
    for batch in loader:
        tokens = batch["tokens"].to(device)
        logits = model(tokens, task="next_event")
        _, parts = next_event_loss(logits, tokens, weights)
        for name, value in parts.items():
            totals[name] = totals.get(name, 0.0) + value
        batches += 1
    return {name: value / max(1, batches) for name, value in totals.items()}
