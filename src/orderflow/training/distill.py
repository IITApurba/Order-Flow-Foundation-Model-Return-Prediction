"""Distil the Mamba teacher into the GRU student.

Teacher and student see the same window. Windows are longer than the teacher's
so the student learns behaviour closer to live streaming, where its state is
carried across the whole session.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..config import Config
from ..cv.splits import Fold
from ..data.dataset import WindowDataset, make_loader
from ..data.shards import ShardStore
from ..eval.metrics import information_coefficient
from ..models.backbone import OrderFlowModel
from ..models.student import StudentModel
from .common import (MetricLogger, default_device, load_checkpoint,
                     save_checkpoint, seed_everything, set_lr, split_decay,
                     to_device, warmup_cosine)
from .losses import distill_loss, next_event_loss
from .predict import predict_rows


def chunked_teacher(teacher: OrderFlowModel, tokens: torch.Tensor,
                    chunk: int, burn_in: int) -> torch.Tensor:
    """Run the teacher on its training window length over a longer sequence.

    Each chunk is prefixed with ``burn_in`` events of history, so every output
    after the first chunk has warm context.
    """
    length = tokens.shape[1]
    if length <= chunk:
        return teacher(tokens, task="return")
    outputs = [teacher(tokens[:, :chunk], task="return")]
    done = chunk
    while done < length:
        end = min(length, done + chunk - burn_in)
        context = tokens[:, done - burn_in:end]
        outputs.append(teacher(context, task="return")[:, burn_in:])
        done = end
    return torch.cat(outputs, dim=1)


def distill(cfg: Config, store: ShardStore, fold: Fold, symbols: Sequence[str],
            teacher_ckpt: str | Path, out_dir: str | Path) -> Path:
    fold.check()
    dcfg = cfg.distill
    seed_everything(cfg.seed)
    device = default_device()
    out_dir = Path(out_dir)
    out_path = out_dir / f"student_fold{fold.index}.pt"

    teacher = OrderFlowModel(cfg.teacher)
    payload = load_checkpoint(teacher_ckpt, teacher)
    scale = float(payload["label_scale"])
    teacher.to(device).eval()
    for param in teacher.parameters():
        param.requires_grad_(False)

    train_set = WindowDataset(
        store, store.select(fold.train_days, symbols), dcfg.seq_len,
        dcfg.seq_len // 2, horizon=cfg.data.horizon_seconds,
        label_scale=scale, burn_in=dcfg.burn_in)
    valid_set = WindowDataset(
        store, store.select(fold.valid_days, symbols), dcfg.seq_len,
        dcfg.seq_len - dcfg.burn_in, horizon=cfg.data.horizon_seconds,
        label_scale=scale, burn_in=dcfg.burn_in)
    if len(train_set) == 0 or len(valid_set) == 0:
        raise ValueError("empty distillation data; lower distill.seq_len")

    student = StudentModel(cfg.student).to(device)
    optimizer = torch.optim.AdamW(split_decay(student, dcfg.weight_decay),
                                  lr=dcfg.lr)
    loader = make_loader(train_set, dcfg.batch_size, shuffle=True,
                         num_workers=cfg.data.num_workers)
    total_steps = len(loader) * dcfg.epochs
    logger = MetricLogger(out_dir / "distill.jsonl")
    logger.log(student_params=student.inference_parameters())
    valid_labels = valid_set.all_labels()

    best_ic, step = -np.inf, 0
    for epoch in range(dcfg.epochs):
        student.train()
        running, batches = 0.0, 0
        for batch in loader:
            batch = to_device(batch, device)
            tokens = batch["tokens"]
            with torch.no_grad():
                soft = chunked_teacher(teacher, tokens, cfg.data.seq_len,
                                       cfg.finetune.burn_in)
            set_lr(optimizer, warmup_cosine(step, total_steps // 20, total_steps))
            pred, hidden, _ = student(tokens)
            loss = distill_loss(pred, soft, batch["label"], batch["mask"],
                                dcfg.alpha)
            if dcfg.aux_weight > 0:
                aux, _ = next_event_loss(student.aux(hidden), tokens,
                                         cfg.pretrain.field_weights)
                loss = loss + dcfg.aux_weight * aux
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), dcfg.grad_clip)
            optimizer.step()
            step += 1
            running += float(loss.detach())
            batches += 1

        student.eval()
        preds = predict_rows(lambda t: student(t)[0], valid_set, device,
                             dcfg.batch_size)
        ic = information_coefficient(preds, valid_labels)
        logger.log(epoch=epoch, train_loss=running / max(1, batches),
                   valid_ic=ic)
        if ic > best_ic:
            best_ic = ic
            save_checkpoint(out_path, student, label_scale=scale,
                            valid_ic=float(ic), fold=fold.index)

    if not out_path.exists():
        raise RuntimeError("validation IC was never finite")
    return out_path
