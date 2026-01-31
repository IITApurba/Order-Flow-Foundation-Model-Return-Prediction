"""Minimal DistributedDataParallel support for multi-GPU pretraining.

Activated by ``torchrun``, which sets ``RANK``, ``LOCAL_RANK`` and
``WORLD_SIZE``. Without them every helper is a no-op.
"""
from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import Dataset, DistributedSampler


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", 1))


def rank() -> int:
    return int(os.environ.get("RANK", 0))


def is_main() -> bool:
    return rank() == 0


def setup() -> None:
    if world_size() <= 1 or dist.is_initialized():
        return
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend=backend)


def teardown() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def wrap(model: nn.Module, device: torch.device) -> nn.Module:
    if world_size() <= 1:
        return model
    ids = [device.index] if device.type == "cuda" else None
    # Each task uses one head, so the other head's parameters get no gradient.
    return nn.parallel.DistributedDataParallel(
        model, device_ids=ids, find_unused_parameters=True)


def unwrap(model: nn.Module) -> nn.Module:
    return getattr(model, "module", model)


def sampler_for(dataset: Dataset, shuffle: bool, seed: int):
    if world_size() <= 1:
        return None
    return DistributedSampler(dataset, num_replicas=world_size(), rank=rank(),
                              shuffle=shuffle, seed=seed, drop_last=True)
