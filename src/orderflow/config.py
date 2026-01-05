"""Typed experiment configuration loaded from YAML.

Every stage reads the same :class:`Config`, so a run is reproducible from one
file. Unknown keys raise instead of being ignored: a silently misspelt
``embargo_seconds`` is a leakage bug.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    shard_dir: str = "data/shards"
    symbols: list[str] = field(default_factory=list)  # empty = all found
    horizon_seconds: float = 10.0
    session_start_seconds: float = 34_200.0  # 09:30 local
    session_end_seconds: float = 57_600.0    # 16:00 local
    seq_len: int = 1024
    stride: int = 512
    num_workers: int = 4


@dataclass
class TeacherConfig:
    d_model: int = 384
    n_layers: int = 10
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dropout: float = 0.0
    use_cuda_kernels: bool = True
    grad_checkpoint: bool = False


@dataclass
class StudentConfig:
    d_embed: int = 64
    d_hidden: int = 128
    d_head: int = 128


@dataclass
class PretrainConfig:
    batch_size: int = 64
    epochs: int = 3
    lr: float = 6e-4
    weight_decay: float = 0.05
    warmup_steps: int = 2000
    grad_clip: float = 1.0
    accumulate: int = 1
    amp: bool = True
    log_every: int = 100
    ckpt_every: int = 2000
    max_steps: int = 0  # 0 = run all epochs
    field_weights: dict[str, float] = field(
        default_factory=lambda: {
            "etype": 1.0, "side": 0.5, "price": 1.0, "size": 0.5, "dt": 0.5,
        }
    )


@dataclass
class FinetuneConfig:
    batch_size: int = 64
    epochs: int = 4
    lr: float = 1e-4
    head_lr: float = 1e-3
    layer_decay: float = 0.8
    freeze_epochs: int = 1
    weight_decay: float = 0.05
    huber_delta: float = 1.0
    ic_loss_weight: float = 0.1
    grad_clip: float = 1.0
    amp: bool = True
    patience: int = 2
    burn_in: int = 128  # positions excluded from the loss at window start


@dataclass
class CVConfig:
    n_folds: int = 5
    min_train_days: int = 20
    test_days: int = 5
    valid_days: int = 3
    embargo_seconds: float = 60.0
    unseen_fraction: float = 0.2
    seed: int = 7


@dataclass
class DistillConfig:
    batch_size: int = 128
    epochs: int = 6
    lr: float = 2e-3
    weight_decay: float = 0.01
    alpha: float = 0.7          # weight on matching the teacher
    aux_weight: float = 0.05    # next-event auxiliary loss
    grad_clip: float = 1.0
    seq_len: int = 2048         # long windows approximate streaming state
    burn_in: int = 256


@dataclass
class BaselineConfig:
    num_leaves: int = 63
    learning_rate: float = 0.02
    n_estimators: int = 3000
    min_data_in_leaf: int = 2000
    feature_fraction: float = 0.7
    bagging_fraction: float = 0.7
    lambda_l2: float = 5.0
    early_stopping: int = 100
    sample_every: int = 20


@dataclass
class Config:
    run_dir: str = "runs/default"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    student: StudentConfig = field(default_factory=StudentConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))


def _coerce(current: Any, value: Any) -> Any:
    """YAML 1.1 reads ``6e-4`` as a string; coerce using the default's type."""
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise TypeError(f"expected a boolean, got {value!r}")
        return value
    if isinstance(current, float):
        return float(value)
    if isinstance(current, int):
        return int(value)
    return value


def _merge(obj: Any, updates: Mapping[str, Any], prefix: str = "") -> None:
    names = {f.name for f in dataclasses.fields(obj)}
    for key, value in updates.items():
        if key not in names:
            raise KeyError(f"unknown config key: {prefix}{key}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, Mapping):
                raise TypeError(f"{prefix}{key} must be a mapping")
            _merge(current, value, f"{prefix}{key}.")
        else:
            setattr(obj, key, _coerce(current, value))


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply ``section.key=value`` strings from the command line."""
    import yaml

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key=value: {item!r}")
        dotted, raw = item.split("=", 1)
        nested: Any = yaml.safe_load(raw)
        for part in reversed(dotted.split(".")):
            nested = {part: nested}
        _merge(cfg, nested)
    return cfg


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> Config:
    cfg = Config()
    if path:
        import yaml

        loaded = yaml.safe_load(Path(path).read_text()) or {}
        _merge(cfg, loaded)
    return apply_overrides(cfg, overrides or [])
