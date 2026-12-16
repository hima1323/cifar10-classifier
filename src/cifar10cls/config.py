"""Training configuration, loadable from YAML and overridable from the command line."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .data import AugmentConfig


@dataclass
class TrainConfig:
    model: str = "resnet18"
    epochs: int = 30
    batch_size: int = 512
    lr: float = 0.1  # peak learning rate of the one-cycle schedule
    momentum: float = 0.9
    weight_decay: float = 5e-4
    nesterov: bool = True
    label_smoothing: float = 0.1
    pct_start: float = 0.25  # fraction of steps spent warming up
    mix: str = "none"  # "none", "mixup", "cutmix" or "both"
    mix_prob: float = 0.5
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    amp: bool = True  # mixed precision on CUDA and MPS; ignored on CPU
    channels_last: bool = True
    compile: bool = False  # torch.compile (PyTorch 2.x, CUDA recommended)
    grad_clip: float = 0.0
    device: str = "auto"
    num_workers: int = 4
    seed: int = 42
    data_dir: str = "data"
    output_dir: str = "runs/resnet18"
    fake_data: bool = False
    subset: int = 0  # 0 means the full dataset
    max_steps: int = 0  # stop each epoch early (0 = no limit); for smoke tests
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        data = dict(data)
        aug = data.pop("augment", None) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(augment=AugmentConfig(**aug), **data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
