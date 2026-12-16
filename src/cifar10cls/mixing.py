"""Batch-level mixing augmentations: MixUp (Zhang et al., 2018) and CutMix (Yun et al., 2019).

Both return the mixed inputs together with the two label tensors and the mixing weight,
so the loss is ``lam * CE(out, y_a) + (1 - lam) * CE(out, y_b)``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2, generator: np.random.Generator | None = None):
    rng = generator or np.random.default_rng()
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    mixed = lam * x + (1.0 - lam) * x[index]
    return mixed, y, y[index], lam


def rand_bbox(h: int, w: int, lam: float, rng: np.random.Generator) -> tuple[int, int, int, int]:
    """A box covering about (1 - lam) of the image, centred uniformly at random."""
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h, cut_w = int(h * cut_ratio), int(w * cut_ratio)
    cy, cx = int(rng.integers(h)), int(rng.integers(w))
    y0, y1 = np.clip(cy - cut_h // 2, 0, h), np.clip(cy + cut_h // 2, 0, h)
    x0, x1 = np.clip(cx - cut_w // 2, 0, w), np.clip(cx + cut_w // 2, 0, w)
    return int(y0), int(y1), int(x0), int(x1)


def cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0, generator: np.random.Generator | None = None):
    rng = generator or np.random.default_rng()
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.0
    index = torch.randperm(x.size(0), device=x.device)
    h, w = x.shape[-2:]
    y0, y1, x0, x1 = rand_bbox(h, w, lam, rng)
    mixed = x.clone()
    mixed[:, :, y0:y1, x0:x1] = x[index, :, y0:y1, x0:x1]
    # Recompute lam from the clipped box so the label weights match the pixels.
    lam = 1.0 - ((y1 - y0) * (x1 - x0) / (h * w))
    return mixed, y, y[index], lam


def mixed_loss(criterion: nn.Module, logits: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float):
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)


class BatchMixer:
    """Applies MixUp or CutMix to a batch with probability ``prob``.

    ``mode`` is ``"none"``, ``"mixup"``, ``"cutmix"`` or ``"both"`` (picks one at random).
    """

    def __init__(self, mode: str = "none", mixup_alpha: float = 0.2, cutmix_alpha: float = 1.0,
                 prob: float = 0.5, seed: int | None = None):
        if mode not in {"none", "mixup", "cutmix", "both"}:
            raise ValueError(f"Unknown mixing mode '{mode}'")
        self.mode = mode
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.rng = np.random.default_rng(seed)

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        if self.mode == "none" or self.rng.random() > self.prob:
            return x, y, y, 1.0
        mode = self.mode
        if mode == "both":
            mode = "mixup" if self.rng.random() < 0.5 else "cutmix"
        if mode == "mixup":
            return mixup(x, y, self.mixup_alpha, self.rng)
        return cutmix(x, y, self.cutmix_alpha, self.rng)
