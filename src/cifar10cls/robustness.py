"""A small corruption benchmark in the spirit of CIFAR-10-C (Hendrycks and Dietterich, 2019).

The real CIFAR-10-C is a 2.9 GB download. These corruptions are applied on the fly to the
normal test set instead, so the numbers are comparable between your own runs but not with
published CIFAR-10-C tables. Each corruption works on de-normalised images in ``[0, 1]`` and
has five severities.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from .constants import CIFAR10_MEAN as MEAN
from .constants import CIFAR10_STD as STD

Corruption = Callable[[torch.Tensor, int, torch.Generator], torch.Tensor]


def _gaussian_noise(x: torch.Tensor, s: int, g: torch.Generator) -> torch.Tensor:
    sigma = [0.04, 0.06, 0.08, 0.09, 0.10][s - 1]
    return x + sigma * torch.randn(x.shape, generator=g, device="cpu").to(x.device)


def _gaussian_blur(x: torch.Tensor, s: int, g: torch.Generator) -> torch.Tensor:
    sigma = [0.4, 0.6, 0.7, 0.8, 1.0][s - 1]
    k = 5
    ax = torch.arange(k, dtype=x.dtype, device=x.device) - k // 2
    kern1 = torch.exp(-(ax**2) / (2 * sigma**2))
    kern1 = kern1 / kern1.sum()
    kern = (kern1[:, None] * kern1[None, :]).expand(x.shape[1], 1, k, k)
    return F.conv2d(F.pad(x, (k // 2,) * 4, mode="reflect"), kern, groups=x.shape[1])


def _brightness(x: torch.Tensor, s: int, g: torch.Generator) -> torch.Tensor:
    return x + [0.05, 0.1, 0.15, 0.2, 0.3][s - 1]


def _contrast(x: torch.Tensor, s: int, g: torch.Generator) -> torch.Tensor:
    c = [0.75, 0.5, 0.4, 0.3, 0.15][s - 1]
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return (x - mean) * c + mean


def _pixelate(x: torch.Tensor, s: int, g: torch.Generator) -> torch.Tensor:
    size = [28, 24, 20, 16, 12][s - 1]
    small = F.interpolate(x, size=(size, size), mode="area")
    return F.interpolate(small, size=x.shape[-2:], mode="nearest")


CORRUPTIONS: dict[str, Corruption] = {
    "gaussian_noise": _gaussian_noise,
    "gaussian_blur": _gaussian_blur,
    "brightness": _brightness,
    "contrast": _contrast,
    "pixelate": _pixelate,
}


def corrupt(x_norm: torch.Tensor, name: str, severity: int, g: torch.Generator) -> torch.Tensor:
    """Corrupt a normalised batch and return it normalised again."""
    if not 1 <= severity <= 5:
        raise ValueError("severity must be between 1 and 5")
    mean = torch.tensor(MEAN, device=x_norm.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x_norm.device).view(1, 3, 1, 1)
    x = (x_norm * std + mean).clamp(0, 1)
    x = CORRUPTIONS[name](x, severity, g).clamp(0, 1)
    return (x - mean) / std


@torch.no_grad()
def robustness_report(model, loader, device, severities=(1, 2, 3, 4, 5), seed: int = 0,
                      max_batches: int | None = None) -> dict:
    """Accuracy for every corruption and severity, plus the clean accuracy and the mean."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    correct: dict[str, list[int]] = {n: [0] * len(severities) for n in CORRUPTIONS}
    clean, total = 0, 0
    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        clean += int((model(x).argmax(1) == y).sum())
        total += len(y)
        for name in CORRUPTIONS:
            for i, s in enumerate(severities):
                xc = corrupt(x, name, s, g)
                correct[name][i] += int((model(xc).argmax(1) == y).sum())
    acc = {n: [c / max(1, total) for c in v] for n, v in correct.items()}
    mean = sum(sum(v) for v in acc.values()) / (len(acc) * len(severities))
    return {"clean": clean / max(1, total), "severities": list(severities),
            "accuracy": acc, "mean_corrupted": mean, "n": total}
