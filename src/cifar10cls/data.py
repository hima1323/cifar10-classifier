"""Data loading and augmentation for CIFAR-10."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .constants import CIFAR10_MEAN, CIFAR10_STD, IMAGE_SIZE, NUM_CLASSES


class Cutout:
    """Cutout (DeVries and Taylor, 2017): zero a random square patch of a tensor image.

    The patch centre is sampled uniformly over the image, so the patch may be clipped at
    the border, as in the original paper.
    """

    def __init__(self, size: int = 16, p: float = 1.0):
        if size <= 0:
            raise ValueError("Cutout size must be positive")
        self.size = size
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return img
        _, h, w = img.shape
        cy = int(torch.randint(h, (1,)).item())
        cx = int(torch.randint(w, (1,)).item())
        half = self.size // 2
        y0, y1 = max(cy - half, 0), min(cy + half, h)
        x0, x1 = max(cx - half, 0), min(cx + half, w)
        img = img.clone()
        img[:, y0:y1, x0:x1] = 0.0
        return img

    def __repr__(self) -> str:
        return f"{type(self).__name__}(size={self.size}, p={self.p})"


@dataclass
class AugmentConfig:
    random_crop: bool = True
    crop_padding: int = 4
    horizontal_flip: bool = True
    autoaugment: str = "none"  # "none", "autoaugment" (CIFAR-10 policy) or "trivial"
    cutout: int = 16  # patch size in pixels, 0 disables Cutout


def normalise() -> transforms.Normalize:
    return transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)


def train_transform(cfg: AugmentConfig | None = None) -> transforms.Compose:
    cfg = cfg or AugmentConfig()
    ops: list = []
    if cfg.random_crop:
        ops.append(transforms.RandomCrop(IMAGE_SIZE, padding=cfg.crop_padding, padding_mode="reflect"))
    if cfg.horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip())
    if cfg.autoaugment == "autoaugment":
        ops.append(transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10))
    elif cfg.autoaugment == "trivial":
        ops.append(transforms.TrivialAugmentWide())
    elif cfg.autoaugment != "none":
        raise ValueError(f"Unknown autoaugment option '{cfg.autoaugment}'")
    ops += [transforms.ToTensor(), normalise()]
    if cfg.cutout > 0:
        ops.append(Cutout(cfg.cutout))
    return transforms.Compose(ops)


def eval_transform() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor(), normalise()])


def demo_transform() -> transforms.Compose:
    """For arbitrary uploaded images: resize the short side, centre-crop to 32x32."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE, antialias=True),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            normalise(),
        ]
    )


def denormalise(x: torch.Tensor) -> torch.Tensor:
    """Undo :func:`normalise`; works on (C,H,W) or (N,C,H,W) tensors."""
    mean = torch.tensor(CIFAR10_MEAN, device=x.device).view(-1, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=x.device).view(-1, 1, 1)
    return (x * std + mean).clamp(0, 1)


def _fake_dataset(size: int, transform, seed: int) -> Dataset:
    return datasets.FakeData(
        size=size,
        image_size=(3, IMAGE_SIZE, IMAGE_SIZE),
        num_classes=NUM_CLASSES,
        transform=transform,
        random_offset=seed,
    )


def get_datasets(
    root: str = "data",
    augment: AugmentConfig | None = None,
    download: bool = True,
    fake: bool = False,
    subset: int | None = None,
    seed: int = 0,
) -> tuple[Dataset, Dataset]:
    """Return (train, test) datasets.

    ``fake=True`` swaps in random images of the same shape, which lets the whole pipeline
    run (tests, CI, smoke runs) without downloading CIFAR-10. ``subset`` keeps only the first
    N examples of each split, which is handy for quick experiments.
    """
    if fake:
        n_train, n_test = subset or 512, max((subset or 512) // 4, 64)
        train = _fake_dataset(n_train, train_transform(augment), seed)
        test = _fake_dataset(n_test, eval_transform(), seed + 10_000)
        return train, test

    train = datasets.CIFAR10(root, train=True, transform=train_transform(augment), download=download)
    test = datasets.CIFAR10(root, train=False, transform=eval_transform(), download=download)
    if subset:
        train = Subset(train, range(min(subset, len(train))))
        test = Subset(test, range(min(max(subset // 5, 1), len(test))))
    return train, test


def get_loaders(
    train_set: Dataset,
    test_set: Dataset,
    batch_size: int = 512,
    num_workers: int = 4,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    common = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=True, **common)
    test_loader = DataLoader(test_set, batch_size=batch_size * 2, shuffle=False, **common)
    return train_loader, test_loader
