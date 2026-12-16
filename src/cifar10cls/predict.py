"""Classify a folder of images (or single files) and write the results to a CSV.

    python -m cifar10cls.predict --checkpoint weights/resnet18_cifar10.pt photos/ --out preds.csv

Each row holds the file name, the top three classes with their probabilities, and the
normalised entropy (0 = all probability on one class, 1 = spread evenly over all ten), which is a
quick way to spot images that are probably not one of the ten classes.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .constants import CIFAR10_CLASSES
from .data import demo_transform
from .train import load_checkpoint
from .utils import select_device

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
        elif p.suffix.lower() in IMAGE_SUFFIXES:
            files.append(p)
    return files


def normalised_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(-1) / np.log(p.shape[-1])


@torch.no_grad()
def predict_files(model, files: list[Path], device, batch_size: int = 64,
                  temperature: float = 1.0) -> np.ndarray:
    tf = demo_transform()
    out = []
    for i in range(0, len(files), batch_size):
        x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i:i + batch_size]])
        logits = model(x.to(device)).float() / temperature
        out.append(torch.softmax(logits, 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CIFAR10_CLASSES)))


def write_csv(files: list[Path], probs: np.ndarray, path: str | Path, k: int = 3) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ent = normalised_entropy(probs) if len(probs) else []
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        header = ["file"]
        for r in range(1, k + 1):
            header += [f"top{r}", f"p{r}"]
        w.writerow(header + ["entropy"])
        for f, p, e in zip(files, probs, ent, strict=True):
            row: list = [str(f)]
            for c in np.argsort(-p)[:k]:
                row += [CIFAR10_CLASSES[c], f"{p[c]:.4f}"]
            w.writerow(row + [f"{e:.3f}"])
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Classify images with a trained checkpoint")
    ap.add_argument("inputs", nargs="+", help="image files or folders")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args(argv)
    files = collect(a.inputs)
    if not files:
        sys.exit("No images found")
    dev = select_device(a.device)
    model, ckpt = load_checkpoint(a.checkpoint, dev)
    probs = predict_files(model.float(), files, dev, a.batch_size,
                          float(ckpt.get("temperature") or 1.0))
    write_csv(files, probs, a.out)
    counts = np.bincount(probs.argmax(1), minlength=len(CIFAR10_CLASSES))
    summary = ", ".join(f"{CIFAR10_CLASSES[i]} {n}" for i, n in enumerate(counts) if n)
    print(f"Classified {len(files)} images → {a.out} ({summary})")


if __name__ == "__main__":
    main()
