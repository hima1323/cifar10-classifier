"""Evaluate a checkpoint on the CIFAR-10 test set and write a report.

Writes ``metrics.json`` and figures (confusion matrix, per-class accuracy, training curves,
Grad-CAM samples and the most confident mistakes) into ``--out``::

    python -m cifar10cls.evaluate --checkpoint runs/resnet18/best.pt --out docs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .constants import CIFAR10_CLASSES, NUM_CLASSES
from .data import denormalise, get_datasets, get_loaders
from .gradcam import GradCAM, overlay
from .plots import plot_confusion_matrix, plot_gradcam_grid, plot_history, plot_per_class_accuracy
from .train import autocast_context, load_checkpoint
from .utils import save_json, select_device


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = NUM_CLASSES) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    return np.diag(cm) / cm.sum(axis=1).clip(min=1)


def macro_f1(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    precision = tp / cm.sum(axis=0).clip(min=1)
    recall = tp / cm.sum(axis=1).clip(min=1)
    f1 = 2 * precision * recall / (precision + recall).clip(min=1e-12)
    return float(f1.mean())


@torch.no_grad()
def predict(model, loader, device, amp: bool = True, tta: bool = False):
    """Return (labels, predictions, probabilities) over a loader. ``tta`` averages with a flip."""
    model.eval()
    ys, probs = [], []
    for x, y in loader:
        x = x.to(device)
        with autocast_context(device, amp):
            logits = model(x).float()
            if tta:
                logits = (logits + model(torch.flip(x, dims=[3])).float()) / 2
        probs.append(F.softmax(logits, 1).cpu())
        ys.append(y)
    p = torch.cat(probs).numpy()
    y = torch.cat(ys).numpy()
    return y, p.argmax(1), p


def gradcam_samples(model, dataset, device, indices, preds=None):
    images, overlays, titles, ok = [], [], [], []
    with GradCAM(model) as cam_fn:
        for idx in indices:
            x, y = dataset[idx]
            cam, logits = cam_fn(x.unsqueeze(0).to(device))
            pred = int(logits.argmax(1)) if preds is None else int(preds[idx])
            img = denormalise(x).permute(1, 2, 0).numpy()
            images.append(img)
            overlays.append(overlay(img, cam[0].cpu().numpy()))
            titles.append(f"{CIFAR10_CLASSES[pred]}\n(true {CIFAR10_CLASSES[y]})" if pred != y
                          else CIFAR10_CLASSES[pred])
            ok.append(pred == y)
    return np.stack(images), np.stack(overlays), titles, ok


def run(checkpoint: str, out: str, data_dir: str = "data", device: str = "auto", fake: bool = False,
        batch_size: int = 512, num_workers: int = 4, tta: bool = False, n_samples: int = 8) -> dict:
    dev = select_device(device)
    model, ckpt = load_checkpoint(checkpoint, dev)
    _, test_set = get_datasets(data_dir, fake=fake, seed=ckpt["config"].get("seed", 0))
    _, test_loader = get_loaders(test_set, test_set, batch_size, num_workers)
    y, pred, prob = predict(model, test_loader, dev, tta=tta)

    cm = confusion_matrix(y, pred)
    pca = per_class_accuracy(cm)
    metrics = {
        "checkpoint": str(checkpoint),
        "model": ckpt["model"],
        "epoch": ckpt["epoch"],
        "test_accuracy": float((y == pred).mean()),
        "macro_f1": macro_f1(cm),
        "tta": tta,
        "per_class_accuracy": {c: float(a) for c, a in zip(CIFAR10_CLASSES, pca)},
        "confusion_matrix": cm.tolist(),
        "params": ckpt["metrics"].get("params"),
        "n_test": int(len(y)),
    }
    outp = Path(out)
    save_json(metrics, outp / "metrics.json")

    plot_confusion_matrix(cm, outp / "confusion_matrix.png")
    plot_per_class_accuracy(pca, outp / "per_class_accuracy.png")
    history = ckpt["metrics"].get("history")
    if history:
        plot_history(history, outp / "training_curves.png")

    # Grad-CAM on the first correctly classified image of each class (up to n_samples).
    picks = []
    for c in range(NUM_CLASSES):
        hits = np.where((y == c) & (pred == c))[0]
        if len(hits):
            picks.append(int(hits[0]))
    picks = picks[:n_samples] or list(range(min(n_samples, len(y))))
    imgs, ovs, titles, ok = gradcam_samples(model, test_set, dev, picks, pred)
    plot_gradcam_grid(imgs, ovs, titles, outp / "gradcam_samples.png", ok)

    # The most confident mistakes.
    wrong = np.where(y != pred)[0]
    if len(wrong):
        worst = wrong[np.argsort(-prob[wrong, pred[wrong]])][:n_samples]
        imgs, ovs, titles, ok = gradcam_samples(model, test_set, dev, worst.tolist(), pred)
        plot_gradcam_grid(imgs, ovs, titles, outp / "confident_mistakes.png", ok)

    print(f"Test accuracy {metrics['test_accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}")
    print(json.dumps(metrics["per_class_accuracy"], indent=2))
    print(f"Report written to {outp}/")
    return metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint and write report figures")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="docs/figures")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--device", default="auto")
    p.add_argument("--fake-data", action="store_true", help="Use random images (for testing only)")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--tta", action="store_true", help="Average predictions with a horizontal flip")
    args = p.parse_args(argv)
    run(args.checkpoint, args.out, args.data_dir, args.device, args.fake_data, args.batch_size,
        args.num_workers, args.tta)


if __name__ == "__main__":
    main()
