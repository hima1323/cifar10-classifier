"""Report figures: training curves, confusion matrix, per-class accuracy and Grad-CAM grids."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .constants import CIFAR10_CLASSES  # noqa: E402

INK = "#1f2933"
MUTED = "#7b8794"
ACCENT = "#2f6fde"
ACCENT_2 = "#e4572e"
GRID = "#e4e7eb"


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_history(history: Sequence[dict], path: str | Path) -> Path:
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.plot(epochs, [h["train_loss"] for h in history], color=ACCENT, label="train", lw=2)
    ax1.plot(epochs, [h["test_loss"] for h in history], color=ACCENT_2, label="test", lw=2)
    ax1.set_title("Loss", loc="left", color=INK, fontsize=11, fontweight="bold")
    ax1.set_xlabel("epoch", color=MUTED)
    ax2.plot(epochs, [100 * h["train_acc"] for h in history], color=ACCENT, label="train", lw=2)
    ax2.plot(epochs, [100 * h["test_acc"] for h in history], color=ACCENT_2, label="test", lw=2)
    best = max(history, key=lambda h: h["test_acc"])
    ax2.scatter([best["epoch"]], [100 * best["test_acc"]], color=ACCENT_2, zorder=3, s=30)
    ax2.annotate(f"best {100 * best['test_acc']:.2f}%", (best["epoch"], 100 * best["test_acc"]),
                 textcoords="offset points", xytext=(-10, -16), ha="right", fontsize=9, color=INK)
    ax2.set_title("Accuracy (%)", loc="left", color=INK, fontsize=11, fontweight="bold")
    ax2.set_xlabel("epoch", color=MUTED)
    for ax in (ax1, ax2):
        _style(ax)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, path: str | Path, classes: Sequence[str] = CIFAR10_CLASSES) -> Path:
    """Row-normalised confusion matrix (each row sums to 100%)."""
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(norm * 100, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(classes)), classes, fontsize=9)
    ax.set_xlabel("Predicted", color=MUTED)
    ax.set_ylabel("True", color=MUTED)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = norm[i, j] * 100
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}" if v >= 10 or i == j else f"{v:.1f}", ha="center",
                        va="center", fontsize=8, color="white" if v > 55 else INK)
    ax.set_title("Confusion matrix (% of true class)", loc="left", color=INK, fontsize=11, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.outline.set_visible(False)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_per_class_accuracy(acc: Sequence[float], path: str | Path,
                            classes: Sequence[str] = CIFAR10_CLASSES) -> Path:
    order = np.argsort(acc)
    vals = np.asarray(acc)[order] * 100
    names = [classes[i] for i in order]
    mean = float(np.mean(acc) * 100)
    fig, ax = plt.subplots(figsize=(7, 4))
    colours = [ACCENT_2 if v < mean else ACCENT for v in vals]
    ax.barh(names, vals, color=colours, height=0.62)
    ax.axvline(mean, color=MUTED, ls="--", lw=1)
    ax.text(mean, len(names) - 0.4, f" mean {mean:.1f}%", color=MUTED, fontsize=8, va="bottom")
    for y, v in enumerate(vals):
        ax.text(v + 0.3, y, f"{v:.1f}", va="center", fontsize=8, color=INK)
    lo = max(0.0, float(vals.min()) - 10)
    ax.set_xlim(lo, 100.5)
    ax.set_title("Per-class test accuracy (%)", loc="left", color=INK, fontsize=11, fontweight="bold")
    _style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, path)


def plot_gradcam_grid(images: np.ndarray, overlays: np.ndarray, titles: Sequence[str],
                      path: str | Path, ok: Sequence[bool] | None = None) -> Path:
    """Two rows per sample column: the input and its Grad-CAM overlay."""
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.6))
    axes = np.asarray(axes).reshape(2, n)
    for i in range(n):
        axes[0, i].imshow(images[i], interpolation="nearest")
        axes[1, i].imshow(overlays[i], interpolation="bilinear")
        colour = INK if ok is None or ok[i] else ACCENT_2
        axes[0, i].set_title(titles[i], fontsize=8, color=colour)
        for r in range(2):
            axes[r, i].axis("off")
    fig.tight_layout()
    return _save(fig, path)


def plot_reliability(bins: dict, path: str | Path, ece: float, ece_after: float | None = None) -> Path:
    """Reliability diagram: bar height is accuracy, the diagonal is perfect calibration."""
    edges = bins["edges"]
    centres = (edges[:-1] + edges[1:]) / 2
    width = edges[1] - edges[0]
    has = bins["count"] > 0
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="perfect calibration")
    ax.bar(centres[has], bins["accuracy"][has], width=width * 0.92, color=ACCENT, alpha=0.9,
           label="accuracy")
    gap = bins["confidence"][has] - bins["accuracy"][has]
    ax.bar(centres[has], gap, bottom=bins["accuracy"][has], width=width * 0.92, color=ACCENT_2,
           alpha=0.35, label="over-confidence")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("confidence", color=MUTED)
    ax.set_ylabel("accuracy", color=MUTED)
    note = f"ECE {100 * ece:.2f}%"
    if ece_after is not None:
        note += f"  →  {100 * ece_after:.2f}% after temperature scaling"
    ax.set_title("Reliability diagram", loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.text(0.02, 0.96, note, transform=ax.transAxes, fontsize=9, color=INK, va="top")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def plot_robustness(report: dict, path: str | Path) -> Path:
    """Accuracy against corruption severity, one line per corruption."""
    sev = report["severities"]
    palette = [ACCENT, ACCENT_2, "#3e9c6b", "#8e6cc9", "#d59a1c"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for (name, acc), colour in zip(report["accuracy"].items(), palette, strict=False):
        ax.plot(sev, [100 * a for a in acc], marker="o", ms=4, lw=2, color=colour,
                label=name.replace("_", " "))
    ax.axhline(100 * report["clean"], color=MUTED, ls="--", lw=1)
    ax.text(sev[0], 100 * report["clean"] + 1, f"clean {100 * report['clean']:.1f}%", fontsize=8,
            color=MUTED, ha="left", va="bottom")
    ax.set_ylim(0, 100)
    ax.set_xticks(sev)
    ax.set_xlabel("severity", color=MUTED)
    ax.set_title("Accuracy under corruption (%)", loc="left", color=INK, fontsize=11,
                 fontweight="bold")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    return _save(fig, path)
