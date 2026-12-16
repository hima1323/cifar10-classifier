"""Draw docs/figures/architecture.png: the training pipeline and where Grad-CAM taps the network."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, LINE, SOFT, ACCENT, WARM = "#1f2933", "#616e7c", "#cbd2d9", "#f5f7fa", "#2f6fde", "#e4572e"


def box(ax, x, y, w, h, title, sub="", fill=SOFT, edge=LINE, colour=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2 + (0.13 if sub else 0), title, ha="center", va="center",
            fontsize=9.5, color=colour, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.17, sub, ha="center", va="center", fontsize=7.8, color=MUTED)


def arrow(ax, x0, y0, x1, y1, colour=MUTED, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10,
                                 color=colour, lw=1.2, linestyle=ls))


def main(out="docs/figures/architecture.png"):
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.set_xlim(0, 13.1)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    y, h = 1.55, 0.9
    box(ax, 0.1, y, 1.25, h, "Image", "3 × 32 × 32")
    box(ax, 1.65, y, 1.6, h, "Augment", "crop · flip · Cutout\nMixUp / CutMix")
    stages = [("Stem", "64 @ 32²"), ("Stage 1", "64 @ 32²"), ("Stage 2", "128 @ 16²"),
              ("Stage 3", "256 @ 8²"), ("Stage 4", "512 @ 4²")]
    x = 3.6
    xs = []
    for i, (t, s) in enumerate(stages):
        last = i == len(stages) - 1
        box(ax, x, y, 1.15, h, t, s, fill="#eaf1fd" if last else SOFT, edge=ACCENT if last else LINE)
        xs.append(x)
        x += 1.38
    box(ax, x, y, 1.1, h, "Pool + FC", "512 → 10")
    box(ax, x + 1.35, y, 1.1, h, "Softmax", "10 classes")

    arrow(ax, 1.35, y + h / 2, 1.65, y + h / 2)
    arrow(ax, 3.25, y + h / 2, 3.6, y + h / 2)
    for a, b in zip(xs[:-1], xs[1:], strict=True):
        arrow(ax, a + 1.15, y + h / 2, b, y + h / 2)
    arrow(ax, xs[-1] + 1.15, y + h / 2, x, y + h / 2)
    arrow(ax, x + 1.1, y + h / 2, x + 1.35, y + h / 2)

    # Grad-CAM path
    gx = xs[-1]
    box(ax, gx - 0.48, 0.12, 2.1, 0.8, "Grad-CAM", "ReLU(Σₖ αₖ Aₖ), upsampled", fill="#fdeee9",
        edge=WARM, colour=WARM)
    arrow(ax, gx + 0.57, y, gx + 0.57, 0.92, colour=WARM)
    arrow(ax, x + 1.9, y, gx + 1.62, 0.52, colour=WARM, ls="--")
    ax.text(x + 1.0, 0.3, "gradients ∂yᶜ / ∂A", fontsize=8, color=WARM)

    ax.text(0.1, 3.05, "Training: one-cycle SGD (Nesterov), label smoothing, mixed precision, "
            "no weight decay on BN / bias", fontsize=9, color=MUTED)
    ax.text(3.6, 2.6, "ResNet-18 (CIFAR variant: 3 × 3 stem, no max-pool) · 11.2M parameters",
            fontsize=9, color=INK)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
