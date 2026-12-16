"""Write measured results from metrics.json into the README's results block.

    python scripts/update_readme.py docs/figures/metrics.json

Replaces everything between the RESULTS:START and RESULTS:END markers.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


FIGURES = [
    ("Training curves", "training_curves.png"),
    ("Confusion matrix", "confusion_matrix.png"),
    ("Per-class accuracy", "per_class_accuracy.png"),
    ("Grad-CAM on test images", "gradcam_samples.png"),
    ("Most confident mistakes", "confident_mistakes.png"),
    ("Reliability diagram", "reliability.png"),
    ("Accuracy under corruption", "robustness.png"),
]


def figure_lines(fig_dir: Path, readme_dir: Path) -> list[str]:
    lines = []
    for title, name in FIGURES:
        path = fig_dir / name
        if path.exists():
            rel = path.resolve().relative_to(readme_dir.resolve()).as_posix()
            lines += [f"**{title}**", "", f"![{title}]({rel})", ""]
    return lines


def calibration_lines(metrics: dict) -> list[str]:
    lines = []
    cal = metrics.get("calibration")
    if cal:
        lines += [
            f"Calibration: ECE **{100 * cal['ece']:.2f}%**, mean confidence "
            f"{100 * cal['mean_confidence']:.1f}%. Temperature scaling (T = {cal['temperature']:.2f}, "
            f"fitted on half the test set) brings held-out ECE from {100 * cal['ece_held_out_before']:.2f}% "
            f"to {100 * cal['ece_after_temperature']:.2f}%.",
            "",
        ]
    rob = metrics.get("robustness")
    if rob:
        lines += [
            f"Under corruption (5 types × 5 severities, made on the fly): mean accuracy "
            f"**{100 * rob['mean_corrupted']:.1f}%** against {100 * rob['clean']:.1f}% clean.",
            "",
        ]
    return lines


def figures_or_empty(figures: list[str] | None) -> list[str]:
    return list(figures or [])


def render(metrics: dict, figures: list[str] | None = None) -> str:
    pca = metrics["per_class_accuracy"]
    best = max(pca, key=pca.get)
    worst = min(pca, key=pca.get)
    lines = [
        START,
        "",
        "| Model | Test accuracy | Macro F1 | Epochs | Parameters |",
        "|---|---|---|---|---|",
        f"| {metrics['model']} | **{100 * metrics['test_accuracy']:.2f}%**"
        f"{' (flip TTA)' if metrics.get('tta') else ''} | {metrics['macro_f1']:.4f} | {metrics['epoch']} | "
        f"{(metrics.get('params') or 0) / 1e6:.1f}M |",
        "",
        f"Easiest class: **{best}** ({100 * pca[best]:.1f}%). Hardest: **{worst}** ({100 * pca[worst]:.1f}%).",
        "",
        *calibration_lines(metrics),
        *figures_or_empty(figures),
        END,
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics", type=Path)
    p.add_argument("--readme", type=Path, default=ROOT / "README.md")
    a = p.parse_args()
    metrics = json.loads(a.metrics.read_text())
    text = a.readme.read_text()
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    if not pattern.search(text):
        raise SystemExit("README has no results markers")
    try:
        figures = figure_lines(a.metrics.parent, a.readme.parent)
    except ValueError:  # figures outside the README's folder
        figures = []
    block = render(metrics, figures)
    a.readme.write_text(pattern.sub(lambda _m: block, text))
    print(f"Updated {a.readme}")


if __name__ == "__main__":
    main()
