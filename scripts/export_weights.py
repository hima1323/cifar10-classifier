"""Slim a training checkpoint for the demo: weights only, stored in float16 (about 22 MB).

    python scripts/export_weights.py runs/resnet18/best.pt weights/resnet18_cifar10.pt \
        --metrics docs/figures/metrics.json

With ``--metrics`` (written by ``cifar10cls.evaluate``), the measured test accuracy and the
calibration temperature are stored too, so the demo shows calibrated probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def export(src: str, dst: str, metrics: str | None = None) -> Path:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in ckpt["state_dict"].items()}
    history = ckpt.get("metrics", {}).get("history", [])
    slim = {
        "model": ckpt["model"],
        "state_dict": state,
        "epoch": ckpt.get("epoch"),
        "config": ckpt.get("config", {}),
        "metrics": {
            "best_acc": ckpt.get("metrics", {}).get("best_acc"),
            "params": ckpt.get("metrics", {}).get("params"),
            "history": history,
        },
    }
    if metrics:
        m = json.loads(Path(metrics).read_text())
        slim["metrics"]["test_accuracy"] = m.get("test_accuracy")
        cal = m.get("calibration") or {}
        if cal.get("temperature"):
            slim["temperature"] = float(cal["temperature"])
            slim["metrics"]["ece"] = cal.get("ece")
            slim["metrics"]["ece_after_temperature"] = cal.get("ece_after_temperature")
    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, out)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--metrics", help="metrics.json from cifar10cls.evaluate")
    a = p.parse_args()
    export(a.src, a.dst, a.metrics)
