"""Slim a training checkpoint for the demo: weights only, stored in float16 (about 22 MB).

    python scripts/export_weights.py runs/resnet18/best.pt weights/resnet18_cifar10.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def export(src: str, dst: str) -> Path:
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
    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, out)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    a = p.parse_args()
    export(a.src, a.dst)
