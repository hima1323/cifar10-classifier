"""Grad-CAM (Selvaraju et al., 2017): class-discriminative heatmaps.

For a target class c, Grad-CAM weights each channel k of a convolutional feature map A
by the spatial mean of dy_c/dA_k, sums the weighted channels and keeps the positive part:

    L_c = ReLU( sum_k  a_k * A_k ),   a_k = mean_ij( dy_c / dA_k[i, j] )

The map is then upsampled to the input size and scaled to [0, 1].

Command line::

    python -m cifar10cls.gradcam --checkpoint runs/resnet18/best.pt --image cat.jpg --out cam.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .constants import CIFAR10_CLASSES
from .models import gradcam_target_layer


class GradCAM:
    """Computes Grad-CAM maps using hooks on ``target_layer``.

    Use as a context manager (or call :meth:`remove`) so the hooks are cleaned up.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        self.target_layer = target_layer or gradcam_target_layer(model)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handle = self.target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, _module, _inputs, output: torch.Tensor) -> None:
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def remove(self) -> None:
        self._handle.remove()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    def __call__(self, x: torch.Tensor, target: int | torch.Tensor | None = None):
        """Return (heatmaps, logits) for a batch ``x`` of shape (N, 3, H, W).

        ``target`` is a class index, a tensor of indices, or ``None`` for the predicted class.
        Heatmaps have shape (N, H, W) with values in [0, 1].
        """
        was_training = self.model.training
        self.model.eval()
        x = x.detach().requires_grad_(True)  # ensures a graph even if the model is frozen
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                idx = logits.argmax(1)
            elif isinstance(target, int):
                idx = torch.full((x.size(0),), target, dtype=torch.long, device=x.device)
            else:
                idx = target.to(x.device).long()
            score = logits.gather(1, idx.view(-1, 1)).sum()
            self.model.zero_grad(set_to_none=True)
            score.backward()
        if was_training:
            self.model.train()

        acts, grads = self._activations, self._gradients
        if acts is None or grads is None:
            raise RuntimeError("Grad-CAM hooks did not fire; check the target layer")
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        flat = cam.flatten(1)
        lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
        cam = ((flat - lo) / (hi - lo).clamp_min(1e-8)).view_as(cam)
        return cam.detach(), logits.detach()


def overlay(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45, cmap: str = "jet") -> np.ndarray:
    """Blend a heatmap onto an RGB image. ``image`` is HxWx3 in [0, 1]; returns HxWx3 in [0, 1]."""
    import matplotlib

    colours = matplotlib.colormaps[cmap](cam)[..., :3]
    return np.clip((1 - alpha) * image + alpha * colours, 0, 1)


def explain_image(model: nn.Module, pil_image, device: torch.device | str = "cpu",
                  target: int | None = None, display_size: int = 224, temperature: float = 1.0):
    """Predict and explain one PIL image.

    Returns a dict with class probabilities, the 32x32 heatmap, and display-size versions of
    the input and overlay (the heatmap is upsampled smoothly for display). ``temperature``
    rescales the logits before the softmax (see :mod:`cifar10cls.calibration`); it changes the
    probabilities but never the predicted class or the heatmap.
    """
    from PIL import Image

    from .data import demo_transform

    img = pil_image.convert("RGB")
    x = demo_transform()(img).unsqueeze(0).to(device)
    with GradCAM(model) as cam_fn:
        cam, logits = cam_fn(x, target)
    probs = torch.softmax(logits.float() / temperature, 1)[0].cpu().numpy()

    # Display: centre-crop the original to a square at display_size, upsample the CAM to match.
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    disp = img.crop((left, top, left + side, top + side)).resize((display_size, display_size), Image.BICUBIC)
    disp_np = np.asarray(disp, dtype=np.float32) / 255.0
    cam_t = cam.unsqueeze(1)
    cam_big = F.interpolate(cam_t, size=(display_size, display_size), mode="bicubic", align_corners=False)
    cam_big = cam_big.clamp(0, 1)[0, 0].cpu().numpy()
    return {
        "probs": probs,
        "pred": int(probs.argmax()),
        "label": CIFAR10_CLASSES[int(probs.argmax())],
        "cam": cam[0].cpu().numpy(),
        "image": disp_np,
        "heatmap": cam_big,
        "overlay": overlay(disp_np, cam_big),
    }


def main(argv: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    from .train import load_checkpoint
    from .utils import select_device

    p = argparse.ArgumentParser(description="Grad-CAM heatmap for one image")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="gradcam.png")
    p.add_argument("--target", type=str, default=None, help="Class name to explain (default: prediction)")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    device = select_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device)
    target = CIFAR10_CLASSES.index(args.target) if args.target else None
    res = explain_image(model, Image.open(args.image), device, target)

    fig, axes = plt.subplots(1, 2, figsize=(6, 3.2))
    axes[0].imshow(res["image"])
    axes[0].set_title("Input")
    axes[1].imshow(res["overlay"])
    axes[1].set_title(f"{res['label']} ({res['probs'][res['pred']]:.0%})")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Prediction: {res['label']} ({res['probs'][res['pred']]:.1%}). Saved {args.out}")


if __name__ == "__main__":
    main()
