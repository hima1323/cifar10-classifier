"""Export a checkpoint to ONNX, check it against PyTorch, and time both on the CPU.

    pip install onnx onnxruntime
    python scripts/export_onnx.py weights/resnet18_cifar10.pt weights/resnet18_cifar10.onnx

The ONNX graph takes a normalised float32 batch of shape (N, 3, 32, 32), with a dynamic batch
size, and returns logits. Normalise with the CIFAR-10 mean and standard deviation in
``cifar10cls.constants`` first. The file runs in ONNX Runtime, OpenCV's DNN module, TensorRT and
in the browser through onnxruntime-web.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cifar10cls.train import load_checkpoint  # noqa: E402


def export(src: str, dst: str, opset: int = 17) -> Path:
    model, _ = load_checkpoint(src, "cpu")
    model = model.float().eval()
    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 32, 32)
    torch.onnx.export(
        model, (dummy,), str(out), input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset,
        dynamo=False,
    )
    return out


def verify(src: str, onnx_path: str, batch: int = 8, atol: float = 1e-3) -> dict:
    """Compare ONNX Runtime with PyTorch on random inputs and time a forward pass of each."""
    import onnxruntime as ort

    model, _ = load_checkpoint(src, "cpu")
    model = model.float().eval()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    x = torch.randn(batch, 3, 32, 32)
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"image": x.numpy()})[0]
    err = float(np.abs(ref - got).max())
    if err > atol or not (ref.argmax(1) == got.argmax(1)).all():
        raise AssertionError(f"ONNX output differs from PyTorch (max abs error {err:.2e})")

    def timed(fn, reps=20):
        fn()
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        return (time.perf_counter() - t) / reps * 1000

    with torch.no_grad():
        torch_ms = timed(lambda: model(x))
    onnx_ms = timed(lambda: sess.run(None, {"image": x.numpy()}))
    return {"max_abs_error": err, "torch_ms": torch_ms, "onnx_ms": onnx_ms, "batch": batch}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-verify", action="store_true")
    a = p.parse_args()
    out = export(a.src, a.dst, a.opset)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if not a.no_verify:
        r = verify(a.src, str(out))
        print(f"Matches PyTorch (max abs error {r['max_abs_error']:.1e}). CPU, batch {r['batch']}: "
              f"PyTorch {r['torch_ms']:.1f} ms, ONNX Runtime {r['onnx_ms']:.1f} ms")


if __name__ == "__main__":
    main()
