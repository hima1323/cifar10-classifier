import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from cifar10cls.config import TrainConfig  # noqa: E402
from cifar10cls.train import train  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_onnx.py"


def test_onnx_export_matches_pytorch(tmp_path):
    cfg = TrainConfig(model="simple_cnn", epochs=1, batch_size=16, fake_data=True, subset=32,
                      device="cpu", amp=False, num_workers=0, output_dir=str(tmp_path / "run"))
    train(cfg)
    spec = importlib.util.spec_from_file_location("export_onnx", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.export(str(tmp_path / "run" / "best.pt"), str(tmp_path / "m.onnx"))
    report = mod.verify(str(tmp_path / "run" / "best.pt"), str(out), batch=3)
    assert report["max_abs_error"] < 1e-3
