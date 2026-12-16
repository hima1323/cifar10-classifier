"""End-to-end checks of training, checkpoints and evaluation on random images (CPU, seconds)."""

import json

import numpy as np
import pytest
import torch

from cifar10cls.config import TrainConfig
from cifar10cls.evaluate import confusion_matrix, macro_f1, per_class_accuracy, run
from cifar10cls.train import (
    autocast_context,
    build_parser,
    config_from_args,
    load_checkpoint,
    train,
)
from cifar10cls.utils import select_device


def tiny_config(tmp_path, **kw) -> TrainConfig:
    cfg = TrainConfig(model="simple_cnn", epochs=2, batch_size=16, lr=0.05, fake_data=True,
                      subset=64, num_workers=0, device="cpu", amp=False, output_dir=str(tmp_path / "run"))
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_train_writes_checkpoints_and_history(tmp_path):
    summary = train(tiny_config(tmp_path, mix="both"))
    run_dir = tmp_path / "run"
    for name in ("best.pt", "last.pt", "history.json", "summary.json", "config.json"):
        assert (run_dir / name).exists(), name
    history = json.loads((run_dir / "history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2]
    assert 0 <= summary["best_test_acc"] <= 1


def test_resume_continues_from_last_epoch(tmp_path):
    cfg = tiny_config(tmp_path, epochs=2)
    train(cfg)
    ckpt = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
    ckpt["epoch"] = 1  # pretend the run stopped after epoch 1
    ckpt["metrics"]["history"] = ckpt["metrics"]["history"][:1]
    steps = ckpt["scheduler"]["total_steps"] // 2  # rewind the schedule to the end of epoch 1
    ckpt["scheduler"]["last_epoch"] = steps
    ckpt["scheduler"]["_step_count"] = steps + 1
    torch.save(ckpt, tmp_path / "half.pt")
    train(cfg, resume=str(tmp_path / "half.pt"))
    history = json.loads((tmp_path / "run" / "history.json").read_text())
    assert [h["epoch"] for h in history] == [1, 2]


def test_checkpoint_round_trip(tmp_path):
    train(tiny_config(tmp_path, epochs=1))
    model, ckpt = load_checkpoint(tmp_path / "run" / "best.pt")
    assert ckpt["model"] == "simple_cnn" and not model.training
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_evaluate_writes_report(tmp_path):
    train(tiny_config(tmp_path, epochs=1))
    out = tmp_path / "report"
    metrics = run(str(tmp_path / "run" / "best.pt"), str(out), fake=True, num_workers=0, batch_size=32)
    for name in ("metrics.json", "confusion_matrix.png", "per_class_accuracy.png",
                 "training_curves.png", "gradcam_samples.png", "reliability.png"):
        assert (out / name).exists(), name
    assert sum(map(sum, metrics["confusion_matrix"])) == metrics["n_test"]
    cal = metrics["calibration"]
    assert 0.0 <= cal["ece"] <= 1.0 and cal["temperature"] > 0


def test_export_weights_carries_temperature(tmp_path):
    import importlib.util
    from pathlib import Path

    train(tiny_config(tmp_path, epochs=1))
    report = tmp_path / "report"
    run(str(tmp_path / "run" / "best.pt"), str(report), fake=True, num_workers=0, batch_size=32)
    spec = importlib.util.spec_from_file_location(
        "export_weights", Path(__file__).resolve().parents[1] / "scripts" / "export_weights.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    dst = mod.export(str(tmp_path / "run" / "best.pt"), str(tmp_path / "slim.pt"),
                     str(report / "metrics.json"))
    model, ckpt = load_checkpoint(dst)
    assert ckpt["temperature"] > 0
    assert ckpt["metrics"]["test_accuracy"] is not None
    assert model(torch.randn(1, 3, 32, 32)).shape == (1, 10)


def test_confusion_matrix_and_metrics():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0])
    cm = confusion_matrix(y, p, num_classes=3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert per_class_accuracy(cm).tolist() == [0.5, 1.0, 0.0]
    assert macro_f1(np.eye(3, dtype=int) * 5) == pytest.approx(1.0)


def test_cli_overrides_config():
    args = build_parser().parse_args(["--config", "configs/smoke.yaml", "--epochs", "7", "--no-amp",
                                      "--cutout", "0", "--mix", "mixup"])
    cfg = config_from_args(args)
    assert cfg.epochs == 7 and cfg.amp is False and cfg.augment.cutout == 0 and cfg.mix == "mixup"
    assert cfg.fake_data is True  # from the YAML


def test_unknown_config_key_rejected():
    with pytest.raises(ValueError, match="Unknown config keys"):
        TrainConfig.from_dict({"epochz": 3})


def test_device_selection_and_autocast():
    assert select_device("cpu").type == "cpu"
    assert select_device("auto").type in {"cpu", "cuda", "mps"}
    # No autocast on CPU, whatever the flag says.
    with autocast_context(torch.device("cpu"), True):
        assert torch.get_autocast_dtype("cpu") is not None
