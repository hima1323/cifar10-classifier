import numpy as np
import pytest
import torch

from cifar10cls.calibration import (
    brier,
    calibration_report,
    expected_calibration_error,
    fit_temperature,
    nll,
    reliability_bins,
    softmax_np,
)
from cifar10cls.robustness import CORRUPTIONS, corrupt, robustness_report


def test_perfectly_calibrated_has_zero_ece():
    # Every prediction says 100% and every one is right.
    probs = np.eye(10)[np.arange(100) % 10]
    labels = np.arange(100) % 10
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)
    assert brier(probs, labels) == pytest.approx(0.0)
    assert nll(probs, labels) == pytest.approx(0.0, abs=1e-9)


def test_overconfident_model_has_large_ece():
    # 100% confident and right only half of the time: ECE is 0.5.
    probs = np.eye(10)[np.zeros(100, dtype=int)]
    labels = np.array([0] * 50 + [1] * 50)
    assert expected_calibration_error(probs, labels) == pytest.approx(0.5)


def test_reliability_bins_count_everything():
    rng = np.random.default_rng(0)
    probs = softmax_np(rng.normal(size=(500, 10)) * 3)
    labels = rng.integers(0, 10, 500)
    b = reliability_bins(probs, labels, n_bins=10)
    assert b["count"].sum() == 500
    assert len(b["edges"]) == 11


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(1)
    n = 4000
    labels = rng.integers(0, 10, n)
    clean = rng.normal(size=(n, 10))
    clean[np.arange(n), labels] += 1.5  # a decent but imperfect classifier
    logits = clean * 4.0  # then make it badly over-confident
    t = fit_temperature(logits, labels)
    assert t > 2.0
    before = calibration_report(softmax_np(logits), labels)["ece"]
    after = calibration_report(softmax_np(logits, t), labels)["ece"]
    assert after < before / 2
    # The temperature never changes the predicted class.
    assert (softmax_np(logits, t).argmax(1) == logits.argmax(1)).all()


@pytest.mark.parametrize("name", list(CORRUPTIONS))
@pytest.mark.parametrize("severity", [1, 5])
def test_corruptions_keep_shape_and_change_image(name, severity):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 3, 32, 32) * 0.5
    y = corrupt(x, name, severity, g)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert not torch.allclose(x, y)


def test_corrupt_rejects_bad_severity():
    with pytest.raises(ValueError):
        corrupt(torch.zeros(1, 3, 32, 32), "contrast", 0, torch.Generator())


def test_robustness_report_shape():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10))
    data = [(torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))) for _ in range(2)]
    rep = robustness_report(model, data, torch.device("cpu"), severities=(1, 3))
    assert rep["n"] == 16
    assert set(rep["accuracy"]) == set(CORRUPTIONS)
    assert all(len(v) == 2 for v in rep["accuracy"].values())
    assert 0.0 <= rep["mean_corrupted"] <= 1.0
