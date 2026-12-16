"""Calibration metrics: is the model's confidence honest?

A well-calibrated classifier that says "90% sure" is right about 90% of the time. Modern deep
networks tend to be over-confident (Guo et al., 2017), which matters as soon as anyone acts on
the probabilities rather than only the top label.

* :func:`expected_calibration_error` bins predictions by confidence and averages the gap
  between confidence and accuracy, weighted by how many predictions fall in each bin.
* :func:`fit_temperature` learns one scalar ``T`` that rescales the logits (``logits / T``);
  it never changes the predicted class, only how sure the model claims to be.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    """Per-bin confidence, accuracy and count for a reliability diagram."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    count = np.bincount(idx, minlength=n_bins).astype(float)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_bins)
    acc_sum = np.bincount(idx, weights=correct, minlength=n_bins)
    safe = count.clip(min=1)
    return {
        "edges": edges,
        "confidence": conf_sum / safe,
        "accuracy": acc_sum / safe,
        "count": count,
    }


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    b = reliability_bins(probs, labels, n_bins)
    w = b["count"] / max(1.0, b["count"].sum())
    return float(np.sum(w * np.abs(b["accuracy"] - b["confidence"])))


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = probs[np.arange(len(labels)), labels].clip(min=1e-12)
    return float(-np.log(p).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[labels]
    return float(((probs - onehot) ** 2).sum(1).mean())


def calibration_report(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    return {
        "ece": expected_calibration_error(probs, labels, n_bins),
        "nll": nll(probs, labels),
        "brier": brier(probs, labels),
        "mean_confidence": float(probs.max(1).mean()),
        "accuracy": float((probs.argmax(1) == labels).mean()),
    }


def fit_temperature(logits: np.ndarray, labels: np.ndarray, iters: int = 200) -> float:
    """Find the temperature that minimises NLL on held-out logits (LBFGS on log T)."""
    z = torch.as_tensor(logits, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
