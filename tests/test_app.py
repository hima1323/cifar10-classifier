"""Headless checks of the Streamlit demo with streamlit.testing."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")


def test_app_renders_without_a_model(monkeypatch, tmp_path):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "CIFAR-10 classifier" in text


def test_app_has_heatmap_controls():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    labels = [s.label for s in at.sidebar.slider]
    assert "Overlay strength" in labels and "Classes to show" in labels
    assert np.isclose(at.sidebar.slider[0].value, 0.45)
