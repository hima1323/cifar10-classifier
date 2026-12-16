import numpy as np
import pytest
import torch
from PIL import Image

from cifar10cls.gradcam import GradCAM, explain_image, overlay
from cifar10cls.models import build_model


@pytest.mark.parametrize("name", ["simple_cnn", "resnet18"])
def test_heatmap_shape_and_range(name):
    model = build_model(name)
    with GradCAM(model) as cam:
        maps, logits = cam(torch.randn(3, 3, 32, 32))
    assert maps.shape == (3, 32, 32)
    assert logits.shape == (3, 10)
    assert maps.min() >= 0 and maps.max() <= 1 + 1e-6


def test_hooks_are_removed():
    model = build_model("resnet18")
    layer = model.layer4[-1]
    with GradCAM(model):
        assert len(layer._forward_hooks) == 1
    assert len(layer._forward_hooks) == 0


def test_explicit_target_changes_map():
    model = build_model("simple_cnn")
    # Give the head distinct per-class weights so different targets give different maps.
    torch.nn.init.normal_(model.fc.weight, std=1.0)
    x = torch.randn(1, 3, 32, 32)
    with GradCAM(model) as cam:
        a, _ = cam(x, target=0)
        b, _ = cam(x, target=5)
    assert not torch.allclose(a, b)


def test_gradcam_localises_a_planted_feature():
    """With a bright patch in the top-left and a dark image elsewhere, the map should peak there."""

    class TinyNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, 3, padding=1)
            self.fc = torch.nn.Linear(4, 10)

        def forward(self, x):
            return self.fc(torch.relu(self.conv(x)).mean((2, 3)))

        @property
        def gradcam_layer(self):
            return self.conv

    model = TinyNet()
    with torch.no_grad():
        model.conv.weight.abs_()
        model.conv.bias.zero_()
        model.fc.weight.fill_(1.0)
    x = torch.zeros(1, 3, 32, 32)
    x[..., 2:12, 2:12] = 1.0
    with GradCAM(model) as cam:
        maps, _ = cam(x, target=0)
    m = maps[0]
    assert m[:16, :16].mean() > 3 * m[16:, 16:].mean()
    assert m.argmax().item() // 32 < 16 and m.argmax().item() % 32 < 16


def test_model_mode_is_restored():
    model = build_model("simple_cnn").train()
    with GradCAM(model) as cam:
        cam(torch.randn(1, 3, 32, 32))
    assert model.training


def test_overlay_range():
    img = np.random.rand(16, 16, 3)
    out = overlay(img, np.random.rand(16, 16))
    assert out.shape == (16, 16, 3) and out.min() >= 0 and out.max() <= 1


def test_explain_image_end_to_end():
    model = build_model("simple_cnn").eval()
    img = Image.fromarray((np.random.rand(120, 90, 3) * 255).astype("uint8"))
    res = explain_image(model, img, display_size=64)
    assert res["probs"].shape == (10,)
    assert abs(res["probs"].sum() - 1) < 1e-4
    assert res["overlay"].shape == (64, 64, 3)
    assert res["cam"].shape == (32, 32)


def test_temperature_softens_probabilities_but_keeps_the_class():
    torch.manual_seed(0)
    model = build_model("simple_cnn").eval()
    img = Image.fromarray((np.random.rand(40, 40, 3) * 255).astype("uint8"))
    sharp = explain_image(model, img, display_size=32, temperature=0.2)
    soft = explain_image(model, img, display_size=32, temperature=5.0)
    assert sharp["pred"] == soft["pred"]
    assert sharp["probs"].max() > soft["probs"].max()
    assert np.allclose(sharp["cam"], soft["cam"], atol=1e-5)
