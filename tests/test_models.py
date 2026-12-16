import pytest
import torch

from cifar10cls.models import build_model, gradcam_target_layer
from cifar10cls.utils import count_parameters


@pytest.mark.parametrize("name", ["simple_cnn", "resnet18", "resnet34"])
def test_output_shape(name):
    model = build_model(name).eval()
    with torch.no_grad():
        out = model(torch.randn(4, 3, 32, 32))
    assert out.shape == (4, 10)
    assert torch.isfinite(out).all()


def test_resnet18_parameter_count():
    # The CIFAR ResNet-18 has about 11.17M parameters.
    n = count_parameters(build_model("resnet18"))
    assert 11_100_000 < n < 11_250_000


def test_simple_cnn_is_smaller_than_resnet():
    assert count_parameters(build_model("simple_cnn")) < count_parameters(build_model("resnet18")) / 3


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("vit_huge")


@pytest.mark.parametrize("name", ["simple_cnn", "resnet18"])
def test_gradcam_layer_resolution(name):
    model = build_model(name).eval()
    feats = {}
    handle = gradcam_target_layer(model).register_forward_hook(lambda m, i, o: feats.setdefault("x", o))
    model(torch.randn(1, 3, 32, 32))
    handle.remove()
    # Grad-CAM layer keeps some spatial resolution (8x8 for the CNN, 4x4 for ResNet).
    assert feats["x"].shape[-1] in (4, 8)


def test_residual_blocks_start_as_identity():
    model = build_model("resnet18")
    block = model.layer1[0]
    assert torch.all(block.bn2.weight == 0)


def test_can_overfit_tiny_batch():
    model = build_model("simple_cnn")
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 10, (16,))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(60):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    assert (model(x).argmax(1) == y).float().mean() > 0.9


def test_mac_counts_match_known_values():
    from cifar10cls.utils import count_macs

    # The CIFAR ResNet-18 is widely quoted at 0.56 GMACs per 32 x 32 image.
    assert abs(count_macs(build_model("resnet18")) / 1e9 - 0.555) < 0.01
    lin = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 10))
    assert count_macs(lin) == 3 * 32 * 32 * 10
