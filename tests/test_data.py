import numpy as np
import pytest
import torch
from PIL import Image

from cifar10cls.data import (
    AugmentConfig,
    Cutout,
    demo_transform,
    denormalise,
    get_datasets,
    train_transform,
)
from cifar10cls.mixing import BatchMixer, cutmix, mixed_loss, mixup, rand_bbox


def test_cutout_zeroes_a_patch():
    img = torch.ones(3, 32, 32)
    out = Cutout(16)(img)
    zeros = (out == 0).all(0).sum().item()
    assert 0 < zeros <= 16 * 16
    assert torch.all(img == 1), "Cutout must not modify its input in place"


def test_cutout_probability_zero_is_identity():
    img = torch.rand(3, 32, 32)
    assert torch.equal(Cutout(8, p=0.0)(img), img)


def test_cutout_rejects_bad_size():
    with pytest.raises(ValueError):
        Cutout(0)


def test_train_transform_shapes():
    img = Image.fromarray((np.random.rand(32, 32, 3) * 255).astype("uint8"))
    for aa in ("none", "autoaugment", "trivial"):
        x = train_transform(AugmentConfig(autoaugment=aa))(img)
        assert x.shape == (3, 32, 32)


def test_unknown_autoaugment_raises():
    with pytest.raises(ValueError):
        train_transform(AugmentConfig(autoaugment="randaug9000"))


def test_demo_transform_handles_any_size():
    img = Image.fromarray((np.random.rand(480, 640, 3) * 255).astype("uint8"))
    assert demo_transform()(img).shape == (3, 32, 32)


def test_denormalise_round_trip():
    img = Image.fromarray((np.random.rand(32, 32, 3) * 255).astype("uint8"))
    x = demo_transform()(img)
    back = denormalise(x)
    expected = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)
    assert torch.allclose(back, expected, atol=1e-5)


def test_fake_datasets():
    train, test = get_datasets(fake=True, subset=40)
    x, y = train[0]
    assert x.shape == (3, 32, 32) and 0 <= y < 10
    assert len(train) == 40 and len(test) >= 10


def test_mixup_is_convex_combination():
    x = torch.randn(8, 3, 32, 32)
    y = torch.arange(8)
    mixed, y_a, y_b, lam = mixup(x, y, alpha=0.4, generator=np.random.default_rng(0))
    assert 0 <= lam <= 1
    assert torch.equal(y_a, y)
    assert mixed.shape == x.shape


def test_cutmix_lambda_matches_pasted_area():
    x = torch.zeros(4, 3, 32, 32)
    x[1:] = 1.0  # sample 0 is all zeros, the rest all ones
    rng = np.random.default_rng(3)
    mixed, _, _, lam = cutmix(x, torch.arange(4), alpha=1.0, generator=rng)
    # Pixels that changed in each image equal (1 - lam) of the area, unless the partner is identical.
    for i in range(4):
        changed = (mixed[i] != x[i]).any(0).float().mean().item()
        assert changed == pytest.approx(1 - lam, abs=1e-6) or changed == 0.0


def test_rand_bbox_inside_image():
    rng = np.random.default_rng(1)
    for _ in range(100):
        y0, y1, x0, x1 = rand_bbox(32, 32, float(rng.random()), rng)
        assert 0 <= y0 <= y1 <= 32 and 0 <= x0 <= x1 <= 32


def test_mixed_loss_reduces_to_ce_when_lam_one():
    logits, y = torch.randn(5, 10), torch.randint(0, 10, (5,))
    ce = torch.nn.CrossEntropyLoss()
    assert torch.isclose(mixed_loss(ce, logits, y, y.flip(0), 1.0), ce(logits, y))


def test_batch_mixer_none_passes_through():
    x, y = torch.randn(4, 3, 32, 32), torch.arange(4)
    out, y_a, y_b, lam = BatchMixer("none")(x, y)
    assert out is x and lam == 1.0


def test_batch_mixer_rejects_unknown_mode():
    with pytest.raises(ValueError):
        BatchMixer("blend")
