import csv

import numpy as np
import torch
from PIL import Image

from cifar10cls.config import TrainConfig
from cifar10cls.predict import collect, main, normalised_entropy
from cifar10cls.train import train


def test_entropy_bounds():
    assert normalised_entropy(np.eye(10)[[3]])[0] < 1e-6
    assert abs(normalised_entropy(np.full((1, 10), 0.1))[0] - 1.0) < 1e-6


def test_predict_folder_to_csv(tmp_path):
    cfg = TrainConfig(model="simple_cnn", epochs=1, batch_size=16, fake_data=True, subset=32,
                      device="cpu", amp=False, num_workers=0, output_dir=str(tmp_path / "run"))
    train(cfg)
    imgs = tmp_path / "imgs" / "nested"
    imgs.mkdir(parents=True)
    for i in range(3):
        Image.fromarray((np.random.rand(40, 50, 3) * 255).astype("uint8")).save(imgs / f"{i}.png")
    (imgs / "notes.txt").write_text("not an image")
    assert len(collect([str(tmp_path / "imgs")])) == 3
    out = tmp_path / "preds.csv"
    torch.manual_seed(0)
    main([str(tmp_path / "imgs"), "--checkpoint", str(tmp_path / "run" / "best.pt"),
          "--out", str(out), "--device", "cpu"])
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 3
    assert {"file", "top1", "p1", "top3", "entropy"} <= set(rows[0])
    assert all(float(r["p1"]) >= float(r["p2"]) >= float(r["p3"]) for r in rows)
