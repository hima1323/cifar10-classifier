"""Train a CIFAR-10 classifier.

Examples::

    # Full ResNet-18 run on a GPU (about 94-95% test accuracy in 30 epochs)
    python -m cifar10cls.train --config configs/resnet18.yaml

    # CPU smoke run on random images, no download needed
    python -m cifar10cls.train --config configs/smoke.yaml
"""

from __future__ import annotations

import argparse
import contextlib
import time
from dataclasses import fields
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from .config import TrainConfig
from .data import AugmentConfig, get_datasets, get_loaders
from .mixing import BatchMixer, mixed_loss
from .models import build_model
from .utils import (
    AverageMeter,
    count_macs,
    count_parameters,
    save_json,
    seed_everything,
    select_device,
)


def autocast_context(device: torch.device, enabled: bool):
    """Mixed precision: float16 autocast on CUDA and MPS, nothing on CPU."""
    if not enabled or device.type not in {"cuda", "mps"}:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16)


def make_scaler(device: torch.device, enabled: bool):
    use = enabled and device.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=use)
    except (AttributeError, TypeError):  # PyTorch < 2.3
        return torch.cuda.amp.GradScaler(enabled=use)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device, amp: bool = True,
             channels_last: bool = False) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_meter, correct, total = AverageMeter(), 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        with autocast_context(device, amp):
            logits = model(x)
            loss = criterion(logits.float(), y)
        loss_meter.update(loss.item(), x.size(0))
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return {"loss": loss_meter.avg, "acc": correct / max(total, 1)}


def save_checkpoint(path: Path, model: nn.Module, cfg: TrainConfig, epoch: int, metrics: dict,
                    optimizer=None, scheduler=None, scaler=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": cfg.model,
        "state_dict": getattr(model, "_orig_mod", model).state_dict(),
        "config": cfg.to_dict(),
        "epoch": epoch,
        "metrics": metrics,
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    torch.save(state, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Load a checkpoint written by :func:`save_checkpoint` and return (model, checkpoint)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def train(cfg: TrainConfig, resume: str | None = None) -> dict:
    seed_everything(cfg.seed)
    device = select_device(cfg.device)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_set, test_set = get_datasets(
        cfg.data_dir, cfg.augment, fake=cfg.fake_data, subset=cfg.subset or None, seed=cfg.seed
    )
    train_loader, test_loader = get_loaders(
        train_set, test_set, cfg.batch_size, cfg.num_workers, pin_memory=device.type == "cuda"
    )

    model = build_model(cfg.model).to(device)
    channels_last = cfg.channels_last and device.type == "cuda"
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = count_parameters(model)
    n_macs = count_macs(model)
    print(f"Model {cfg.model}: {n_params / 1e6:.2f}M parameters, {n_macs / 1e9:.2f} GMACs | "
          f"device {device} | "
          f"AMP {'on' if cfg.amp and device.type != 'cpu' else 'off'}")

    # No weight decay on biases and BatchNorm parameters.
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    optimizer = torch.optim.SGD(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, momentum=cfg.momentum, nesterov=cfg.nesterov,
    )
    steps_per_epoch = len(train_loader) if not cfg.max_steps else min(cfg.max_steps, len(train_loader))
    # OneCycleLR needs at least two warm-up and two cool-down steps. Very short runs (smoke tests)
    # get a slightly longer schedule than they use, which is harmless.
    total_steps = max(cfg.epochs * steps_per_epoch, 4)
    pct_start = min(max(cfg.pct_start, 2.0 / total_steps), 0.5)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, total_steps=total_steps,
        pct_start=pct_start, anneal_strategy="cos", div_factor=25.0, final_div_factor=1e4,
    )
    scaler = make_scaler(device, cfg.amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    mixer = BatchMixer(cfg.mix, cfg.mixup_alpha, cfg.cutmix_alpha, cfg.mix_prob, seed=cfg.seed)

    start_epoch, best_acc, history = 1, 0.0, []
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_acc = ckpt["metrics"].get("best_acc", 0.0)
        history = ckpt["metrics"].get("history", [])
        print(f"Resumed from {resume} at epoch {start_epoch}")

    train_model = torch.compile(model) if cfg.compile else model
    save_json(cfg.to_dict(), out / "config.json")

    for epoch in range(start_epoch, cfg.epochs + 1):
        train_model.train()
        loss_meter, correct, seen = AverageMeter(), 0, 0
        t0 = time.time()
        bar = tqdm(train_loader, total=steps_per_epoch, desc=f"epoch {epoch}/{cfg.epochs}", leave=False,
                   disable=None)
        for step, (x, y) in enumerate(bar):
            if cfg.max_steps and step >= cfg.max_steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if channels_last:
                x = x.to(memory_format=torch.channels_last)
            x, y_a, y_b, lam = mixer(x, y)
            with autocast_context(device, cfg.amp):
                logits = train_model(x)
                loss = mixed_loss(criterion, logits.float(), y_a, y_b, lam)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_meter.update(loss.item(), x.size(0))
            pred = logits.argmax(1)
            correct += (lam * (pred == y_a).float() + (1 - lam) * (pred == y_b).float()).sum().item()
            seen += x.size(0)
            bar.set_postfix(loss=f"{loss_meter.avg:.3f}", lr=f"{scheduler.get_last_lr()[0]:.4f}")

        test_metrics = evaluate(model, test_loader, device, cfg.amp, channels_last)
        record = {
            "epoch": epoch,
            "train_loss": loss_meter.avg,
            "train_acc": correct / max(seen, 1),
            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["acc"],
            "lr": scheduler.get_last_lr()[0],
            "seconds": time.time() - t0,
        }
        history.append(record)
        is_best = record["test_acc"] > best_acc
        best_acc = max(best_acc, record["test_acc"])
        print(f"epoch {epoch:3d} | train loss {record['train_loss']:.3f} acc {record['train_acc']:.3f} | "
              f"test loss {record['test_loss']:.3f} acc {record['test_acc']:.4f} | "
              f"{record['seconds']:.1f}s{'  *best' if is_best else ''}")

        metrics = {"best_acc": best_acc, "history": history, "params": n_params}
        save_checkpoint(out / "last.pt", model, cfg, epoch, metrics, optimizer, scheduler, scaler)
        if is_best:
            save_checkpoint(out / "best.pt", model, cfg, epoch, metrics)
        save_json(history, out / "history.json")

    summary = {"model": cfg.model, "params": n_params, "best_test_acc": best_acc,
               "final_test_acc": history[-1]["test_acc"] if history else None,
               "epochs": cfg.epochs, "device": str(device)}
    save_json(summary, out / "summary.json")
    print(f"Done. Best test accuracy {best_acc:.4f}. Checkpoints in {out}/")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, help="YAML config file")
    p.add_argument("--resume", type=str, help="Resume from a last.pt checkpoint")
    for f in fields(TrainConfig):
        if f.name == "augment":
            continue
        default = f.default
        flag = "--" + f.name.replace("_", "-")
        if isinstance(default, bool):
            p.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=None)
        else:
            p.add_argument(flag, dest=f.name, type=type(default), default=None)
    for f in fields(AugmentConfig):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            p.add_argument(flag, dest=f"aug_{f.name}", action=argparse.BooleanOptionalAction, default=None)
        else:
            p.add_argument(flag, dest=f"aug_{f.name}", type=type(f.default), default=None)
    return p


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    cfg = TrainConfig.from_yaml(args.config) if args.config else TrainConfig()
    for f in fields(TrainConfig):
        value = getattr(args, f.name, None)
        if f.name != "augment" and value is not None:
            setattr(cfg, f.name, value)
    for f in fields(AugmentConfig):
        value = getattr(args, f"aug_{f.name}", None)
        if value is not None:
            setattr(cfg.augment, f.name, value)
    return cfg


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train(config_from_args(args), resume=args.resume)


if __name__ == "__main__":
    main()
