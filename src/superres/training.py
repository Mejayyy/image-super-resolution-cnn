"""Training loop with warm-up, cosine decay, mixed precision, averaged weights and resuming."""

from __future__ import annotations

import copy
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import TrainConfig
from .data import load_split, training_batches
from .degradation import degrade
from .inference import super_resolve
from .metrics import score_images
from .models import build_model, count_parameters, save_model

HISTORY_FIELDS = ["epoch", "learning_rate", "train_mse", "val_mse", "val_psnr", "val_ssim", "seconds"]


def reconstruction_loss(sr: Tensor, hr: Tensor, lr: Tensor, consistency_weight: float = 0.0) -> Tensor:
    """MSE to the target, optionally mixed with the MSE between the downscaled output and the input."""
    loss = F.mse_loss(sr, hr)
    if consistency_weight:
        consistency = F.mse_loss(degrade(sr), lr)
        loss = (1 - consistency_weight) * loss + consistency_weight * consistency
    return loss


def learning_rate_factor(step: int, total: int, warmup: int, floor: float) -> float:
    """Linear warm-up, then cosine decay from 1 to `floor`."""
    warmup = min(warmup, total // 10)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def update_average(average: nn.Module, model: nn.Module, decay: float) -> None:
    for a, p in zip(average.parameters(), model.parameters(), strict=True):
        a.lerp_(p, 1 - decay)


def _save_state(path: Path, state: dict) -> None:
    """Write to a temporary file first, so an interrupted save never leaves a broken checkpoint."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(
    config: TrainConfig,
    data_dir: Path | str,
    run_dir: Path | str,
    *,
    device: torch.device | str = "cpu",
    limit: int | None = None,
    resume: bool = False,
) -> dict[str, float]:
    """Train one network and return its validation metrics.

    `run_dir` receives `history.csv`, `state.pt` (for resuming) and `model.pt`. The saved model
    is the weight average at the last epoch. Picking the best epoch on the validation set would
    make the validation score optimistic.
    """
    run_dir, device = Path(run_dir), torch.device(device)
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path, history_path = run_dir / "state.pt", run_dir / "history.csv"
    if state_path.exists() and not resume:
        raise FileExistsError(f"{run_dir} already holds a run, use --resume or another --output")

    on_gpu = device.type == "cuda"
    torch.backends.cudnn.benchmark = on_gpu
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)

    train_set = load_split(data_dir, "train", limit).to(device)
    val_set = load_split(data_dir, "validation", limit).to(device)
    steps_per_epoch = len(train_set) // config.batch_size
    if not steps_per_epoch:
        raise ValueError(f"{len(train_set)} images do not fill a batch of {config.batch_size}")

    model = build_model(config.model, **config.model_args).to(device, memory_format=torch.channels_last)
    average = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, fused=on_gpu)
    total_steps = config.epochs * steps_per_epoch
    floor = config.final_learning_rate / config.learning_rate
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, total_steps, config.warmup_steps, floor)
    )
    scaler = torch.amp.GradScaler(enabled=on_gpu)
    parts = {
        "model": model,
        "average": average,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scaler": scaler,
    }

    history: list[dict] = []
    if resume and state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(state[name])
        generator.set_state(state["generator"].cpu())
        history = state["history"]
        print(f"Resuming after epoch {len(history)}")

    print(
        f"Training {config.model} ({count_parameters(model):,} parameters) on {device}: "
        f"{len(train_set)} images, {config.epochs} epochs of {steps_per_epoch} steps"
    )
    metrics: dict[str, float] = {}
    for epoch in range(len(history) + 1, config.epochs + 1):
        started = time.perf_counter()
        model.train()
        running = torch.zeros((), device=device)
        for lr, hr in training_batches(
            train_set,
            config.batch_size,
            generator,
            dihedral_aug=config.dihedral_aug,
            redegrade_prob=config.redegrade_prob,
            crop_size=config.crop_size,
        ):
            with torch.autocast(device.type, dtype=torch.float16, enabled=on_gpu):
                sr = model(lr.contiguous(memory_format=torch.channels_last))
            loss = reconstruction_loss(sr.float(), hr, lr, config.consistency_weight)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step = scheduler.last_epoch
            update_average(average, model, min(config.ema_decay, (1 + step) / (10 + step)))
            running += loss.detach()

        train_mse = running.item() / steps_per_epoch * 255**2
        if not math.isfinite(train_mse):
            raise RuntimeError(f"training diverged in epoch {epoch}, try a lower learning_rate")
        row = {
            "epoch": epoch,
            "learning_rate": scheduler.get_last_lr()[0],
            "train_mse": train_mse,
        }
        if epoch % config.eval_every == 0 or epoch == config.epochs:
            metrics = score_images(super_resolve(average, val_set.lr), val_set.hr)
            row |= {f"val_{name}": value for name, value in metrics.items()}
        row["seconds"] = time.perf_counter() - started
        history.append(row)

        with history_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)
        if epoch % 5 == 0 or epoch == config.epochs:
            state = {name: part.state_dict() for name, part in parts.items()}
            _save_state(state_path, state | {"generator": generator.get_state(), "history": history})
        scores = f"val MSE {row['val_mse']:7.2f}  PSNR {row['val_psnr']:.3f}  " if "val_mse" in row else ""
        print(
            f"epoch {epoch:3d}/{config.epochs}  train MSE {train_mse:7.2f}  {scores}{row['seconds']:.1f}s",
            flush=True,
        )

    if not metrics:  # resumed a run that had already finished
        metrics = score_images(super_resolve(average, val_set.lr), val_set.hr)
    save_model(run_dir / "model.pt", average, config.model, config.model_args, metrics)
    return metrics
