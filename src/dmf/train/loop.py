"""The training loop: AMP, cosine schedule with warmup, early stopping, seed control."""

import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from dmf.config import TrainConfig
from dmf.data.dataset import DeckMotionDataset
from dmf.data.normalize import NormStats, normalize_target
from dmf.models.base import BaseForecaster
from dmf.train.losses import LossFn, mse_loss

__all__ = ["EarlyStopper", "TrainResult", "fit", "set_seed", "train_one_epoch", "validate"]

# Autocast dtype by config name.
_AMP_DTYPES: dict[str, torch.dtype | None] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "off": None,
}


@dataclass(frozen=True)
class TrainResult:
    """Outcome of one training run, for one model at one seed."""

    seed: int
    best_val_loss: float
    best_epoch: int
    epochs_run: int
    train_losses: tuple[float, ...]
    val_losses: tuple[float, ...]
    checkpoint_path: Path
    wall_time_s: float


def set_seed(seed: int, *, deterministic: bool = True) -> None:
    """Seed every generator that affects a training run."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        # cuBLAS reads this before its first handle is created.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class EarlyStopper:
    """Stop training when validation loss has not improved for `patience` epochs."""

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        """Configure the stopper."""
        if patience < 0:
            raise ValueError(f"patience must be non-negative, got {patience}")
        if min_delta < 0.0:
            raise ValueError(f"min_delta must be non-negative, got {min_delta}")
        self.patience = patience
        self.min_delta = min_delta
        self._best = math.inf
        self._since_improvement = 0
        self.best_epoch = -1
        self._epoch = -1

    def update(self, val_loss: float) -> bool:
        """Record an epoch's validation loss and report whether to stop."""
        self._epoch += 1
        if val_loss < self._best - self.min_delta:
            self._best = val_loss
            self.best_epoch = self._epoch
            self._since_improvement = 0
            return False
        self._since_improvement += 1
        return self._since_improvement > self.patience

    @property
    def best_loss(self) -> float:
        """Lowest validation loss seen so far, dimensionless."""
        return self._best


def _target_scale(loader: DataLoader[tuple[Tensor, Tensor, Tensor]]) -> NormStats | None:
    """Recover the target-channel normalisation statistics from a loader."""
    dataset = loader.dataset
    if isinstance(dataset, DeckMotionDataset):
        return dataset.norm_stats.subset(dataset.target_columns)
    return None


def _normalised_target(y: Tensor, window_mean: Tensor, stats: NormStats | None) -> Tensor:
    """Put a loader's target into the model's dimensionless space."""
    if stats is None:
        return y
    return normalize_target(y, stats, window_mean)


def _lr_at(step: int, total_steps: int, cfg: TrainConfig) -> float:
    """Return the learning rate at a global optimisation step."""
    total = max(total_steps, 1)
    warmup = int(cfg.warmup_frac * total)
    if warmup > 0 and step < warmup:
        return cfg.lr * float(step + 1) / float(warmup)
    progress = (step - warmup) / max(total - warmup, 1)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def _autocast(device: torch.device, cfg: TrainConfig) -> torch.autocast:
    """Return the autocast context for a device and config."""
    dtype = _AMP_DTYPES[cfg.amp_dtype]
    enabled = dtype is not None and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=dtype or torch.float32, enabled=enabled)


def train_one_epoch(
    model: BaseForecaster,
    loader: DataLoader[tuple[Tensor, Tensor, Tensor]],
    cfg: TrainConfig,
    epoch: int,
    total_epochs: int,
    *,
    loss_fn: LossFn = mse_loss,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Run one training epoch."""
    device = next(model.parameters()).device
    opt = (
        optimizer
        if optimizer is not None
        else torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    )
    stats = _target_scale(loader)
    steps_per_epoch = max(len(loader), 1)
    total_steps = steps_per_epoch * max(total_epochs, 1)

    model.train()
    total_loss = 0.0
    n_batches = 0
    for i, (x, y, window_mean) in enumerate(loader):
        lr = _lr_at(epoch * steps_per_epoch + i, total_steps, cfg)
        for group in opt.param_groups:
            group["lr"] = lr
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        window_mean = window_mean.to(device, non_blocking=True)
        target = _normalised_target(y, window_mean, stats)
        opt.zero_grad(set_to_none=True)
        with _autocast(device, cfg):
            loss = loss_fn(model(x).float(), target.float())
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        total_loss += float(loss.detach())
        n_batches += 1
    return total_loss / max(n_batches, 1)


def validate(
    model: BaseForecaster,
    loader: DataLoader[tuple[Tensor, Tensor, Tensor]],
    cfg: TrainConfig,
    *,
    loss_fn: LossFn = mse_loss,
) -> float:
    """Evaluate the model on the validation partition."""
    device = next(model.parameters()).device
    stats = _target_scale(loader)
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for x, y, window_mean in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            window_mean = window_mean.to(device, non_blocking=True)
            target = _normalised_target(y, window_mean, stats)
            with _autocast(device, cfg):
                loss = loss_fn(model(x).float(), target.float())
            n = int(y.shape[0])
            total += float(loss.detach()) * n
            count += n
    return total / max(count, 1)


def fit(
    model: BaseForecaster,
    train_loader: DataLoader[tuple[Tensor, Tensor, Tensor]],
    val_loader: DataLoader[tuple[Tensor, Tensor, Tensor]],
    cfg: TrainConfig,
    seed: int,
    checkpoint_dir: Path,
    *,
    loss_fn: LossFn = mse_loss,
    label: str = "",
) -> TrainResult:
    """Train one model at one seed to convergence or early stop."""
    set_seed(seed)
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(
        device.type, enabled=cfg.amp_dtype == "fp16" and device.type == "cuda"
    )
    stopper = EarlyStopper(cfg.patience)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stem = label or type(model).__name__.lower()
    checkpoint_path = checkpoint_dir / f"{stem}_seed{seed}.pt"

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    started = time.perf_counter()
    for epoch in range(cfg.epochs):
        train_losses.append(
            train_one_epoch(
                model,
                train_loader,
                cfg,
                epoch,
                cfg.epochs,
                loss_fn=loss_fn,
                optimizer=optimizer,
                scaler=scaler,
            )
        )
        val_loss = validate(model, val_loader, cfg, loss_fn=loss_fn)
        val_losses.append(val_loss)
        improved = val_loss < stopper.best_loss
        should_stop = stopper.update(val_loss)
        if improved:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if should_stop:
            break
    elapsed = time.perf_counter() - started

    model.load_state_dict(best_state)
    torch.save(best_state, checkpoint_path)
    model.eval()
    return TrainResult(
        seed=seed,
        best_val_loss=stopper.best_loss,
        best_epoch=stopper.best_epoch,
        epochs_run=len(val_losses),
        train_losses=tuple(train_losses),
        val_losses=tuple(val_losses),
        checkpoint_path=checkpoint_path,
        wall_time_s=elapsed,
    )
