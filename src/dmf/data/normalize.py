"""Per-window de-meaning and train-split-only channel scaling."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from dmf.typedefs import FloatArray

__all__ = [
    "NormStats",
    "RevIN",
    "apply_norm",
    "build_norm_stats",
    "demean_window",
    "invert_norm",
    "is_train_partition",
    "normalize_target",
]


def is_train_partition(fitted_on: str) -> bool:
    """Report whether a provenance label names a training partition."""
    return fitted_on == "train" or fitted_on.endswith("/train")


@dataclass(frozen=True)
class NormStats:
    """Per-channel normalisation statistics and their provenance."""

    channels: tuple[str, ...]
    scale: FloatArray
    fitted_on: str
    n_realizations: int

    def subset(self, channels: tuple[str, ...]) -> "NormStats":
        """Restrict the statistics to a subset of channels, preserving provenance."""
        unknown = [c for c in channels if c not in self.channels]
        if unknown:
            raise ValueError(f"channels {unknown} are not in {list(self.channels)}")
        index = [self.channels.index(c) for c in channels]
        return NormStats(
            channels=tuple(channels),
            scale=self.scale[index],
            fitted_on=self.fitted_on,
            n_realizations=self.n_realizations,
        )


def build_norm_stats(
    scale: FloatArray,
    channels: tuple[str, ...],
    fitted_on: str,
    n_realizations: int,
) -> NormStats:
    """Validate and wrap a pre-computed per-channel scale."""
    if not is_train_partition(fitted_on):
        raise ValueError(
            f"normalisation statistics must be fitted on a training partition, got "
            f"fitted_on={fitted_on!r}"
        )
    scale = np.asarray(scale, dtype=np.float64)
    if scale.shape != (len(channels),):
        raise ValueError(f"scale has shape {scale.shape}, expected ({len(channels)},)")
    dead = [name for name, s in zip(channels, scale.tolist(), strict=True) if s <= 0.0]
    if dead:
        raise ValueError(f"channels {dead} have zero variance on the training split")
    return NormStats(
        channels=tuple(channels),
        scale=scale,
        fitted_on=fitted_on,
        n_realizations=n_realizations,
    )


def demean_window(x: Tensor) -> tuple[Tensor, Tensor]:
    """Subtract the per-window, per-channel mean from a batch of input windows."""
    if x.ndim != 3:
        raise ValueError(f"x must have shape (B, L, C), got {tuple(x.shape)}")
    mean = x.mean(dim=1, keepdim=True)
    return x - mean, mean


def _scale_tensor(stats: NormStats, like: Tensor) -> Tensor:
    """Return the fitted scale as a tensor on the dtype and device of `like`."""
    return torch.as_tensor(stats.scale, dtype=like.dtype, device=like.device)


def apply_norm(x: Tensor, stats: NormStats) -> Tensor:
    """Divide each channel by its fitted scale."""
    if not is_train_partition(stats.fitted_on):
        raise ValueError(
            f"refusing to normalise with statistics fitted on {stats.fitted_on!r}: only "
            f"training-partition statistics may be applied"
        )
    if x.shape[-1] != len(stats.channels):
        raise ValueError(
            f"x has {x.shape[-1]} channels but stats cover {len(stats.channels)}: "
            f"{list(stats.channels)}"
        )
    return x / _scale_tensor(stats, x)


def invert_norm(y: Tensor, stats: NormStats, window_mean: Tensor) -> Tensor:
    """Map a model output back into corpus units."""
    if y.ndim not in (3, 4):
        raise ValueError(f"y must have shape (B, H, C) or (B, H, C, Q), got {tuple(y.shape)}")
    n_channels = len(stats.channels)
    if y.shape[2] != n_channels:
        raise ValueError(
            f"y has {y.shape[2]} channels but stats cover {n_channels}: {list(stats.channels)}"
        )
    if window_mean.ndim != 3 or window_mean.shape[1] != 1:
        raise ValueError(f"window_mean must have shape (B, 1, C), got {tuple(window_mean.shape)}")
    if window_mean.shape[0] != y.shape[0] or window_mean.shape[2] != n_channels:
        raise ValueError(
            f"window_mean {tuple(window_mean.shape)} is inconsistent with y "
            f"{tuple(y.shape)} and {n_channels} channels"
        )
    scale = _scale_tensor(stats, y)
    mean = window_mean.to(dtype=y.dtype)
    if y.ndim == 4:
        return y * scale[:, None] + mean[..., None]
    return y * scale + mean


def normalize_target(y: Tensor, stats: NormStats, window_mean: Tensor) -> Tensor:
    """Map a target from corpus units into the model's dimensionless space."""
    if y.ndim != 3:
        raise ValueError(f"y must have shape (B, H, C), got {tuple(y.shape)}")
    n_channels = len(stats.channels)
    if y.shape[2] != n_channels:
        raise ValueError(
            f"y has {y.shape[2]} channels but stats cover {n_channels}: {list(stats.channels)}"
        )
    if window_mean.ndim != 3 or window_mean.shape[1] != 1:
        raise ValueError(f"window_mean must have shape (B, 1, C), got {tuple(window_mean.shape)}")
    if window_mean.shape[0] != y.shape[0] or window_mean.shape[2] != n_channels:
        raise ValueError(
            f"window_mean {tuple(window_mean.shape)} is inconsistent with y "
            f"{tuple(y.shape)} and {n_channels} channels"
        )
    return (y - window_mean.to(dtype=y.dtype)) / _scale_tensor(stats, y)


class RevIN(nn.Module):
    """Reversible instance normalisation, as an alternative to plain de-meaning."""

    def __init__(self, n_channels: int, eps: float = 1e-5, affine: bool = True) -> None:
        """Initialise the layer."""
        super().__init__()
        if n_channels < 1:
            raise ValueError(f"n_channels must be positive, got {n_channels}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.n_channels = n_channels
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(n_channels))
            self.bias = nn.Parameter(torch.zeros(n_channels))
        self._mean: Tensor | None = None
        self._std: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        """Normalise a batch of windows, caching the statistics for inversion."""
        if x.ndim != 3 or x.shape[-1] != self.n_channels:
            raise ValueError(f"x must have shape (B, L, {self.n_channels}), got {tuple(x.shape)}")
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False) + self.eps
        self._mean = mean.detach()
        self._std = std.detach()
        out = (x - mean) / std
        if self.affine:
            out = out * self.weight + self.bias
        return out

    def inverse(self, y: Tensor) -> Tensor:
        """Undo the most recent `forward`, restoring corpus units."""
        if self._mean is None or self._std is None:
            raise RuntimeError("RevIN.inverse called before RevIN.forward")
        if y.ndim != 3 or y.shape[-1] != self.n_channels:
            raise ValueError(f"y must have shape (B, H, {self.n_channels}), got {tuple(y.shape)}")
        if y.shape[0] != self._mean.shape[0]:
            raise ValueError(
                f"y has batch {y.shape[0]} but the cached statistics have {self._mean.shape[0]}"
            )
        out = y
        if self.affine:
            out = (out - self.bias) / self.weight
        return out * self._std + self._mean
