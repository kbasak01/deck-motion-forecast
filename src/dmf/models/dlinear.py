"""DLinear: series decomposition followed by one linear layer per component."""

from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from dmf.models.base import BaseForecaster
from dmf.models.heads import HeadKind, clamp_log_variance
from dmf.train.registry import register_model

__all__ = ["DLinear", "moving_average", "series_decompose"]


def moving_average(x: Tensor, kernel_size: int) -> Tensor:
    """Compute a centred moving average along the time axis."""
    if x.ndim != 3:
        raise ValueError(f"x must have shape (B, L, C), got {tuple(x.shape)}")
    lookback = int(x.shape[1])
    if not 1 <= kernel_size <= lookback:
        raise ValueError(f"kernel_size must be in [1, L={lookback}], got {kernel_size}")
    if kernel_size == 1:
        return x.clone()
    front = (kernel_size - 1) // 2
    back = kernel_size // 2
    padded = F.pad(x.transpose(1, 2), (front, back), mode="replicate")
    smoothed = F.avg_pool1d(padded, kernel_size=kernel_size, stride=1)
    return smoothed.transpose(1, 2)


def series_decompose(x: Tensor, kernel_size: int) -> tuple[Tensor, Tensor]:
    """Split a series into a moving-average trend and a remainder."""
    trend = moving_average(x, kernel_size)
    return trend, x - trend


@register_model("dlinear")
class DLinear(BaseForecaster):
    """Decomposition linear forecaster."""

    FIT_KIND = "sgd"
    SUPPORTED_HEADS: ClassVar[tuple[HeadKind, ...]] = ("point", "quantile", "gaussian")

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        kernel_size: int = 25,
        individual: bool = False,
        n_quantiles: int = 0,
        head: HeadKind | None = None,
    ) -> None:
        """Configure the model."""
        super().__init__(
            lookback, max_horizon, n_input_channels, n_target_channels, n_quantiles, head
        )
        if not 1 <= kernel_size <= lookback:
            raise ValueError(f"kernel_size must be in [1, lookback={lookback}], got {kernel_size}")
        self.kernel_size = kernel_size
        self.individual = individual
        self._per_channel_out = max_horizon * self.n_output_params
        n_maps = n_target_channels if individual else 1
        self.trend = nn.ModuleList(
            nn.Linear(lookback, self._per_channel_out) for _ in range(n_maps)
        )
        self.remainder = nn.ModuleList(
            nn.Linear(lookback, self._per_channel_out) for _ in range(n_maps)
        )

    def _predict(self, x: Tensor) -> Tensor:
        """Forecast by summing the trend and remainder projections."""
        targets = x[:, :, : self.n_target_channels]
        trend, remainder = series_decompose(targets, self.kernel_size)
        trend = trend.transpose(1, 2)
        remainder = remainder.transpose(1, 2)
        if self.individual:
            parts = [
                self.trend[c](trend[:, c, :]) + self.remainder[c](remainder[:, c, :])
                for c in range(self.n_target_channels)
            ]
            out = torch.stack(parts, dim=1)
        else:
            out = self.trend[0](trend) + self.remainder[0](remainder)
        # out: (B, C_out, H * K) -> (B, H, C_out[, K])
        if self.head_kind == "point":
            return out.transpose(1, 2)
        fanned = out.view(
            x.shape[0], self.n_target_channels, self.max_horizon, self.n_output_params
        ).permute(0, 2, 1, 3)
        return clamp_log_variance(fanned) if self.head_kind == "gaussian" else fanned
