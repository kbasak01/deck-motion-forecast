"""DLinear solved in closed form instead of by SGD."""

from typing import ClassVar, cast

import numpy as np
import torch
from torch import nn

from dmf.models.base import FitKind
from dmf.models.dlinear import DLinear
from dmf.models.heads import HeadKind
from dmf.train.registry import register_model
from dmf.typedefs import FloatArray

__all__ = ["DLinearOLS"]


@register_model("dlinear_ols")
class DLinearOLS(DLinear):
    """Channel-independent DLinear whose coefficients are solved, not trained."""

    FIT_KIND: ClassVar[FitKind] = "closed_form"  # type: ignore[assignment]

    # Least squares has no pinball or Gaussian NLL counterpart.
    SUPPORTED_HEADS: ClassVar[tuple[HeadKind, ...]] = ("point",)

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        kernel_size: int = 25,
        ridge: float = 0.0,
    ) -> None:
        """Configure the model."""
        super().__init__(
            lookback,
            max_horizon,
            n_input_channels,
            n_target_channels,
            kernel_size=kernel_size,
            individual=False,
            n_quantiles=0,
        )
        if ridge < 0.0:
            raise ValueError(f"ridge must be non-negative, got {ridge}")
        self.ridge = ridge

    def set_coefficients(self, weight: FloatArray, bias: FloatArray) -> None:
        """Install a solved coefficient matrix."""
        w = np.asarray(weight, dtype=np.float64)
        b = np.asarray(bias, dtype=np.float64)
        expected_w = (2 * self.lookback, self.max_horizon)
        if w.shape != expected_w:
            raise ValueError(f"weight has shape {w.shape}, expected {expected_w}")
        if b.shape != (self.max_horizon,):
            raise ValueError(f"bias has shape {b.shape}, expected {(self.max_horizon,)}")
        trend = cast(nn.Linear, self.trend[0])
        remainder = cast(nn.Linear, self.remainder[0])
        with torch.no_grad():
            # nn.Linear applies x @ W.T, so the (in, out) solve transposes on the way in.
            trend.weight.copy_(torch.from_numpy(w[: self.lookback].T.copy()).float())
            remainder.weight.copy_(torch.from_numpy(w[self.lookback :].T.copy()).float())
            trend.bias.copy_(torch.from_numpy(b.copy()).float())
            remainder.bias.zero_()
