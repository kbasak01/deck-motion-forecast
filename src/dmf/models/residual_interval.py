"""Interval baseline: a closed-form point forecast plus its empirical residual quantiles."""

from typing import ClassVar

import numpy as np
import torch
from torch import Tensor

from dmf.models.base import BaseForecaster, FitKind
from dmf.models.dlinear_ols import DLinearOLS
from dmf.models.heads import QUANTILE_FAN_9, HeadKind
from dmf.train.registry import register_model
from dmf.typedefs import FloatArray

__all__ = ["EmpiricalResidualInterval"]


@register_model("residual_interval")
class EmpiricalResidualInterval(BaseForecaster):
    """A closed-form point model wrapped in its own empirical residual quantiles."""

    # Solved, not trained: the point half from the shared moments pass, the fan from one streaming
    # pass over the validation split.
    FIT_KIND: ClassVar[FitKind] = "closed_form"

    SUPPORTED_HEADS: ClassVar[tuple[HeadKind, ...]] = ("quantile",)

    residual_quantiles: Tensor
    is_fitted: Tensor

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        kernel_size: int = 25,
        ridge: float = 0.0,
        n_quantiles: int = len(QUANTILE_FAN_9),
        head: HeadKind | None = None,
    ) -> None:
        """Configure the wrapper and its (as yet unfitted) point model."""
        super().__init__(
            lookback, max_horizon, n_input_channels, n_target_channels, n_quantiles, head
        )
        # The point forecast the fan is centred on.
        self.point_model = DLinearOLS(
            lookback,
            max_horizon,
            n_input_channels,
            n_target_channels,
            kernel_size=kernel_size,
            ridge=ridge,
        )
        self.kernel_size = kernel_size
        self.ridge = ridge
        # Residual quantiles, `(H, C_out, Q)`, dimensionless.
        self.register_buffer(
            "residual_quantiles",
            torch.zeros(max_horizon, n_target_channels, n_quantiles, dtype=torch.float32),
        )
        # Fitted flag, as a buffer so it survives `load_state_dict`.
        self.register_buffer("is_fitted", torch.zeros((), dtype=torch.bool))

    def set_residual_quantiles(self, quantiles: FloatArray) -> None:
        """Install the fitted residual quantiles."""
        array = np.asarray(quantiles, dtype=np.float64)
        expected = (self.max_horizon, self.n_target_channels, self.n_quantiles)
        if array.shape != expected:
            raise ValueError(f"quantiles has shape {array.shape}, expected {expected}")
        if not np.all(np.isfinite(array)):
            raise ValueError("quantiles contains non-finite values")
        if np.any(np.diff(array, axis=-1) < 0.0):
            raise ValueError("residual quantiles must be non-decreasing along the fan axis")
        with torch.no_grad():
            self.residual_quantiles.copy_(torch.from_numpy(array).float())
            self.is_fitted.fill_(True)

    def _predict(self, x: Tensor) -> Tensor:
        """Forecast the point trajectory and translate the residual fan onto it."""
        if not bool(self.is_fitted):
            raise RuntimeError("EmpiricalResidualInterval has no residual quantiles")
        point: Tensor = self.point_model(x)
        return point[..., None] + self.residual_quantiles.to(dtype=point.dtype)

    @property
    def n_fitted_parameters(self) -> int:
        """Point-model coefficients plus one number per `(horizon, channel, level)`."""
        return self.point_model.n_fitted_parameters + int(self.residual_quantiles.numel())
