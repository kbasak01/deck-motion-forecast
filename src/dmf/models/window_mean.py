"""The window-mean forecast: the `tau -> 0+` limit of damped persistence."""

from typing import ClassVar

import numpy as np

from dmf.models.base import FitKind
from dmf.models.persistence import TAU_WINDOW_MEAN, DampedPersistence
from dmf.train.registry import register_model

__all__ = ["WindowMean"]


@register_model("window_mean")
class WindowMean(DampedPersistence):
    """Forecast the per-window mean at every horizon step."""

    FIT_KIND: ClassVar[FitKind] = "none"  # type: ignore[assignment]

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
    ) -> None:
        """Configure the model at the `tau -> 0+` limit."""
        super().__init__(
            lookback,
            max_horizon,
            n_input_channels,
            n_target_channels,
            tau_samples=np.full(n_target_channels, TAU_WINDOW_MEAN, dtype=np.float64),
        )

    @property
    def n_fitted_parameters(self) -> int:
        """Zero: the decay constant is a defining limit, not a value fitted on train."""
        return 0
