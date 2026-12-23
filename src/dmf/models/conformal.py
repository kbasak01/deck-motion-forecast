"""Split-conformal calibration of an already-fitted interval head."""

from typing import ClassVar

import numpy as np
import torch
from torch import Tensor

from dmf.models.base import BaseForecaster, FitKind
from dmf.models.heads import HeadKind, PredictiveDistribution
from dmf.typedefs import FloatArray

__all__ = ["ConformalInterval"]

# Largest `|log(gamma)|` accepted on installation.
MAX_ABS_LOG_GAMMA: float = float(np.log(100.0))


class ConformalInterval(BaseForecaster):
    """A fitted interval head plus one conformal scale factor per `(horizon, channel)`."""

    # Solved from held-out scores, never trained.
    FIT_KIND: ClassVar[FitKind] = "closed_form"

    # The wrapper keeps the head kind of its base.
    SUPPORTED_HEADS: ClassVar[tuple[HeadKind, ...]] = ("quantile", "gaussian")

    gamma: Tensor
    is_calibrated: Tensor

    def __init__(
        self,
        base: BaseForecaster,
    ) -> None:
        """Wrap an already-fitted interval head."""
        if base.head_kind == "point":
            raise ValueError(
                "ConformalInterval needs an interval to calibrate and the base model has "
                f"head_kind={base.head_kind!r}"
            )
        super().__init__(
            base.lookback,
            base.max_horizon,
            base.n_input_channels,
            base.n_target_channels,
            len(base.quantile_levels),
            base.head_kind,
        )
        self.base = base
        # Conformal scale, `(H, C_out)`, dimensionless.
        self.register_buffer(
            "gamma",
            torch.ones(base.max_horizon, base.n_target_channels, dtype=torch.float32),
        )
        # Calibrated flag, as a buffer so it survives `load_state_dict`.
        self.register_buffer("is_calibrated", torch.zeros((), dtype=torch.bool))

    def set_gamma(self, gamma: FloatArray) -> None:
        """Install the fitted conformal scale factors."""
        array = np.asarray(gamma, dtype=np.float64)
        expected = (self.max_horizon, self.n_target_channels)
        if array.shape != expected:
            raise ValueError(f"gamma has shape {array.shape}, expected {expected}")
        if not np.all(np.isfinite(array)):
            raise ValueError("gamma contains non-finite values")
        if np.any(array <= 0.0):
            raise ValueError("gamma must be strictly positive")
        excess = float(np.max(np.abs(np.log(array))))
        if excess > MAX_ABS_LOG_GAMMA:
            raise ValueError(
                f"gamma reaches a factor of {float(np.exp(excess)):.1f} from 1, beyond the "
                f"{float(np.exp(MAX_ABS_LOG_GAMMA)):.0f}x bound"
            )
        with torch.no_grad():
            self.gamma.copy_(torch.from_numpy(array).float())
            self.is_calibrated.fill_(True)

    def _predict(self, x: Tensor) -> Tensor:
        """Scale the base head's predictive distribution about its own point forecast."""
        if not bool(self.is_calibrated):
            raise RuntimeError("ConformalInterval has no conformal scale")
        raw: Tensor = self.base(x)
        scale = self.gamma.to(dtype=raw.dtype)[None, :, :, None]
        if self.head_kind == "gaussian":
            # (mean, log_var): scaling deviations from the mean by gamma is sigma -> gamma * sigma,
            # i.e. log_var -> log_var + 2 log gamma.
            mean = raw[..., :1]
            log_var = raw[..., 1:] + 2.0 * torch.log(scale)
            return torch.cat((mean, log_var), dim=-1)
        # Quantile: sort first, so that the 0.5 member really is the median and gamma multiplies
        # deviations from it.
        fan = PredictiveDistribution(raw, "quantile", self.base.quantile_levels).raw
        median = fan[..., self.median_index : self.median_index + 1]
        return median + scale * (fan - median)

    @property
    def median_index(self) -> int:
        """Index of the 0.5 level in the base's fan."""
        levels = self.base.quantile_levels
        for index, level in enumerate(levels):
            if abs(level - 0.5) <= 1e-9:
                return index
        raise ValueError(
            f"the base fan {levels} carries no 0.5 level, so it has no median to scale about"
        )

    def predict(self, x: Tensor) -> PredictiveDistribution:
        """Return the calibrated predictive distribution."""
        return PredictiveDistribution(self(x), self.head_kind, self.base.quantile_levels)

    @property
    def n_fitted_parameters(self) -> int:
        """Parameters of the base plus the installed scale factors."""
        return int(self.base.n_fitted_parameters + self.gamma.numel())
