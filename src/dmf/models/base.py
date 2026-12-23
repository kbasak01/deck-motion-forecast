"""The shared forecasting interface."""

from typing import ClassVar, Literal, Protocol, runtime_checkable

import torch
from torch import Tensor, nn

from dmf.data.normalize import RevIN
from dmf.models.heads import HeadKind, n_output_params, quantile_fan

__all__ = [
    "REVIN_EPS",
    "BaseForecaster",
    "FitKind",
    "ForecastModel",
    "QuantileForecastModel",
    "revin_applies",
]

# Numerical floor added to RevIN's per-window standard deviation, dimensionless.
REVIN_EPS: float = 1e-5

# How a model acquires its parameters.
FitKind = Literal["none", "closed_form", "sgd"]


def revin_applies(model_cls: "type[BaseForecaster]") -> bool:
    """Report whether RevIN may be attached to a model class."""
    return model_cls.FIT_KIND == "sgd"


@runtime_checkable
class ForecastModel(Protocol):
    """Protocol for a direct multi-horizon point forecaster."""

    def forward(self, x: Tensor) -> Tensor:
        """Forecast all horizon steps in one pass."""
        ...


@runtime_checkable
class QuantileForecastModel(Protocol):
    """Protocol for a direct multi-horizon quantile forecaster."""

    def forward(self, x: Tensor) -> Tensor:
        """Forecast a quantile fan for all horizon steps in one pass."""
        ...


class BaseForecaster(nn.Module):
    """Common base for the learned forecasters."""

    FIT_KIND: ClassVar[FitKind] = "sgd"

    # Head kinds this class can actually emit.
    SUPPORTED_HEADS: ClassVar[tuple[HeadKind, ...]] = ("point",)

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        n_quantiles: int = 0,
        head: HeadKind | None = None,
    ) -> None:
        """Record the shape contract for this instance."""
        super().__init__()
        for name, value in (
            ("lookback", lookback),
            ("max_horizon", max_horizon),
            ("n_input_channels", n_input_channels),
            ("n_target_channels", n_target_channels),
        ):
            if value < 1:
                raise ValueError(f"{name} must be positive, got {value}")
        if n_quantiles < 0:
            raise ValueError(f"n_quantiles must be non-negative, got {n_quantiles}")
        if n_target_channels > n_input_channels:
            raise ValueError(
                f"n_target_channels ({n_target_channels}) exceeds n_input_channels "
                f"({n_input_channels})"
            )
        resolved: HeadKind = head if head is not None else ("quantile" if n_quantiles else "point")
        if resolved not in self.SUPPORTED_HEADS:
            raise ValueError(f"{type(self).__name__} cannot carry a {resolved!r} head")
        if (resolved == "quantile") != (n_quantiles > 0):
            raise ValueError(
                f"head={resolved!r} and n_quantiles={n_quantiles} disagree: n_quantiles is "
                "positive if and only if the head is 'quantile'"
            )
        self.lookback = lookback
        self.max_horizon = max_horizon
        self.n_input_channels = n_input_channels
        self.n_target_channels = n_target_channels
        self.n_quantiles = n_quantiles
        # Not `head`: some subclasses use that name for their final projection.
        self.head_kind: HeadKind = resolved
        # Fan levels, empty unless the head is `quantile`.
        self.quantile_levels: tuple[float, ...] = (
            quantile_fan(n_quantiles) if resolved == "quantile" else ()
        )
        # Trailing output width `K`: 1, `Q` or 2.
        self.n_output_params = n_output_params(resolved, self.quantile_levels)
        # The reversible instance-normalisation layer, or None.
        self.revin: RevIN | None = None

    def forward(self, x: Tensor) -> Tensor:
        """Forecast all horizon steps in one pass, with RevIN around it if enabled."""
        if self.revin is None:
            return self._predict(x)
        return self._revin_inverse(self._predict(self.revin(x)))

    def _predict(self, x: Tensor) -> Tensor:
        """Forecast all horizon steps in one pass."""
        raise NotImplementedError

    def enable_revin(self, *, eps: float = REVIN_EPS, affine: bool = True) -> None:
        """Attach a `RevIN` layer to this model's forward pass."""
        if self.revin is not None:
            raise ValueError(f"{type(self).__name__} already has RevIN enabled")
        if not revin_applies(type(self)):
            raise ValueError(f"{type(self).__name__} declares FIT_KIND={self.FIT_KIND!r}")
        self.revin = RevIN(self.n_input_channels, eps=eps, affine=affine)

    def _revin_inverse(self, y: Tensor) -> Tensor:
        """Undo the RevIN normalisation of the current forward pass on a model output."""
        revin = self.revin
        if revin is None:  # pragma: no cover - unreachable from forward
            raise RuntimeError("_revin_inverse called with RevIN disabled")
        mean, std = revin._mean, revin._std
        if mean is None or std is None:
            raise RuntimeError("_revin_inverse called before the RevIN forward pass")
        n_out = self.n_target_channels
        mean, std = mean[..., :n_out], std[..., :n_out]
        weight: Tensor | float = revin.weight[:n_out] if revin.affine else 1.0
        bias: Tensor | float = revin.bias[:n_out] if revin.affine else 0.0
        if self.head_kind == "point":
            return (y - bias) / weight * std + mean
        if self.head_kind == "quantile":
            fan_weight = weight[:, None] if isinstance(weight, Tensor) else weight
            fan_bias = bias[:, None] if isinstance(bias, Tensor) else bias
            return (y - fan_bias) / fan_weight * std[..., None] + mean[..., None]
        # Gaussian: the mean gets the full affine map, the log-variance only its scale.
        location = (y[..., 0] - bias) / weight * std + mean
        log_scale = torch.log(std) - (
            torch.log(torch.abs(weight)) if isinstance(weight, Tensor) else 0.0
        )
        return torch.stack((location, y[..., 1] + 2.0 * log_scale), dim=-1)

    def output_shape(self, batch_size: int) -> tuple[int, ...]:
        """Return the expected output shape for a given batch size."""
        if self.head_kind == "point":
            return (batch_size, self.max_horizon, self.n_target_channels)
        return (batch_size, self.max_horizon, self.n_target_channels, self.n_output_params)

    @property
    def n_fitted_parameters(self) -> int:
        """Number of values fitted from data, for the parameter-count column."""
        return sum(int(p.numel()) for p in self.parameters())
