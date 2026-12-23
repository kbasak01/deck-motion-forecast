"""Output heads and the predictive distribution they define."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn

if TYPE_CHECKING:  # pragma: no cover - import cycle: base.py imports this module
    from dmf.models.base import BaseForecaster

__all__ = [
    "LOG_VAR_MAX",
    "LOG_VAR_MIN",
    "QUANTILE_FAN_9",
    "HeadKind",
    "PredictiveDistribution",
    "clamp_log_variance",
    "n_output_params",
    "point_view",
    "quantile_fan",
    "sort_quantiles",
]

HeadKind = Literal["point", "quantile", "gaussian"]

# Nine levels from 0.05 to 0.95 in steps of 0.1125.
QUANTILE_FAN_9: tuple[float, ...] = (
    0.05,
    0.1625,
    0.275,
    0.3875,
    0.5,
    0.6125,
    0.725,
    0.8375,
    0.95,
)

# Clamp on a Gaussian head's log-variance in normalised units: sigma in [9.1e-4, 1.1e3]. Without
# it the exp(-log_var) factor of the NLL can diverge.
LOG_VAR_MIN: float = -14.0
LOG_VAR_MAX: float = 14.0

# Absolute tolerance for matching a requested quantile level against the fan a model was built with.
_LEVEL_TOL: float = 1e-9


def quantile_fan(n_quantiles: int) -> tuple[float, ...]:
    """Return evenly spaced quantile levels from 0.05 to 0.95."""
    if n_quantiles < 2:
        raise ValueError(f"a quantile fan needs at least 2 levels, got {n_quantiles}")
    if n_quantiles == len(QUANTILE_FAN_9):
        return QUANTILE_FAN_9
    lo, hi = QUANTILE_FAN_9[0], QUANTILE_FAN_9[-1]
    step = (hi - lo) / (n_quantiles - 1)
    return tuple(lo + i * step for i in range(n_quantiles - 1)) + (hi,)


def clamp_log_variance(fanned: Tensor) -> Tensor:
    """Clamp the log-variance component of a Gaussian head's output."""
    if fanned.ndim != 4 or int(fanned.shape[-1]) != 2:
        raise ValueError(f"expected a (B, H, C, 2) gaussian output, got {tuple(fanned.shape)}")
    return torch.stack((fanned[..., 0], fanned[..., 1].clamp(LOG_VAR_MIN, LOG_VAR_MAX)), dim=-1)


def n_output_params(head: HeadKind, quantiles: tuple[float, ...] = ()) -> int:
    """Return the trailing fan width `K` a head projects to, per (horizon, channel)."""
    if head == "point":
        if quantiles:
            raise ValueError(f"a point head carries no quantile levels, got {list(quantiles)}")
        return 1
    if head == "gaussian":
        if quantiles:
            raise ValueError(f"a gaussian head carries no quantile levels, got {list(quantiles)}")
        return 2
    if head == "quantile":
        if len(quantiles) < 2:
            raise ValueError(f"a quantile head needs at least 2 levels, got {list(quantiles)}")
        if any(not 0.0 < q < 1.0 for q in quantiles):
            raise ValueError(f"quantile levels must lie in (0, 1), got {list(quantiles)}")
        if any(b <= a for a, b in zip(quantiles, quantiles[1:], strict=False)):
            raise ValueError(f"quantile levels must be strictly ascending, got {list(quantiles)}")
        return len(quantiles)
    raise ValueError(f"unknown head kind {head!r}; expected point, quantile or gaussian")


def sort_quantiles(y: Tensor) -> Tensor:
    """Sort a quantile fan ascending along the quantile axis."""
    if y.ndim != 4:
        raise ValueError(f"y must have shape (B, H, C, Q), got {tuple(y.shape)}")
    return torch.sort(y, dim=-1).values


@dataclass(frozen=True)
class PredictiveDistribution:
    """A model's raw output, plus what kind of distribution it is."""

    raw: Tensor
    head: HeadKind
    quantiles: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Validate the rank against the head kind and sort a quantile fan."""
        width = n_output_params(self.head, self.quantiles)
        if self.head == "point":
            if self.raw.ndim != 3:
                raise ValueError(
                    f"a point head's output must be (B, H, C), got {tuple(self.raw.shape)}"
                )
            return
        if self.raw.ndim != 4:
            raise ValueError(
                f"a {self.head} head's output must be rank 4, got {tuple(self.raw.shape)}"
            )
        if int(self.raw.shape[-1]) != width:
            raise ValueError(
                f"a {self.head} head's output must have {width} on its trailing axis, got "
                f"{tuple(self.raw.shape)}"
            )
        if self.head == "quantile":
            object.__setattr__(self, "raw", sort_quantiles(self.raw))

    def point(self) -> Tensor:
        """Return the point forecast this distribution reports."""
        if self.head == "point":
            return self.raw
        if self.head == "gaussian":
            return self.raw[..., 0]
        return self.raw[..., self._level_index(0.5)]

    def quantiles_at(self, levels: tuple[float, ...]) -> Tensor:
        """Return the predictive quantiles at the requested levels."""
        if not levels:
            raise ValueError("levels is empty; there is nothing to return")
        if any(not 0.0 < q < 1.0 for q in levels):
            raise ValueError(f"quantile levels must lie in (0, 1), got {list(levels)}")
        if self.head == "point":
            raise ValueError("a point forecast has no quantiles")
        if self.head == "quantile":
            index = [self._level_index(q) for q in levels]
            return self.raw[..., index]
        mean, sigma = self.gaussian_params()
        # ndtri is the inverse normal CDF: z(0.95) = 1.6449, so the outermost pair of a gaussian
        # head's 90 percent interval is mean +- 1.6449 sigma.
        z: Tensor = torch.special.ndtri(torch.tensor(levels, dtype=mean.dtype, device=mean.device))
        return mean[..., None] + z * sigma[..., None]

    def interval(self, alpha: float) -> tuple[Tensor, Tensor]:
        """Return the central `1 - alpha` prediction interval."""
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        pair = self.quantiles_at((alpha / 2.0, 1.0 - alpha / 2.0))
        return pair[..., 0], pair[..., 1]

    def gaussian_params(self) -> tuple[Tensor, Tensor]:
        """Return the Gaussian mean and standard deviation."""
        if self.head != "gaussian":
            raise ValueError(
                f"gaussian_params() is defined for the gaussian head only, not {self.head!r}"
            )
        return self.raw[..., 0], torch.exp(0.5 * self.raw[..., 1])

    def affine(self, scale: Tensor, offset: Tensor) -> "PredictiveDistribution":
        """Map the distribution through `y -> y * scale + offset`."""
        if bool(torch.any(scale <= 0)):
            raise ValueError(
                "scale must be strictly positive: a non-positive scale reverses a quantile "
                "fan and swaps every interval's endpoints without changing its shape"
            )
        if self.head == "point":
            return PredictiveDistribution(self.raw * scale + offset, self.head, self.quantiles)
        if self.head == "quantile":
            fanned = self.raw * scale[..., None] + offset[..., None]
            return PredictiveDistribution(fanned, self.head, self.quantiles)
        mean = self.raw[..., 0] * scale + offset
        log_var = self.raw[..., 1] + 2.0 * torch.log(scale)
        return PredictiveDistribution(
            torch.stack((mean, torch.broadcast_to(log_var, mean.shape)), dim=-1),
            self.head,
            self.quantiles,
        )

    def _level_index(self, level: float) -> int:
        """Return the fan index of `level`."""
        for i, q in enumerate(self.quantiles):
            if abs(q - level) <= _LEVEL_TOL:
                return i
        raise ValueError(f"level {level} is not in the fan {list(self.quantiles)}")


class _PointView(nn.Module):
    """A probabilistic model, seen as the point forecaster of `point`."""

    def __init__(self, model: "BaseForecaster") -> None:
        """Wrap one model."""
        super().__init__()
        self.model = model
        self.head_kind: HeadKind = model.head_kind
        self.quantile_levels: tuple[float, ...] = model.quantile_levels

    def forward(self, x: Tensor) -> Tensor:
        """Forecast, reducing the predictive distribution to its point forecast."""
        return PredictiveDistribution(self.model(x), self.head_kind, self.quantile_levels).point()


def point_view(model: "BaseForecaster") -> nn.Module:
    """View a probabilistic model as a rank-3 point forecaster."""
    return _PointView(model)
