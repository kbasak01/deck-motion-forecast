"""Multivariate least-squares AR(p), fitted per training split."""

import numpy as np
import torch
from torch import Tensor

from dmf.models.base import BaseForecaster
from dmf.train.registry import register_model
from dmf.typedefs import FloatArray

__all__ = ["ARForecaster", "lag_features"]


def lag_features(x: Tensor, order: int) -> Tensor:
    """Build the lag-major, most-recent-first design block of an AR(p) regression."""
    if x.ndim != 3:
        raise ValueError(f"x must have shape (B, L, C_in), got {tuple(x.shape)}")
    lookback = int(x.shape[1])
    if not 1 <= order <= lookback:
        raise ValueError(f"order must be in [1, {lookback}], got {order}")
    return x[:, lookback - order :, :].flip(dims=[1]).reshape(x.shape[0], order * int(x.shape[2]))


@register_model("ar")
class ARForecaster(BaseForecaster):
    """Least-squares multivariate autoregressive forecaster."""

    FIT_KIND = "closed_form"

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        order: int = 20,
        ridge: float = 0.0,
        n_input_used: int | None = None,
    ) -> None:
        """Configure the AR model."""
        super().__init__(lookback, max_horizon, n_input_channels, n_target_channels)
        if not 1 <= order <= lookback:
            raise ValueError(f"order must be in [1, lookback={lookback}], got {order}")
        if ridge < 0.0:
            raise ValueError(f"ridge must be non-negative, got {ridge}")
        used = n_input_channels if n_input_used is None else int(n_input_used)
        if not 1 <= used <= n_input_channels:
            raise ValueError(
                f"n_input_used must be in [1, n_input_channels={n_input_channels}], "
                f"got {n_input_used}"
            )
        self.order = order
        self.ridge = ridge
        self.n_input_used = used
        n_features = order * used
        n_outputs = max_horizon * n_target_channels
        self.register_buffer("weight", torch.zeros(n_features, n_outputs))
        self.register_buffer("bias", torch.zeros(n_outputs))
        self._fitted = False

    @property
    def n_fitted_parameters(self) -> int:
        """Coefficient count: `p * n_input_used * H * C_out` plus one intercept per output."""
        if not self._fitted:
            return 0
        return int(self.weight.numel() + self.bias.numel())

    def set_coefficients(self, weight: FloatArray, bias: FloatArray) -> None:
        """Install a solved coefficient matrix."""
        expected_w = (self.order * self.n_input_used, self.max_horizon * self.n_target_channels)
        w = np.asarray(weight, dtype=np.float64)
        b = np.asarray(bias, dtype=np.float64)
        if w.shape != expected_w:
            raise ValueError(f"weight has shape {w.shape}, expected {expected_w}")
        if b.shape != (expected_w[1],):
            raise ValueError(f"bias has shape {b.shape}, expected {(expected_w[1],)}")
        self.weight = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        self.bias = torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32))
        self._fitted = True

    def fit(self, x: FloatArray, y: FloatArray) -> None:
        """Solve for one coefficient matrix per horizon step by least squares."""
        from dmf.train.closed_form import LagMoments, solve_ar_coefficients

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 3 or y.ndim != 3:
            raise ValueError(
                f"x must be (N, L, C_in) and y (N, H, C_out), got {x.shape}, {y.shape}"
            )
        if x.shape[0] != y.shape[0]:
            raise ValueError(f"x has {x.shape[0]} windows but y has {y.shape[0]}")
        n_features = self.order * self.n_input_used
        if x.shape[0] < n_features + 1:
            raise ValueError(
                f"{x.shape[0]} windows is fewer than the {n_features + 1} free parameters per "
                f"horizon step at order {self.order}"
            )
        feats = lag_features(torch.from_numpy(x), self.order).numpy()
        targets = y.reshape(y.shape[0], -1)
        moments = LagMoments(
            n=int(x.shape[0]),
            sx=feats.sum(axis=0),
            sy=targets.sum(axis=0),
            syy=np.square(targets).sum(axis=0),
            gram=feats.T @ feats,
            cross=feats.T @ targets,
            max_order=self.order,
            n_input_channels=self.n_input_channels,
            max_horizon=self.max_horizon,
            n_target_channels=self.n_target_channels,
        )
        weight, bias, _ = solve_ar_coefficients(
            moments, order=self.order, ridge=self.ridge, n_input_used=self.n_input_used
        )
        self.set_coefficients(weight, bias)

    def _predict(self, x: Tensor) -> Tensor:
        """Apply the fitted coefficient matrices."""
        if not self._fitted:
            raise RuntimeError(
                "ARForecaster has no coefficients; call fit or dmf.train.closed_form.fit_ar first"
            )
        feats = lag_features(x[:, :, : self.n_input_used], self.order)
        flat = feats @ self.weight.to(dtype=x.dtype) + self.bias.to(dtype=x.dtype)
        return flat.view(x.shape[0], self.max_horizon, self.n_target_channels)
