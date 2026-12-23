"""LSTM forecaster: recurrent encoder with a direct multi-horizon head."""

from typing import ClassVar

from torch import Tensor, nn

from dmf.models.base import BaseForecaster
from dmf.models.heads import HeadKind, clamp_log_variance
from dmf.train.registry import register_model

__all__ = ["LSTMForecaster"]


@register_model("lstm")
class LSTMForecaster(BaseForecaster):
    """Two-layer LSTM encoder with a linear direct multi-horizon head."""

    FIT_KIND = "sgd"
    SUPPORTED_HEADS: ClassVar[tuple[HeadKind, ...]] = ("point", "quantile", "gaussian")

    def __init__(
        self,
        lookback: int,
        max_horizon: int,
        n_input_channels: int,
        n_target_channels: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        n_quantiles: int = 0,
        head: HeadKind | None = None,
    ) -> None:
        """Configure the model."""
        super().__init__(
            lookback, max_horizon, n_input_channels, n_target_channels, n_quantiles, head
        )
        if num_layers < 1:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=n_input_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self._head_width = max_horizon * n_target_channels * self.n_output_params
        self.head = nn.Linear(hidden_size, self._head_width)

    def _predict(self, x: Tensor) -> Tensor:
        """Encode the lookback and project the final hidden state to the horizon."""
        _, (h_n, _) = self.lstm(x)
        out: Tensor = self.head(h_n[-1])
        # out: (B, H * C_out * K) -> (B, H, C_out[, K])
        if self.head_kind == "point":
            return out.view(x.shape[0], self.max_horizon, self.n_target_channels)
        fanned = out.view(
            x.shape[0], self.max_horizon, self.n_target_channels, self.n_output_params
        )
        return clamp_log_variance(fanned) if self.head_kind == "gaussian" else fanned
