"""Model registry."""

import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING

from dmf.config import ModelConfig
from dmf.data.windows import WindowSpec

if TYPE_CHECKING:  # pragma: no cover - import cycle: models import this module to register
    from dmf.models.base import BaseForecaster

__all__ = ["MODEL_REGISTRY", "build_model", "register_model"]

MODEL_REGISTRY: dict[str, "type[BaseForecaster]"] = {}


def register_model(name: str) -> "Callable[[type[BaseForecaster]], type[BaseForecaster]]":
    """Return a decorator that registers a model class under `name`."""

    def decorator(cls: "type[BaseForecaster]") -> "type[BaseForecaster]":
        if name in MODEL_REGISTRY:
            raise ValueError(
                f"model {name!r} is already registered to "
                f"{MODEL_REGISTRY[name].__module__}.{MODEL_REGISTRY[name].__qualname__}"
            )
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def build_model(
    cfg: ModelConfig,
    window_spec: WindowSpec,
    n_input_channels: int,
    n_target_channels: int,
    *,
    revin: bool = False,
) -> "BaseForecaster":
    """Instantiate the model named by a config."""
    import dmf.models  # noqa: F401  (import side effect populates MODEL_REGISTRY)

    # Deferred: the model modules import this one to register themselves.
    from dmf.models.base import revin_applies
    from dmf.models.heads import quantile_fan

    if cfg.name not in MODEL_REGISTRY:
        raise KeyError(
            f"unknown model {cfg.name!r}; registered models are {sorted(MODEL_REGISTRY)}"
        )
    cls = MODEL_REGISTRY[cfg.name]

    kwargs: dict[str, object] = dict(cfg.params)
    if cfg.head != "point":
        kwargs["head"] = cfg.head
    if cfg.head == "quantile":
        kwargs["n_quantiles"] = len(cfg.quantiles)
        # Models take a fan width and derive the levels, so the configured levels must match them.
        expected = quantile_fan(len(cfg.quantiles))
        if any(abs(a - b) > 1e-9 for a, b in zip(cfg.quantiles, expected, strict=True)):
            raise ValueError(
                f"model {cfg.label or cfg.name!r} declares quantile levels {list(cfg.quantiles)}, "
                f"but a model of fan width {len(cfg.quantiles)} reports {list(expected)}"
            )

    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    unknown = sorted(set(kwargs) - accepted)
    if unknown:
        raise TypeError(f"model {cfg.name!r} ({cls.__qualname__}) does not accept {unknown}")
    model = cls(
        lookback=window_spec.lookback,
        max_horizon=window_spec.max_horizon,
        n_input_channels=n_input_channels,
        n_target_channels=n_target_channels,
        **kwargs,  # type: ignore[arg-type]
    )
    if revin and revin_applies(cls):
        model.enable_revin()
    return model
