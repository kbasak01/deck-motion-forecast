"""Which trained models are exported and benchmarked, and how one is rebuilt from disk."""

from dataclasses import dataclass
from pathlib import Path

import torch

from dmf.config import ExperimentConfig, ModelConfig, load_experiment
from dmf.data.windows import window_spec_from_config
from dmf.models.base import BaseForecaster
from dmf.train.experiment import _instantiate, resolve_checkpoint

__all__ = [
    "DEFAULT_CHECKPOINT_ROOT",
    "DEFAULT_ONNX_DIR",
    "DEFAULT_TARGETS",
    "ModelTarget",
    "load_target",
    "onnx_path_for",
    "target_by_key",
]

DEFAULT_CHECKPOINT_ROOT: Path = Path("artifacts/checkpoints")

DEFAULT_ONNX_DIR: Path = Path("artifacts/onnx")


@dataclass(frozen=True)
class ModelTarget:
    """One (trained model, regime, seed) triple to export and benchmark."""

    key: str
    experiment: Path
    label: str
    regime: str = "id"
    seed: int = 0


# The four graphs benchmarked by default: two point models and their quantile twins.
DEFAULT_TARGETS: tuple[ModelTarget, ...] = (
    ModelTarget(
        key="tcn",
        experiment=Path("configs/experiment/deep.yaml"),
        label="tcn",
    ),
    ModelTarget(
        key="lstm",
        experiment=Path("configs/experiment/deep.yaml"),
        label="lstm",
    ),
    ModelTarget(
        key="tcn_quantile",
        experiment=Path("configs/experiment/probabilistic.yaml"),
        label="tcn_quantile",
    ),
    ModelTarget(
        key="lstm_quantile",
        experiment=Path("configs/experiment/probabilistic.yaml"),
        label="lstm_quantile",
    ),
)


def target_by_key(key: str) -> ModelTarget:
    """Look up a default target by its key."""
    for target in DEFAULT_TARGETS:
        if target.key == key:
            return target
    raise KeyError(f"unknown target {key!r}; known targets are {[t.key for t in DEFAULT_TARGETS]}")


def onnx_path_for(target: ModelTarget, onnx_dir: Path = DEFAULT_ONNX_DIR) -> Path:
    """Return the path an exported target is written to."""
    return onnx_dir / f"{target.key}_{target.regime}_seed{target.seed}.onnx"


def _model_config(experiment: ExperimentConfig, label: str) -> ModelConfig:
    """Find one model config within an experiment by label."""
    for cfg in experiment.models:
        if cfg.label == label:
            return cfg
    raise KeyError(f"experiment {experiment.name!r} carries no model labelled {label!r}")


def load_target(
    target: ModelTarget,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
    checkpoint: Path | None = None,
) -> BaseForecaster:
    """Rebuild one trained model from its config and checkpoint."""
    experiment = load_experiment(target.experiment)
    if experiment.data.condition_on_sea_state:
        raise ValueError(f"{target.experiment} conditions on sea state")
    cfg = _model_config(experiment, target.label)
    spec = window_spec_from_config(experiment.data)
    n_in = len(experiment.data.input_channels)
    n_out = len(experiment.data.target_dofs)
    model = _instantiate(cfg, spec, n_in, n_out, target.seed, revin=experiment.data.revin)
    path = checkpoint or resolve_checkpoint(
        checkpoint_root / experiment.name / target.regime, cfg, target.seed
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
