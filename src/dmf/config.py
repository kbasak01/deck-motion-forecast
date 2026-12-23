"""Configuration dataclasses and YAML loading."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

__all__ = [
    "DataConfig",
    "ExperimentConfig",
    "ModelConfig",
    "ObservationMode",
    "SeaState",
    "SimConfig",
    "TrainConfig",
    "load_data",
    "load_experiment",
    "load_model",
    "load_sim",
    "load_yaml",
]

# `ideal`: clean motion. `imu`: noisy attitude and rates, heave integrated from acceleration.
ObservationMode = Literal["ideal", "imu"]

# Same names as `dmf.data.splits.REGIMES`, repeated to keep this module free of data imports.
_REGIME_NAMES: tuple[str, ...] = ("id", "unseen_seastate", "unseen_heading", "unseen_vessel")


def _check_revin_conditioning(revin: bool, condition_on_sea_state: bool, where: str) -> None:
    """RevIN would zero the constant sea-state indicator, so the two options exclude each other."""
    if revin and condition_on_sea_state:
        raise ValueError(f"{where}'revin' and 'condition_on_sea_state' cannot both be true")


@dataclass(frozen=True)
class SeaState:
    """A JONSWAP sea state: significant wave height, peak period, peak enhancement."""

    name: str
    hs_m: float
    tp_s: float
    gamma: float


@dataclass(frozen=True)
class SimConfig:
    """Corpus-generation settings for the wave and vessel-response simulator."""

    sea_states: tuple[SeaState, ...]
    headings_deg: tuple[float, ...]
    speeds_kn: tuple[float, ...]
    vessels: tuple[str, ...]
    seeds_per_cell: int
    duration_s: float
    spinup_s: float
    fs_hz: float
    n_components: int
    w_min_rad_s: float
    w_max_rad_s: float
    jitter_frequencies: bool
    seeds_per_cell_by_vessel: tuple[tuple[str, int], ...] = ()

    def seeds_for(self, vessel: str) -> int:
        """Return the number of realizations per grid cell for one vessel."""
        for name, count in self.seeds_per_cell_by_vessel:
            if name == vessel:
                return count
        return self.seeds_per_cell


@dataclass(frozen=True)
class DataConfig:
    """Windowing, channel selection, and observation settings for the learning task."""

    fs_hz: float
    lookback: int
    horizons: tuple[int, ...]
    target_dofs: tuple[str, ...]
    input_channels: tuple[str, ...]
    stride: int
    observation_mode: ObservationMode
    revin: bool
    condition_on_sea_state: bool = False

    def __post_init__(self) -> None:
        """Check that the two input options are compatible."""
        _check_revin_conditioning(self.revin, self.condition_on_sea_state, "")


@dataclass(frozen=True)
class ModelConfig:
    """Model selection and architecture hyperparameters."""

    name: str
    head: Literal["point", "quantile", "gaussian"]
    quantiles: tuple[float, ...]
    params: dict[str, Any]
    label: str = ""


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation settings for the training loop."""

    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    warmup_frac: float
    grad_clip: float
    patience: int
    amp_dtype: Literal["bf16", "fp16", "off"]
    num_workers: int


@dataclass(frozen=True)
class ExperimentConfig:
    """A complete, reproducible experiment specification."""

    name: str
    data: DataConfig
    models: tuple[ModelConfig, ...]
    train: TrainConfig
    seeds: tuple[int, ...]
    regimes: tuple[str, ...]


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a plain dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of a config file must be a mapping")
    return {str(key): value for key, value in raw.items()}


def load_sim(path: Path) -> SimConfig:
    """Load a corpus-generation config into a `SimConfig`."""
    raw = load_yaml(path)

    def _resolve(key: str) -> dict[str, Any]:
        """Return the mapping for `key`, following a file reference if given one."""
        if key not in raw:
            raise ValueError(f"{path}: missing required key {key!r}")
        entry = raw[key]
        if isinstance(entry, str):
            return load_yaml(path.parent / entry)
        if isinstance(entry, dict):
            return {str(k): v for k, v in entry.items()}
        raise ValueError(f"{path}: {key!r} must be a mapping or a path to one")

    sea_raw = _resolve("sea_states").get("sea_states")
    if not isinstance(sea_raw, list) or not sea_raw:
        raise ValueError(f"{path}: 'sea_states' must resolve to a non-empty list")
    sea_states = tuple(
        SeaState(
            name=str(entry["name"]),
            hs_m=float(entry["hs_m"]),
            tp_s=float(entry["tp_s"]),
            gamma=float(entry.get("gamma", 3.3)),
        )
        for entry in sea_raw
    )

    headings_raw = _resolve("headings")
    for key in ("headings_deg", "speeds_kn"):
        if key not in headings_raw:
            raise ValueError(f"{path}: heading config supplies no {key!r}")
    headings_deg = tuple(float(v) for v in headings_raw["headings_deg"])
    speeds_kn = tuple(float(v) for v in headings_raw["speeds_kn"])

    missing = {
        "vessels",
        "seeds_per_cell",
        "duration_s",
        "spinup_s",
        "fs_hz",
        "n_components",
        "w_min_rad_s",
        "w_max_rad_s",
        "jitter_frequencies",
    } - set(raw)
    if missing:
        raise ValueError(f"{path}: missing required keys {sorted(missing)}")

    overrides_raw = raw.get("seeds_per_cell_by_vessel", {}) or {}
    if not isinstance(overrides_raw, dict):
        raise ValueError(f"{path}: 'seeds_per_cell_by_vessel' must be a mapping")
    overrides = tuple((str(k), int(v)) for k, v in sorted(overrides_raw.items()))
    for name, count in ((("<default>"), int(raw["seeds_per_cell"])), *overrides):
        if count < 1:
            raise ValueError(f"{path}: seeds per cell for {name} must be >= 1, got {count}")

    return SimConfig(
        sea_states=sea_states,
        headings_deg=headings_deg,
        speeds_kn=speeds_kn,
        vessels=tuple(str(v) for v in raw["vessels"]),
        seeds_per_cell=int(raw["seeds_per_cell"]),
        duration_s=float(raw["duration_s"]),
        spinup_s=float(raw["spinup_s"]),
        fs_hz=float(raw["fs_hz"]),
        n_components=int(raw["n_components"]),
        w_min_rad_s=float(raw["w_min_rad_s"]),
        w_max_rad_s=float(raw["w_max_rad_s"]),
        jitter_frequencies=bool(raw["jitter_frequencies"]),
        seeds_per_cell_by_vessel=overrides,
    )


def load_data(path: Path) -> DataConfig:
    """Load a task-definition config into a `DataConfig`."""
    raw = load_yaml(path)
    missing = {
        "fs_hz",
        "lookback",
        "horizons",
        "target_dofs",
        "input_channels",
        "stride",
        "observation_mode",
        "revin",
        "condition_on_sea_state",
    } - set(raw)
    if missing:
        raise ValueError(f"{path}: missing required keys {sorted(missing)}")

    fs_hz = float(raw["fs_hz"])
    lookback = int(raw["lookback"])
    stride = int(raw["stride"])
    for name, value in (("fs_hz", fs_hz), ("lookback", lookback), ("stride", stride)):
        if value <= 0:
            raise ValueError(f"{path}: {name!r} must be positive, got {value}")

    horizons = tuple(int(h) for h in raw["horizons"])
    if not horizons:
        raise ValueError(f"{path}: 'horizons' must be non-empty")
    if horizons[0] <= 0:
        raise ValueError(f"{path}: horizons must be positive, got {horizons}")
    if any(b <= a for a, b in zip(horizons, horizons[1:], strict=False)):
        raise ValueError(f"{path}: horizons must be strictly ascending and unique, got {horizons}")

    mode = str(raw["observation_mode"])
    if mode not in ("ideal", "imu"):
        raise ValueError(f"{path}: 'observation_mode' must be 'ideal' or 'imu', got {mode!r}")

    target_dofs = tuple(str(c) for c in raw["target_dofs"])
    input_channels = tuple(str(c) for c in raw["input_channels"])
    if not target_dofs or not input_channels:
        raise ValueError(f"{path}: 'target_dofs' and 'input_channels' must be non-empty")
    if input_channels[: len(target_dofs)] != target_dofs:
        raise ValueError(
            f"{path}: 'target_dofs' must be a prefix of 'input_channels' (persistence slices the "
            "first C_out input channels)"
        )

    revin = bool(raw["revin"])
    condition_on_sea_state = bool(raw["condition_on_sea_state"])
    _check_revin_conditioning(revin, condition_on_sea_state, f"{path}: ")

    observation_mode: ObservationMode = "imu" if mode == "imu" else "ideal"
    return DataConfig(
        fs_hz=fs_hz,
        lookback=lookback,
        horizons=horizons,
        target_dofs=target_dofs,
        input_channels=input_channels,
        stride=stride,
        observation_mode=observation_mode,
        revin=revin,
        condition_on_sea_state=condition_on_sea_state,
    )


def load_model(path: Path) -> ModelConfig:
    """Load a model config into a `ModelConfig`."""
    raw = load_yaml(path)
    missing = {"name", "head", "quantiles", "params"} - set(raw)
    if missing:
        raise ValueError(f"{path}: missing required keys {sorted(missing)}")

    head = str(raw["head"])
    if head not in ("point", "quantile", "gaussian"):
        raise ValueError(f"{path}: 'head' must be point, quantile or gaussian, got {head!r}")
    quantiles = tuple(float(q) for q in (raw["quantiles"] or ()))
    if head == "quantile":
        if not quantiles:
            raise ValueError(f"{path}: a quantile head needs at least one quantile level")
        if any(not 0.0 < q < 1.0 for q in quantiles):
            raise ValueError(f"{path}: quantile levels must lie in (0, 1), got {list(quantiles)}")
        if any(b <= a for a, b in zip(quantiles, quantiles[1:], strict=False)):
            raise ValueError(f"{path}: quantile levels must be ascending, got {list(quantiles)}")
    elif quantiles:
        raise ValueError(f"{path}: a {head} head carries no quantile levels, got {list(quantiles)}")

    params_raw = raw["params"] or {}
    if not isinstance(params_raw, dict):
        raise ValueError(f"{path}: 'params' must be a mapping, got {type(params_raw).__name__}")

    name = str(raw["name"])
    head_typed: Literal["point", "quantile", "gaussian"] = (
        "quantile" if head == "quantile" else "gaussian" if head == "gaussian" else "point"
    )
    return ModelConfig(
        name=name,
        head=head_typed,
        quantiles=quantiles,
        params={str(k): v for k, v in params_raw.items()},
        label=str(raw.get("label") or name),
    )


def load_experiment(path: Path) -> ExperimentConfig:
    """Load an experiment YAML into a fully populated `ExperimentConfig`."""
    raw = load_yaml(path)
    missing = {"name", "data", "models", "train", "seeds", "regimes"} - set(raw)
    if missing:
        raise ValueError(f"{path}: missing required keys {sorted(missing)}")

    data_entry = raw["data"]
    if isinstance(data_entry, str):
        data = load_data(path.parent / data_entry)
    elif isinstance(data_entry, dict):
        raise ValueError(
            f"{path}: 'data' must be a path to a file under configs/data/, not an inline mapping"
        )
    else:
        raise ValueError(f"{path}: 'data' must be a path to a config file")

    models_raw = raw["models"]
    if not isinstance(models_raw, list) or not models_raw:
        raise ValueError(f"{path}: 'models' must be a non-empty list")
    models: list[ModelConfig] = []
    for entry in models_raw:
        if isinstance(entry, str):
            models.append(load_model(path.parent / entry))
        elif isinstance(entry, dict):
            models.append(
                ModelConfig(
                    name=str(entry["name"]),
                    head=entry.get("head", "point"),
                    quantiles=tuple(float(q) for q in (entry.get("quantiles") or ())),
                    params={str(k): v for k, v in (entry.get("params") or {}).items()},
                    label=str(entry.get("label") or entry["name"]),
                )
            )
        else:
            raise ValueError(f"{path}: each 'models' entry must be a path or a mapping")
    labels = [m.label for m in models]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate model labels {duplicates}")

    train_entry = raw["train"]
    if not isinstance(train_entry, dict):
        raise ValueError(f"{path}: 'train' must be an inline mapping")
    train_missing = {
        "epochs",
        "batch_size",
        "lr",
        "weight_decay",
        "warmup_frac",
        "grad_clip",
        "patience",
        "amp_dtype",
        "num_workers",
    } - set(train_entry)
    if train_missing:
        raise ValueError(f"{path}: 'train' is missing keys {sorted(train_missing)}")
    amp = str(train_entry["amp_dtype"])
    if amp not in ("bf16", "fp16", "off"):
        raise ValueError(f"{path}: 'amp_dtype' must be bf16, fp16 or off, got {amp!r}")
    amp_typed: Literal["bf16", "fp16", "off"] = (
        "bf16" if amp == "bf16" else "fp16" if amp == "fp16" else "off"
    )
    train = TrainConfig(
        epochs=int(train_entry["epochs"]),
        batch_size=int(train_entry["batch_size"]),
        lr=float(train_entry["lr"]),
        weight_decay=float(train_entry["weight_decay"]),
        warmup_frac=float(train_entry["warmup_frac"]),
        grad_clip=float(train_entry["grad_clip"]),
        patience=int(train_entry["patience"]),
        amp_dtype=amp_typed,
        num_workers=int(train_entry["num_workers"]),
    )
    if train.epochs < 1 or train.batch_size < 1:
        raise ValueError(f"{path}: 'epochs' and 'batch_size' must be positive")
    if not 0.0 <= train.warmup_frac < 1.0:
        raise ValueError(f"{path}: 'warmup_frac' must lie in [0, 1), got {train.warmup_frac}")

    seeds = tuple(int(s) for s in raw["seeds"])
    if len(seeds) < 3:
        raise ValueError(f"{path}: at least three training seeds are required, got {list(seeds)}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{path}: 'seeds' contains duplicates: {list(seeds)}")

    regimes = tuple(str(r) for r in raw["regimes"])
    if not regimes:
        raise ValueError(f"{path}: 'regimes' must be non-empty")
    unknown = [r for r in regimes if r not in _REGIME_NAMES]
    if unknown:
        raise ValueError(f"{path}: unknown regime(s) {unknown}; expected {list(_REGIME_NAMES)}")

    return ExperimentConfig(
        name=str(raw["name"]),
        data=data,
        models=tuple(models),
        train=train,
        seeds=seeds,
        regimes=regimes,
    )
