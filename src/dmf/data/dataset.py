"""Torch `Dataset` and `DataLoader` construction over the simulated corpus."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from dmf.config import DataConfig, ObservationMode
from dmf.data.channels import IMU_BY_IDEAL
from dmf.data.normalize import NormStats, build_norm_stats
from dmf.data.splits import RealizationKey, Split, load_manifest
from dmf.data.windows import WindowSpec, n_windows, window_start_indices
from dmf.sim.generate import RealizationSpec, realization_path
from dmf.sim.imu import IDEAL_COLUMNS
from dmf.typedefs import FloatArray, IntArray

__all__ = [
    "PARTITIONS",
    "SEA_STATE_CHANNEL_PREFIX",
    "DeckMotionDataset",
    "make_dataloader",
    "resolve_columns",
    "sea_state_channels",
]

# Prefix of the one-hot sea-state channel names, e.g. `ss_onehot_SS5`.
SEA_STATE_CHANNEL_PREFIX: str = "ss_onehot_"

# Valid partition names.
PARTITIONS: tuple[str, ...] = ("train", "val", "test")


def resolve_columns(names: tuple[str, ...], mode: ObservationMode) -> tuple[str, ...]:
    """Map logical channel names onto the corpus columns of one observation mode."""
    unknown = [n for n in names if n not in IDEAL_COLUMNS]
    if unknown:
        raise ValueError(f"unknown channel(s) {unknown}; corpus channels are {list(IDEAL_COLUMNS)}")
    if mode == "ideal":
        return tuple(names)
    return tuple(IMU_BY_IDEAL.get(n, n) for n in names)


def sea_state_channels(sea_states: tuple[str, ...]) -> tuple[str, ...]:
    """Name the one-hot sea-state indicator channels."""
    return tuple(f"{SEA_STATE_CHANNEL_PREFIX}{name}" for name in sea_states)


def _key_to_path(key: RealizationKey) -> Path:
    """Return the corpus-relative Parquet path of one realization key."""
    ss, heading, speed, vessel, seed = key
    return realization_path(
        RealizationSpec(seed=seed, sea_state=ss, heading_deg=heading, speed_kn=speed, vessel=vessel)
    )


class DeckMotionDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Windows drawn from one partition of one split."""

    def __init__(
        self,
        corpus_root: Path,
        split: Split,
        partition: str,
        cfg: DataConfig,
        window_spec: WindowSpec,
        stats: NormStats | None = None,
        *,
        origins: IntArray | Sequence[int] | None = None,
    ) -> None:
        """Build the dataset for one partition.

        `origins` restricts every realization to these forecast origins (last lookback sample).
        """
        if partition not in PARTITIONS:
            raise ValueError(f"unknown partition {partition!r}, expected one of {list(PARTITIONS)}")
        if partition != "train" and stats is None:
            raise ValueError(
                f"partition {partition!r} requires normalisation statistics fitted on the training "
                "split"
            )

        keys: frozenset[RealizationKey] = {
            "train": split.train_keys,
            "val": split.val_keys,
            "test": split.test_keys,
        }[partition]
        if not keys:
            raise ValueError(f"partition {partition!r} of regime {split.regime!r} is empty")

        self._corpus_root = corpus_root
        self._cfg = cfg
        self._spec = window_spec
        self._partition = partition
        self._regime = split.regime
        self._keys: tuple[RealizationKey, ...] = tuple(sorted(keys))
        self._motion_columns = resolve_columns(cfg.input_channels, cfg.observation_mode)
        self._target_columns = resolve_columns(cfg.target_dofs, cfg.observation_mode)
        self._target_index = [self._motion_columns.index(c) for c in self._target_columns]
        self._sea_states = self._corpus_sea_states() if cfg.condition_on_sea_state else ()
        self._sea_state_columns = sea_state_channels(self._sea_states)
        self._sea_state_onehot = self._build_onehot()

        self._data = self._load(corpus_root)
        self._n_samples = int(self._data.shape[1])
        self._per_realization = n_windows(self._n_samples, window_spec)
        if self._per_realization == 0:
            raise ValueError(
                f"realizations of {self._n_samples} samples yield no windows at "
                f"lookback {window_spec.lookback} + max horizon {window_spec.max_horizon}"
            )
        self._starts = window_start_indices(self._n_samples, window_spec)
        if origins is not None:
            self._starts = self._starts_of(origins)
            self._per_realization = int(self._starts.size)
        self._stats = stats if stats is not None else self._fit_stats()

    def _starts_of(self, origins: IntArray | Sequence[int]) -> IntArray:
        """Convert forecast origins to window starts; they must lie on the window grid."""
        starts = np.asarray(origins, dtype=np.int64) - self._spec.lookback + 1
        if starts.ndim != 1 or starts.size == 0 or not bool(np.all(np.diff(starts) > 0)):
            raise ValueError("origins must be a non-empty, strictly ascending 1-D sequence")
        off_grid = np.setdiff1d(starts, self._starts)
        if off_grid.size:
            raise ValueError(f"{off_grid.size} requested origins are not on the window grid")
        return starts

    def _corpus_sea_states(self) -> tuple[str, ...]:
        """Read the corpus sea-state vocabulary from the manifest."""
        manifest = load_manifest(self._corpus_root)
        labels = tuple(sorted({str(v) for v in manifest["ss"].tolist()}))
        if not labels:
            raise ValueError(f"corpus manifest at {self._corpus_root} carries no sea states")
        return labels

    def _build_onehot(self) -> npt.NDArray[np.float32]:
        """Build the per-realization one-hot sea-state indicator."""
        onehot = np.zeros((len(self._keys), len(self._sea_states)), dtype=np.float32)
        if not self._sea_states:
            return onehot
        index = {name: i for i, name in enumerate(self._sea_states)}
        for row, key in enumerate(self._keys):
            label = key[0]
            if label not in index:
                raise ValueError(
                    f"realization {key} has sea state {label!r}, which is absent from the "
                    f"corpus manifest vocabulary {list(self._sea_states)}"
                )
            onehot[row, index[label]] = 1.0
        return onehot

    def _load(self, corpus_root: Path) -> npt.NDArray[np.float32]:
        """Read the partition's realizations into one contiguous float32 array."""
        columns = list(self._motion_columns)
        blocks: list[npt.NDArray[np.float32]] = []
        n_samples = -1
        for key in self._keys:
            path = corpus_root / _key_to_path(key)
            if not path.exists():
                raise ValueError(f"realization {key} has no Parquet file at {path}")
            frame = pd.read_parquet(path, columns=columns)
            block = frame[columns].to_numpy(dtype=np.float32)
            if n_samples < 0:
                n_samples = block.shape[0]
            elif block.shape[0] != n_samples:
                raise ValueError(
                    f"realization {key} has {block.shape[0]} samples but the partition's first "
                    f"realization has {n_samples}"
                )
            blocks.append(block)
        return np.stack(blocks, axis=0)

    def _fit_stats(self) -> NormStats:
        """Fit per-channel scales over this (training) partition."""
        count = 0
        total = np.zeros(self._data.shape[2], dtype=np.float64)
        total_sq = np.zeros(self._data.shape[2], dtype=np.float64)
        for block in self._data:
            values = block.astype(np.float64)
            count += values.shape[0]
            total += values.sum(axis=0)
            total_sq += np.square(values).sum(axis=0)
        mean = total / count
        variance = np.maximum(total_sq / count - np.square(mean), 0.0)
        return build_norm_stats(
            scale=np.sqrt(variance),
            channels=self._motion_columns,
            fitted_on=f"{self._regime}/train",
            n_realizations=len(self._keys),
        )

    def __len__(self) -> int:
        """Return the number of windows in this partition."""
        return len(self._keys) * self._per_realization

    def describe_window(self, index: int) -> tuple[RealizationKey, int]:
        """Return the provenance of one window."""
        if not 0 <= index < len(self):
            raise IndexError(f"window index {index} out of range for {len(self)} windows")
        realization, offset = divmod(index, self._per_realization)
        return self._keys[realization], int(self._starts[offset])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        """Return one window as (normalised input, target in corpus units, window mean)."""
        if not 0 <= index < len(self):
            raise IndexError(f"window index {index} out of range for {len(self)} windows")
        realization, offset = divmod(index, self._per_realization)
        start = int(self._starts[offset])
        spec = self._spec
        block = self._data[realization]
        x_raw = block[start : start + spec.lookback, :].astype(np.float64)
        y_raw = block[start + spec.lookback : start + spec.total_length, :][:, self._target_index]
        mean = x_raw.mean(axis=0, keepdims=True)
        x = (x_raw - mean) / self._stats.scale[None, :]
        if self._sea_states:
            indicator = np.broadcast_to(
                self._sea_state_onehot[realization][None, :].astype(np.float64),
                (spec.lookback, len(self._sea_states)),
            )
            x = np.concatenate((x, indicator), axis=1)
        window_mean = mean[:, self._target_index]
        return (
            torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y_raw, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(window_mean, dtype=np.float32)),
        )

    @property
    def norm_stats(self) -> NormStats:
        """Normalisation statistics in use, for propagation to val and test sets."""
        return self._stats

    @property
    def partition(self) -> str:
        """Which partition this dataset holds: `"train"`, `"val"` or `"test"`."""
        return self._partition

    @property
    def regime(self) -> str:
        """The evaluation regime this partition was cut from."""
        return self._regime

    @property
    def realization_keys(self) -> tuple[RealizationKey, ...]:
        """Realization keys in this partition, in the sorted order the index follows."""
        return self._keys

    @property
    def window_spec(self) -> WindowSpec:
        """Window geometry this dataset was cut with."""
        return self._spec

    @property
    def target_columns(self) -> tuple[str, ...]:
        """Corpus column names of the target channels, after observation-mode resolution."""
        return self._target_columns

    @property
    def input_columns(self) -> tuple[str, ...]:
        """Model-facing input channel names, in tensor-column order."""
        return self._motion_columns + self._sea_state_columns

    @property
    def sea_states(self) -> tuple[str, ...]:
        """Corpus sea-state vocabulary the indicator is built over, in column order."""
        return self._sea_states

    @property
    def corpus_root(self) -> Path:
        """Dataset root the realizations were read from."""
        return self._corpus_root

    @property
    def windows_per_realization(self) -> int:
        """Windows cut from each realization, identical across the partition."""
        return self._per_realization

    @property
    def n_samples(self) -> int:
        """Samples per realization, uniform across the partition by construction."""
        return self._n_samples

    @property
    def training_series(self) -> FloatArray:
        """Concatenated samples of this partition, shape `(n_realizations * N, C_motion)`."""
        return self._data.reshape(-1, self._data.shape[2]).astype(np.float64)


def _worker_init(worker_id: int) -> None:
    """Seed a DataLoader worker deterministically from the loader's base seed."""
    info = torch.utils.data.get_worker_info()
    base = 0 if info is None else int(info.seed)
    np.random.seed((base + worker_id) % (2**32))


def make_dataloader(
    dataset: DeckMotionDataset,
    batch_size: int,
    *,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader[tuple[Tensor, Tensor, Tensor]]:
    """Wrap a dataset in a seeded DataLoader."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}")
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        generator=generator,
        worker_init_fn=_worker_init if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )
