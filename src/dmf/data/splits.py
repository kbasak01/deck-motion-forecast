"""Train/validation/test splits by whole realization (simulation seed), never by window."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from dmf.data.windows import WindowSpec, window_start_indices
from dmf.sim.generate import MANIFEST_NAME

__all__ = [
    "HELDOUT_HEADING_DEG",
    "HELDOUT_SEA_STATE",
    "HELDOUT_VESSEL",
    "PRIMARY_VESSEL",
    "REGIMES",
    "RealizationKey",
    "Regime",
    "Split",
    "TEST_SEED_FRAC",
    "assert_no_shared_time_index",
    "assert_seed_disjoint",
    "build_split",
    "load_manifest",
    "realization_key",
]

Regime = Literal["id", "unseen_seastate", "unseen_heading", "unseen_vessel"]

REGIMES: tuple[Regime, ...] = ("id", "unseen_seastate", "unseen_heading", "unseen_vessel")

# One realization, identified by its grid coordinates, ordered `(sea_state, heading_deg, speed_kn,
# vessel, seed_ordinal)`.
type RealizationKey = tuple[str, float, float, str, int]

# The hull every regime except `unseen_vessel` is confined to.
PRIMARY_VESSEL: str = "frigate"

# The hull held out by `unseen_vessel`.
HELDOUT_VESSEL: str = "s175"

# The sea state held out by `unseen_seastate`: the roughest in the corpus.
HELDOUT_SEA_STATE: str = "SS6"

# The heading held out by `unseen_heading`: beam seas, where roll is largest and pitch smallest.
HELDOUT_HEADING_DEG: float = 90.0

# Fraction of the distinct seed ordinals that `id` holds out for test, taken from the top of the
# ordinal range.
TEST_SEED_FRAC: float = 0.2

# Manifest columns a split is built from.
REQUIRED_COLUMNS: tuple[str, ...] = ("ss", "heading", "speed", "vessel", "seed")


def realization_key(ss: Any, heading: Any, speed: Any, vessel: Any, seed: Any) -> RealizationKey:
    """Build the canonical key for one realization."""
    return (str(ss), float(heading), float(speed), str(vessel), int(seed))


@dataclass(frozen=True)
class Split:
    """A concrete train/validation/test partition of the corpus at realization level."""

    regime: Regime
    train_keys: frozenset[tuple[str, float, float, str, int]]
    val_keys: frozenset[tuple[str, float, float, str, int]]
    test_keys: frozenset[tuple[str, float, float, str, int]]


def load_manifest(corpus_root: Path) -> pd.DataFrame:
    """Read the corpus manifest."""
    path = corpus_root / MANIFEST_NAME
    if not path.exists():
        raise FileNotFoundError(f"no corpus manifest at {path}")
    return pd.read_parquet(path)


def _keys(frame: pd.DataFrame) -> frozenset[RealizationKey]:
    """Convert manifest rows into canonical realization keys."""
    return frozenset(
        realization_key(*row)
        for row in zip(
            frame["ss"].tolist(),
            frame["heading"].tolist(),
            frame["speed"].tolist(),
            frame["vessel"].tolist(),
            frame["seed"].tolist(),
            strict=True,
        )
    )


def _top_ordinals(ordinals: frozenset[int], frac: float) -> frozenset[int]:
    """Take the highest `ceil(frac * n)` distinct seed ordinals."""
    n_hold = math.ceil(frac * len(ordinals))
    return frozenset(sorted(ordinals)[len(ordinals) - n_hold :]) if n_hold else frozenset()


def build_split(meta: pd.DataFrame, regime: Regime, val_frac: float = 0.15) -> Split:
    """Build the seed-disjoint split for one evaluation regime."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}, expected one of {list(REGIMES)}")
    missing = [c for c in REQUIRED_COLUMNS if c not in meta.columns]
    if missing:
        raise ValueError(f"meta is missing required column(s) {missing}")
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must lie in (0, 1), got {val_frac}")

    primary = meta[meta["vessel"] == PRIMARY_VESSEL]
    if regime == "id":
        ordinals = frozenset(int(s) for s in primary["seed"].tolist())
        test_ordinals = _top_ordinals(ordinals, TEST_SEED_FRAC)
        is_test = primary["seed"].isin(sorted(test_ordinals))
        test_rows = primary[is_test]
        dev_rows = primary[~is_test]
    elif regime == "unseen_seastate":
        is_test = primary["ss"] == HELDOUT_SEA_STATE
        test_rows = primary[is_test]
        dev_rows = primary[~is_test]
    elif regime == "unseen_heading":
        is_test = primary["heading"].astype(float) == HELDOUT_HEADING_DEG
        test_rows = primary[is_test]
        dev_rows = primary[~is_test]
    else:  # unseen_vessel
        test_rows = meta[meta["vessel"] == HELDOUT_VESSEL]
        dev_rows = primary

    test_keys = _keys(test_rows)
    if not test_keys:
        raise ValueError(
            f"regime {regime!r} selected no test realizations from a corpus of "
            f"{len(meta)} rows: the held-out axis value is absent"
        )

    dev_ordinals = frozenset(int(s) for s in dev_rows["seed"].tolist())
    val_ordinals = _top_ordinals(dev_ordinals, val_frac)
    is_val = dev_rows["seed"].isin(sorted(val_ordinals))
    val_keys = _keys(dev_rows[is_val])
    train_keys = _keys(dev_rows[~is_val])

    for name, keys in (("train", train_keys), ("val", val_keys), ("test", test_keys)):
        if not keys:
            raise ValueError(
                f"regime {regime!r} produced an empty {name} partition "
                f"(val_frac={val_frac}, {len(meta)} realizations in meta)"
            )
    return Split(regime=regime, train_keys=train_keys, val_keys=val_keys, test_keys=test_keys)


def _heldout_axis(regime: Regime) -> tuple[int, object] | None:
    """Return the key element and value that a regime holds out, if any."""
    if regime == "unseen_seastate":
        return (0, HELDOUT_SEA_STATE)
    if regime == "unseen_heading":
        return (1, HELDOUT_HEADING_DEG)
    if regime == "unseen_vessel":
        return (3, HELDOUT_VESSEL)
    return None


def assert_seed_disjoint(split: Split) -> None:
    """Assert that the three partitions of a split share no realization."""
    parts: dict[str, frozenset[RealizationKey]] = {
        "train": split.train_keys,
        "val": split.val_keys,
        "test": split.test_keys,
    }
    names = list(parts)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            shared = parts[left] & parts[right]
            assert not shared, (
                f"regime {split.regime!r}: {len(shared)} realization(s) appear in both "
                f"{left} and {right}, e.g. {sorted(shared)[:3]}"
            )

    axis = _heldout_axis(split.regime)
    if axis is not None:
        index, value = axis
        for name in ("train", "val"):
            offenders = {k for k in parts[name] if k[index] == value}
            assert not offenders, (
                f"regime {split.regime!r}: held-out axis value {value!r} appears in "
                f"{len(offenders)} {name} realization(s), e.g. {sorted(offenders)[:3]}"
            )

    ordinals = {name: {k[4] for k in keys} for name, keys in parts.items()}
    assert not (ordinals["train"] & ordinals["val"]), (
        f"regime {split.regime!r}: seed ordinals {sorted(ordinals['train'] & ordinals['val'])} "
        f"appear in both train and val"
    )
    if split.regime == "id":
        for i, left in enumerate(names):
            for right in names[i + 1 :]:
                shared_ord = ordinals[left] & ordinals[right]
                assert not shared_ord, (
                    f"regime 'id' splits on the seed ordinal, but ordinals "
                    f"{sorted(shared_ord)} appear in both {left} and {right}"
                )


def assert_no_shared_time_index(
    split: Split,
    n_samples_per_realization: int,
    lookback: int,
    max_horizon: int,
    stride: int,
) -> None:
    """Assert that no sample index is reachable from both a train and a test window."""
    spec = WindowSpec(lookback=lookback, horizons=(max_horizon,), stride=stride)
    starts = window_start_indices(n_samples_per_realization, spec)
    if starts.size == 0:
        covered: tuple[int, int] | None = None
    else:
        covered = (int(starts[0]), int(starts[-1]) + spec.total_length - 1)
    guard = lookback + max_horizon

    parts: dict[str, frozenset[RealizationKey]] = {
        "train": split.train_keys,
        "val": split.val_keys,
        "test": split.test_keys,
    }
    names = list(parts)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            for key in sorted(parts[left] & parts[right]):
                assert covered is not None, (
                    f"realization {key} is in both {left} and {right}; it yields no windows "
                    f"at this geometry, but sharing a realization across partitions is "
                    f"forbidden regardless"
                )
                # Both partitions take *every* window of a shared realization, so the two covered
                # spans are identical and their separation is negative.
                separation = covered[0] - covered[1] - 1
                assert separation >= guard, (
                    f"realization {key} appears in both {left} and {right}: sample spans "
                    f"{covered} and {covered} are separated by {separation} samples, "
                    f"below the required guard band of {guard} "
                    f"(lookback {lookback} + max horizon {max_horizon})"
                )
