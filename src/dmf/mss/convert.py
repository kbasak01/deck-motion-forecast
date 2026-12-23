"""Convert MSS 6-DOF motion into the corpus storage schema."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from dmf.mss.synth import MSSMotion
from dmf.mss.vessel import DOF_INDEX

# MSS uses SNAME axes (z down); the corpus stores heave positive up. Roll (starboard down) and
# pitch (bow up) already agree.
MSS_TO_CORPUS_SIGN: Final[dict[str, float]] = {
    "roll": +1.0,
    "pitch": +1.0,
    "heave": -1.0,
}

# Columns emitted, in corpus storage order.
MSS_FRAME_COLUMNS: Final[tuple[str, ...]] = (
    "t",
    "roll",
    "pitch",
    "heave",
    "roll_rate",
    "pitch_rate",
    "heave_rate",
)

# Physically implausible magnitudes that almost certainly mean a unit or sign error.
_MAX_PLAUSIBLE_DEG: Final[float] = 60.0
_MAX_PLAUSIBLE_HEAVE_M: Final[float] = 30.0


def mss_motion_to_frame(
    motion: MSSMotion,
    *,
    sign_convention: dict[str, float] | None = None,
    validate: bool = True,
) -> pd.DataFrame:
    """Convert an `MSSMotion` to a corpus-schema DataFrame."""
    signs = dict(MSS_TO_CORPUS_SIGN) if sign_convention is None else dict(sign_convention)
    if set(signs) != set(MSS_TO_CORPUS_SIGN):
        raise ValueError(
            f"sign_convention must have keys {sorted(MSS_TO_CORPUS_SIGN)}, got {sorted(signs)}"
        )

    i_roll = DOF_INDEX["roll"]
    i_pitch = DOF_INDEX["pitch"]
    i_heave = DOF_INDEX["heave"]

    frame = pd.DataFrame(
        {
            "t": motion.t_s,
            # rad -> deg
            "roll": signs["roll"] * np.rad2deg(motion.eta[i_roll]),
            "pitch": signs["pitch"] * np.rad2deg(motion.eta[i_pitch]),
            # metres in both conventions; sign only
            "heave": signs["heave"] * motion.eta[i_heave],
            # rad/s -> deg/s
            "roll_rate": signs["roll"] * np.rad2deg(motion.eta_dot[i_roll]),
            "pitch_rate": signs["pitch"] * np.rad2deg(motion.eta_dot[i_pitch]),
            "heave_rate": signs["heave"] * motion.eta_dot[i_heave],
        }
    )
    if validate:
        assert_corpus_units(frame)
    return frame[list(MSS_FRAME_COLUMNS)]


def assert_corpus_units(frame: pd.DataFrame) -> None:
    """Assert a converted frame is in corpus units, degrees and metres."""
    missing = [c for c in MSS_FRAME_COLUMNS if c not in frame.columns]
    if missing:
        raise AssertionError(f"converted frame is missing columns: {missing}")

    for col in MSS_FRAME_COLUMNS:
        values = frame[col].to_numpy()
        if not np.all(np.isfinite(values)):
            raise AssertionError(f"column {col!r} contains non-finite values")

    for col, limit, unit in (
        ("roll", _MAX_PLAUSIBLE_DEG, "deg"),
        ("pitch", _MAX_PLAUSIBLE_DEG, "deg"),
        ("roll_rate", _MAX_PLAUSIBLE_DEG, "deg/s"),
        ("pitch_rate", _MAX_PLAUSIBLE_DEG, "deg/s"),
        ("heave", _MAX_PLAUSIBLE_HEAVE_M, "m"),
        ("heave_rate", _MAX_PLAUSIBLE_HEAVE_M, "m/s"),
    ):
        peak = float(np.max(np.abs(frame[col].to_numpy())))
        if peak > limit:
            raise AssertionError(
                f"column {col!r} peaks at {peak:.3f} {unit}, above the plausible limit {limit} "
                f"{unit}"
            )
