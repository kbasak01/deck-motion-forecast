"""Encounter kinematics: deep-water wave number and Doppler-shifted encounter frequency."""

import numpy as np

from dmf.typedefs import FloatArray

__all__ = [
    "GRAVITY_M_S2",
    "KNOT_M_S",
    "encounter_frequency",
    "is_encounter_monotonic",
    "knots_to_m_s",
    "wave_number",
]

# Standard gravity, metres per second squared.
GRAVITY_M_S2: float = 9.80665

# One international knot in metres per second.
KNOT_M_S: float = 0.514444


def knots_to_m_s(kn: float) -> float:
    """Convert a speed from knots to metres per second."""
    return kn * KNOT_M_S


def wave_number(w: FloatArray) -> FloatArray:
    """Deep-water wave number from angular frequency."""
    w_arr = np.asarray(w, dtype=np.float64)
    return np.asarray(w_arr**2 / GRAVITY_M_S2, dtype=np.float64)


def encounter_frequency(w: FloatArray, speed_m_s: float, heading_deg: float) -> FloatArray:
    """Doppler-shifted frequency at which the vessel meets the waves."""
    if speed_m_s < 0.0:
        raise ValueError(f"speed_m_s must be non-negative, got {speed_m_s}")
    w_arr = np.asarray(w, dtype=np.float64)
    cos_beta = float(np.cos(np.radians(heading_deg)))
    return np.asarray(w_arr - w_arr**2 * speed_m_s * cos_beta / GRAVITY_M_S2, dtype=np.float64)


def is_encounter_monotonic(w: FloatArray, speed_m_s: float, heading_deg: float) -> bool:
    """Report whether `w -> w_e` is one-to-one across the supplied band."""
    w_arr = np.asarray(w, dtype=np.float64)
    cos_beta = float(np.cos(np.radians(heading_deg)))
    derivative = 1.0 - 2.0 * w_arr * speed_m_s * cos_beta / GRAVITY_M_S2
    return bool(np.all(derivative > 0.0) or np.all(derivative < 0.0))
