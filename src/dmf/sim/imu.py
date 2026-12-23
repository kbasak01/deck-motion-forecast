"""IMU observation model: attitude noise and bias, gyro noise, heave from acceleration."""

import numpy as np
import pandas as pd

from dmf.config import ObservationMode
from dmf.typedefs import FloatArray

__all__ = [
    "ATTITUDE_BIAS_RW_DEG_PER_SQRT_S",
    "ATTITUDE_NOISE_SIGMA_DEG",
    "GYRO_NOISE_SIGMA_DPS",
    "HEAVE_HIGHPASS_HZ",
    "IDEAL_COLUMNS",
    "IMU_COLUMNS",
    "add_attitude_noise",
    "apply_observation_model",
    "bias_random_walk",
    "heave_from_vertical_acc",
    "highpass_biquad",
]

# White measurement-noise standard deviation on roll and pitch, degrees.
ATTITUDE_NOISE_SIGMA_DEG: float = 0.02

# Attitude bias random-walk intensity, degrees per square-root second.
ATTITUDE_BIAS_RW_DEG_PER_SQRT_S: float = 0.002

# White noise standard deviation on the gyro rate channels, degrees per second.
GYRO_NOISE_SIGMA_DPS: float = 0.02

# High-pass cutoff used at each integration stage of the heave reconstruction, hertz.
HEAVE_HIGHPASS_HZ: float = 0.03

# Clean motion channels required on an input frame, in corpus order.
IDEAL_COLUMNS: tuple[str, ...] = (
    "roll",
    "pitch",
    "heave",
    "roll_rate",
    "pitch_rate",
    "heave_rate",
    "heave_acc",
)

# Channels the `imu` observation mode produces, aligned one-to-one with the first six entries of
# `IDEAL_COLUMNS`.
IMU_COLUMNS: tuple[str, ...] = (
    "roll_imu",
    "pitch_imu",
    "heave_imu",
    "roll_rate_imu",
    "pitch_rate_imu",
    "heave_rate_imu",
)


def add_attitude_noise(
    angle_deg: FloatArray,
    sigma_deg: float,
    rng: np.random.Generator,
) -> FloatArray:
    """Add zero-mean white measurement noise to an attitude channel."""
    if sigma_deg < 0.0:
        raise ValueError(f"sigma_deg must be non-negative, got {sigma_deg}")
    clean = np.asarray(angle_deg, dtype=np.float64)
    if sigma_deg == 0.0:
        return np.array(clean, dtype=np.float64)
    return np.asarray(clean + rng.normal(0.0, sigma_deg, clean.shape), dtype=np.float64)


def bias_random_walk(
    n_samples: int,
    sigma_deg_per_sqrt_s: float,
    fs_hz: float,
    rng: np.random.Generator,
) -> FloatArray:
    """Generate a slow bias random walk to superimpose on an attitude channel."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    if fs_hz <= 0.0:
        raise ValueError(f"fs_hz must be strictly positive, got {fs_hz}")
    if sigma_deg_per_sqrt_s < 0.0:
        raise ValueError(f"sigma_deg_per_sqrt_s must be non-negative, got {sigma_deg_per_sqrt_s}")
    steps = rng.normal(0.0, sigma_deg_per_sqrt_s * np.sqrt(1.0 / fs_hz), n_samples)
    # The first sample is the zero starting bias; the walk begins on the second sample.
    steps[0] = 0.0
    return np.asarray(np.cumsum(steps), dtype=np.float64)


def highpass_biquad(x: FloatArray, cutoff_hz: float, fs_hz: float) -> FloatArray:
    """Apply a second-order Butterworth high-pass filter."""
    if fs_hz <= 0.0:
        raise ValueError(f"fs_hz must be strictly positive, got {fs_hz}")
    if not 0.0 < cutoff_hz < fs_hz / 2.0:
        raise ValueError(
            f"cutoff_hz must lie strictly inside (0, fs_hz/2) = (0, {fs_hz / 2.0}), got {cutoff_hz}"
        )
    series = np.asarray(x, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError(f"x must be 1-D, got shape {series.shape}")

    k = float(np.tan(np.pi * cutoff_hz / fs_hz))
    norm = 1.0 / (1.0 + np.sqrt(2.0) * k + k * k)
    b0 = norm
    b1 = -2.0 * norm
    b2 = norm
    a1 = 2.0 * (k * k - 1.0) * norm
    a2 = (1.0 - np.sqrt(2.0) * k + k * k) * norm

    out = np.empty(series.size, dtype=np.float64)
    x1 = x2 = y1 = y2 = 0.0
    for i in range(series.size):
        xi = float(series[i])
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        out[i] = yi
    return out


def _integrate_highpass(x: FloatArray, fs_hz: float, cutoff_hz: float) -> FloatArray:
    """Trapezoidally integrate one stage and high-pass the result."""
    series = np.asarray(x, dtype=np.float64)
    dt = 1.0 / fs_hz
    integral = np.empty(series.size, dtype=np.float64)
    integral[0] = 0.0
    np.cumsum(0.5 * (series[1:] + series[:-1]) * dt, out=integral[1:])
    return highpass_biquad(integral, cutoff_hz, fs_hz)


def heave_from_vertical_acc(
    acc_m_s2: FloatArray,
    fs_hz: float,
    cutoff_hz: float,
) -> FloatArray:
    """Reconstruct heave displacement from vertical acceleration."""
    velocity = _integrate_highpass(np.asarray(acc_m_s2, dtype=np.float64), fs_hz, cutoff_hz)
    return _integrate_highpass(velocity, fs_hz, cutoff_hz)


def apply_observation_model(
    df: pd.DataFrame,
    mode: ObservationMode,
    fs_hz: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Apply the requested observation model to one realization."""
    if mode not in ("ideal", "imu"):
        raise ValueError(f"unknown observation mode {mode!r}, expected 'ideal' or 'imu'")
    missing = [name for name in ("t", *IDEAL_COLUMNS) if name not in df.columns]
    if missing:
        raise ValueError(f"observation model needs missing columns {missing}")

    out = df.copy()
    if mode == "ideal":
        return out

    n_samples = len(out)
    for channel in ("roll", "pitch"):
        clean = np.asarray(out[channel], dtype=np.float64)
        noisy = add_attitude_noise(clean, ATTITUDE_NOISE_SIGMA_DEG, rng)
        bias = bias_random_walk(n_samples, ATTITUDE_BIAS_RW_DEG_PER_SQRT_S, fs_hz, rng)
        out[channel] = noisy + bias
    for channel in ("roll_rate", "pitch_rate"):
        clean = np.asarray(out[channel], dtype=np.float64)
        out[channel] = add_attitude_noise(clean, GYRO_NOISE_SIGMA_DPS, rng)

    acc = np.asarray(out["heave_acc"], dtype=np.float64)
    velocity = _integrate_highpass(acc, fs_hz, HEAVE_HIGHPASS_HZ)
    out["heave_rate"] = velocity
    out["heave"] = _integrate_highpass(velocity, fs_hz, HEAVE_HIGHPASS_HZ)
    return out
