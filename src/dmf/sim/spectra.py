"""JONSWAP spectrum, spectral moments, and random-phase wave-elevation synthesis."""

from dataclasses import dataclass

import numpy as np

from dmf.typedefs import FloatArray

__all__ = [
    "WaveComponents",
    "hs_from_moments",
    "jonswap",
    "sample_components",
    "spectral_moment",
    "synthesis_period_s",
    "synthesize_elevation",
    "tz_from_moments",
]

# Time-sample block size for the superposition inner loop.
_TIME_CHUNK = 8192


def jonswap(w: FloatArray, hs_m: float, tp_s: float, gamma: float = 3.3) -> FloatArray:
    """Evaluate the Hs-scaled JONSWAP spectral density."""
    if hs_m <= 0.0:
        raise ValueError(f"hs_m must be positive, got {hs_m}")
    if tp_s <= 0.0:
        raise ValueError(f"tp_s must be positive, got {tp_s}")
    if gamma < 1.0:
        raise ValueError(f"gamma must be >= 1, got {gamma}")

    w_arr = np.asarray(w, dtype=np.float64)
    positive = w_arr > 0.0
    # A dummy positive value keeps `log` and `(wp/w)**4` finite on the masked-out entries; the
    # density there is overwritten with zero below.
    w_safe = np.where(positive, w_arr, 1.0)

    wp = 2.0 * np.pi / tp_s
    sigma = np.where(w_safe <= wp, 0.07, 0.09)
    r = np.exp(-((w_safe - wp) ** 2) / (2.0 * sigma**2 * wp**2))
    normalisation = 1.0 - 0.287 * np.log(gamma)

    # Evaluated in log space: the `w**-5` prefactor overflows and the `exp(-1.25*(wp/w)**4)` tail
    # underflows at small `w`, and their product is a finite zero that a naive `inf * 0` would turn
    # into `nan`.
    log_prefactor = np.log(5.0 / 16.0 * hs_m**2 * wp**4)
    with np.errstate(over="ignore"):
        log_shape = log_prefactor - 5.0 * np.log(w_safe) - 1.25 * (wp / w_safe) ** 4
    density = np.exp(log_shape) * normalisation * gamma**r
    return np.asarray(np.where(positive, density, 0.0), dtype=np.float64)


def spectral_moment(w: FloatArray, s: FloatArray, n: int) -> float:
    """Compute the `n`-th spectral moment `m_n = integral(w**n * S(w) dw)`."""
    w_arr = np.asarray(w, dtype=np.float64)
    s_arr = np.asarray(s, dtype=np.float64)
    if w_arr.shape != s_arr.shape:
        raise ValueError(f"w and s must have the same shape, got {w_arr.shape} and {s_arr.shape}")
    if w_arr.ndim != 1 or w_arr.size < 2:
        raise ValueError(f"w must be a 1-D grid with at least two points, got shape {w_arr.shape}")
    if not bool(np.all(np.diff(w_arr) > 0.0)):
        raise ValueError("w must be strictly increasing")
    if n < 0:
        raise ValueError(f"moment order must be non-negative, got {n}")
    return float(np.trapezoid(w_arr**n * s_arr, w_arr))


def hs_from_moments(m0: float) -> float:
    """Recover significant wave height from the zeroth spectral moment."""
    if m0 < 0.0:
        raise ValueError(f"m0 must be non-negative, got {m0}")
    return 4.0 * float(np.sqrt(m0))


def tz_from_moments(m0: float, m2: float) -> float:
    """Recover the mean zero-upcrossing period from spectral moments."""
    if m0 < 0.0:
        raise ValueError(f"m0 must be non-negative, got {m0}")
    if m2 <= 0.0:
        raise ValueError(f"m2 must be positive, got {m2}")
    return 2.0 * np.pi * float(np.sqrt(m0 / m2))


@dataclass(frozen=True)
class WaveComponents:
    """A finite set of regular wave components approximating a JONSWAP sea."""

    w_rad_s: FloatArray
    dw_rad_s: FloatArray
    amplitude_m: FloatArray
    phase_rad: FloatArray


def sample_components(
    hs_m: float,
    tp_s: float,
    gamma: float,
    n_components: int,
    w_min_rad_s: float,
    w_max_rad_s: float,
    rng: np.random.Generator,
    jitter: bool = True,
) -> WaveComponents:
    """Draw a random-phase component set from a JONSWAP spectrum."""
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")
    if w_min_rad_s <= 0.0:
        raise ValueError(f"w_min_rad_s must be strictly positive, got {w_min_rad_s}")
    if w_min_rad_s >= w_max_rad_s:
        raise ValueError(
            f"w_min_rad_s must be strictly less than w_max_rad_s, "
            f"got {w_min_rad_s} and {w_max_rad_s}"
        )

    dw = (w_max_rad_s - w_min_rad_s) / n_components
    # Same arithmetic as `np.linspace(w_min, w_max, n + 1)[:-1]`, bit for bit, so that a caller
    # reconstructing the bin edges independently agrees exactly.
    w_lo = w_min_rad_s + np.arange(n_components, dtype=np.float64) * dw
    offset = (
        rng.uniform(0.0, 1.0, n_components) if jitter else np.zeros(n_components, dtype=np.float64)
    )
    w_rad_s = w_lo + offset * dw
    phase_rad = rng.uniform(0.0, 2.0 * np.pi, n_components)
    amplitude_m = np.sqrt(2.0 * jonswap(w_rad_s, hs_m, tp_s, gamma) * dw)
    return WaveComponents(
        w_rad_s=np.asarray(w_rad_s, dtype=np.float64),
        dw_rad_s=np.full(n_components, dw, dtype=np.float64),
        amplitude_m=np.asarray(amplitude_m, dtype=np.float64),
        phase_rad=np.asarray(phase_rad, dtype=np.float64),
    )


def synthesize_elevation(components: WaveComponents, t_s: FloatArray) -> FloatArray:
    """Reconstruct the sea-surface elevation time series by linear superposition."""
    t_arr = np.asarray(t_s, dtype=np.float64)
    flat_t = t_arr.reshape(-1)
    out = np.empty(flat_t.size, dtype=np.float64)
    w = components.w_rad_s
    amplitude = components.amplitude_m
    phase = components.phase_rad
    for start in range(0, flat_t.size, _TIME_CHUNK):
        stop = min(start + _TIME_CHUNK, flat_t.size)
        theta = np.outer(flat_t[start:stop], w) + phase
        out[start:stop] = np.cos(theta) @ amplitude
    return np.asarray(out.reshape(t_arr.shape), dtype=np.float64)


def synthesis_period_s(components: WaveComponents) -> float:
    """Return the period at which an un-jittered component set would repeat."""
    dw = float(np.min(components.dw_rad_s))
    if dw <= 0.0:
        raise ValueError(f"bin widths must be positive, got minimum {dw}")
    return 2.0 * np.pi / dw
