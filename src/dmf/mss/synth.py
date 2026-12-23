"""Random-phase synthesis of 6-DOF motion from MSS strip-theory RAOs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from dmf.mss.vessel import DOF_INDEX, DOF_NAMES, MSSVessel
from dmf.sim.spectra import jonswap, sample_components
from dmf.typedefs import ComplexArray, FloatArray

GRAVITY_M_S2: Final[float] = 9.80665


@dataclass(frozen=True)
class WaveGrid:
    """A discretised wave field: one amplitude and phase per frequency component."""

    w_rad_s: FloatArray
    amplitude_m: FloatArray
    phase_rad: FloatArray
    source: str


@dataclass(frozen=True)
class MSSMotion:
    """6-DOF wave-frequency motion, in MSS's own units and sign convention."""

    t_s: FloatArray
    eta: FloatArray
    eta_dot: FloatArray
    elevation_m: FloatArray
    elevation_earth_m: FloatArray
    w_encounter_rad_s: FloatArray


def sample_mss_grid(
    hs_m: float,
    tp_s: float,
    gamma: float,
    n_components: int,
    omega_max_rad_s: float,
    rng: np.random.Generator,
) -> WaveGrid:
    """Draw a wave grid using MSS's `waveDirectionalSpectrum.m` convention."""
    if n_components <= 0:
        raise ValueError(f"n_components must be positive, got {n_components}")
    if omega_max_rad_s <= 0.0:
        raise ValueError(f"omega_max_rad_s must be positive, got {omega_max_rad_s}")
    dw = float(omega_max_rad_s) / n_components
    mid = (np.arange(n_components, dtype=np.float64) + 0.5) * dw
    w = mid + (rng.random(n_components) - 0.5) * dw
    s = jonswap(w, hs_m=hs_m, tp_s=tp_s, gamma=gamma)
    amp = np.sqrt(2.0 * s * dw)
    phase = rng.random(n_components) * 2.0 * np.pi
    return WaveGrid(w_rad_s=w, amplitude_m=amp, phase_rad=phase, source="mss")


def sample_corpus_grid(
    hs_m: float,
    tp_s: float,
    gamma: float,
    n_components: int,
    w_min_rad_s: float,
    w_max_rad_s: float,
    rng: np.random.Generator,
) -> WaveGrid:
    """Draw a wave grid identical to the one the corpus generator uses."""
    comp = sample_components(
        hs_m=hs_m,
        tp_s=tp_s,
        gamma=gamma,
        n_components=n_components,
        w_min_rad_s=w_min_rad_s,
        w_max_rad_s=w_max_rad_s,
        rng=rng,
        jitter=True,
    )
    return WaveGrid(
        w_rad_s=comp.w_rad_s,
        amplitude_m=comp.amplitude_m,
        phase_rad=comp.phase_rad,
        source="corpus",
    )


def mss_encounter_frequency(
    w_rad_s: FloatArray,
    speed_m_s: float,
    heading_deg: float,
    gravity_m_s2: float = GRAVITY_M_S2,
) -> FloatArray:
    """Encounter frequency in MSS's formulation."""
    w = np.asarray(w_rad_s, dtype=np.float64)
    beta = np.deg2rad(float(heading_deg))
    shifted = w - (w**2 / float(gravity_m_s2)) * float(speed_m_s) * np.cos(beta)
    return np.asarray(np.abs(shifted), dtype=np.float64)


def _interpolate_rao(
    vessel: MSSVessel, dof: str, heading_deg: float, w_target: FloatArray, speed_index: int
) -> ComplexArray:
    """Interpolate one DOF's complex RAO in frequency and heading."""
    i = DOF_INDEX[dof]
    amp = np.asarray(vessel.amp[i][:, :, speed_index], dtype=np.float64)
    phase = np.asarray(vessel.phase[i][:, :, speed_index], dtype=np.float64)
    native_re = amp * np.cos(phase)
    native_im = amp * np.sin(phase)

    w_native = vessel.w_rad_s
    n_head = vessel.headings_rad.size
    re_f = np.empty((w_target.size, n_head), dtype=np.float64)
    im_f = np.empty((w_target.size, n_head), dtype=np.float64)
    for j in range(n_head):
        re_f[:, j] = np.interp(w_target, w_native, native_re[:, j])
        im_f[:, j] = np.interp(w_target, w_native, native_im[:, j])

    beta = float(np.deg2rad(float(heading_deg) % 360.0))
    headings = vessel.headings_rad
    re = _interp_linear_extrap(beta, headings, re_f)
    im = _interp_linear_extrap(beta, headings, im_f)
    return np.asarray(re + 1j * im, dtype=np.complex128)


def _interp_linear_extrap(x: float, xp: FloatArray, fp: FloatArray) -> FloatArray:
    """Linear interpolation in the heading axis with linear extrapolation at the ends."""
    m = xp.size
    j = int(np.searchsorted(xp, x) - 1)
    j = max(0, min(j, m - 2))
    x0, x1 = float(xp[j]), float(xp[j + 1])
    w = (x - x0) / (x1 - x0)
    return np.asarray(fp[:, j] * (1.0 - w) + fp[:, j + 1] * w, dtype=np.float64)


def synthesize_mss_motion(
    vessel: MSSVessel,
    grid: WaveGrid,
    heading_deg: float,
    speed_m_s: float,
    t_s: FloatArray,
    *,
    speed_index: int = 0,
) -> MSSMotion:
    """Synthesise 6-DOF wave-frequency motion by linear superposition."""
    t = np.asarray(t_s, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"t_s must be one-dimensional, got shape {t.shape}")

    w_e = mss_encounter_frequency(
        grid.w_rad_s, speed_m_s, heading_deg, gravity_m_s2=vessel.gravity_m_s2
    )
    amp = grid.amplitude_m
    phi = grid.phase_rad

    # (n_components, n_t).
    argument = np.outer(w_e, t) + phi[:, None]
    elevation = np.sum(amp[:, None] * np.cos(argument), axis=0)
    # Same components at the wave frequency rather than the encounter frequency.
    elevation_earth = np.sum(
        amp[:, None] * np.cos(np.outer(grid.w_rad_s, t) + phi[:, None]), axis=0
    )

    eta = np.zeros((6, t.size), dtype=np.float64)
    eta_dot = np.zeros((6, t.size), dtype=np.float64)
    for i, dof in enumerate(DOF_NAMES):
        h = _interpolate_rao(vessel, dof, heading_deg, grid.w_rad_s, speed_index)
        mag = np.abs(h) * amp
        pha = np.angle(h)
        total = argument + pha[:, None]
        eta[i] = np.sum(mag[:, None] * np.cos(total), axis=0)
        # d/dt cos(w_e t + c) = -w_e sin(w_e t + c)
        eta_dot[i] = -np.sum((mag * w_e)[:, None] * np.sin(total), axis=0)

    return MSSMotion(
        t_s=t,
        eta=eta,
        eta_dot=eta_dot,
        elevation_m=elevation,
        elevation_earth_m=elevation_earth,
        w_encounter_rad_s=w_e,
    )
