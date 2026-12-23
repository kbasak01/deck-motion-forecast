"""Linear vessel response: per-DOF transfer functions and time-domain motion synthesis."""

from dataclasses import dataclass

import numpy as np

from dmf.sim.encounter import encounter_frequency, wave_number
from dmf.sim.spectra import WaveComponents
from dmf.sim.vessel import DofParams, Vessel
from dmf.typedefs import ComplexArray, FloatArray

__all__ = [
    "DOF_NAMES",
    "MotionRecord",
    "dof_transfer",
    "heading_factor",
    "length_rolloff",
    "second_order_transfer",
    "synthesize_motion",
]

# The three simulated degrees of freedom, in the order used by every public API here.
DOF_NAMES: tuple[str, str, str] = ("roll", "pitch", "heave")

# Time-sample block size for the superposition inner loop, matching `spectra`.
_TIME_CHUNK = 8192


def second_order_transfer(w_e: FloatArray, wn_rad_s: float, zeta: float) -> ComplexArray:
    """Unit-gain second-order transfer function evaluated at encounter frequency."""
    if wn_rad_s <= 0.0:
        raise ValueError(f"wn_rad_s must be positive, got {wn_rad_s}")
    if zeta <= 0.0:
        raise ValueError(f"zeta must be positive, got {zeta}")
    w_arr = np.asarray(w_e, dtype=np.float64)
    if bool(np.any(w_arr < 0.0)):
        raise ValueError(
            "w_e must be non-negative; pass abs(w_e) and carry the sign in the "
            "time-domain cosine argument"
        )
    ratio = w_arr / wn_rad_s
    denominator = (1.0 - ratio**2) + 2.0j * zeta * ratio
    return np.asarray(1.0 / denominator, dtype=np.complex128)


def heading_factor(dof: str, heading_deg: float, residual: float) -> float:
    """Directional excitation factor for one DOF at one encounter angle."""
    if dof not in DOF_NAMES:
        raise ValueError(f"unknown dof {dof!r}, expected one of {DOF_NAMES}")
    if residual < 0.0:
        raise ValueError(f"residual must be non-negative, got {residual}")
    if dof == "heave":
        return 1.0
    beta_rad = np.radians(heading_deg)
    on_axis = np.sin(beta_rad) if dof == "roll" else np.cos(beta_rad)
    return float(np.hypot(on_axis, residual))


def length_rolloff(k: FloatArray, length_m: float) -> FloatArray:
    """Wavelength-versus-ship-length attenuation of the wave excitation."""
    if length_m <= 0.0:
        raise ValueError(f"length_m must be positive, got {length_m}")
    k_arr = np.asarray(k, dtype=np.float64)
    if bool(np.any(k_arr < 0.0)):
        raise ValueError("wave numbers must be non-negative")
    return np.asarray(np.exp(-((k_arr * length_m / (4.0 * np.pi)) ** 2)), dtype=np.float64)


def dof_transfer(
    dof: str,
    w: FloatArray,
    w_e: FloatArray,
    vessel: Vessel,
    heading_deg: float,
) -> ComplexArray:
    """Complex response amplitude operator for one DOF (rad/m for roll and pitch, m/m for heave).

    The wave-slope excitation of roll and pitch is real, so both come out in phase with heave.
    Strip theory puts them in quadrature.
    """
    if dof not in DOF_NAMES:
        raise ValueError(f"unknown dof {dof!r}, expected one of {DOF_NAMES}")
    w_arr = np.asarray(w, dtype=np.float64)
    w_e_arr = np.asarray(w_e, dtype=np.float64)
    if w_arr.shape != w_e_arr.shape:
        raise ValueError(
            f"w and w_e must have the same shape, got {w_arr.shape} and {w_e_arr.shape}"
        )

    params, residual = _dof_params(dof, vessel)
    k = wave_number(w_arr)
    # Heave is driven by the Smith (pressure-reduction) factor: the orbital pressure that drives
    # heave decays as exp(-k*z) with depth, so a deep hull feels short waves only weakly.
    excitation = np.exp(-k * vessel.draft_m) if dof == "heave" else k
    static = (
        params.gain
        * heading_factor(dof, heading_deg, residual)
        * excitation
        * length_rolloff(k, vessel.length_m)
    )
    resonance = second_order_transfer(np.abs(w_e_arr), 2.0 * np.pi / params.tn_s, params.zeta)
    return np.asarray(static * resonance, dtype=np.complex128)


@dataclass(frozen=True)
class MotionRecord:
    """One realization of vessel motion, in degrees and metres."""

    t_s: FloatArray
    roll_deg: FloatArray
    pitch_deg: FloatArray
    heave_m: FloatArray
    roll_rate_dps: FloatArray
    pitch_rate_dps: FloatArray
    heave_rate_m_s: FloatArray
    heave_acc_m_s2: FloatArray


def synthesize_motion(
    components: WaveComponents,
    vessel: Vessel,
    heading_deg: float,
    speed_m_s: float,
    t_s: FloatArray,
) -> MotionRecord:
    """Synthesize a motion record by linear superposition over the wave components."""
    if speed_m_s < 0.0:
        raise ValueError(f"speed_m_s must be non-negative, got {speed_m_s}")
    t_arr = np.asarray(t_s, dtype=np.float64)
    w = components.w_rad_s
    w_e = encounter_frequency(w, speed_m_s, heading_deg)

    # One complex phasor per component per DOF: z = a * H * exp(1j*phi).
    wave_phasor = components.amplitude_m * np.exp(1j * components.phase_rad)
    z_roll = dof_transfer("roll", w, w_e, vessel, heading_deg) * wave_phasor
    z_pitch = dof_transfer("pitch", w, w_e, vessel, heading_deg) * wave_phasor
    z_heave = dof_transfer("heave", w, w_e, vessel, heading_deg) * wave_phasor
    channels = np.stack(
        [
            z_roll,
            z_pitch,
            z_heave,
            1j * w_e * z_roll,
            1j * w_e * z_pitch,
            1j * w_e * z_heave,
            -(w_e**2) * z_heave,
        ],
        axis=1,
    )

    flat_t = t_arr.reshape(-1)
    out = np.empty((flat_t.size, channels.shape[1]), dtype=np.float64)
    real_part = np.ascontiguousarray(channels.real)
    imag_part = np.ascontiguousarray(channels.imag)
    for start in range(0, flat_t.size, _TIME_CHUNK):
        stop = min(start + _TIME_CHUNK, flat_t.size)
        theta = np.outer(flat_t[start:stop], w_e)
        # Re(z * exp(1j*theta)) = Re(z)*cos(theta) - Im(z)*sin(theta).
        out[start:stop] = np.cos(theta) @ real_part - np.sin(theta) @ imag_part

    to_deg = float(np.degrees(1.0))
    return MotionRecord(
        t_s=t_arr,
        roll_deg=out[:, 0] * to_deg,
        pitch_deg=out[:, 1] * to_deg,
        heave_m=out[:, 2],
        roll_rate_dps=out[:, 3] * to_deg,
        pitch_rate_dps=out[:, 4] * to_deg,
        heave_rate_m_s=out[:, 5],
        heave_acc_m_s2=out[:, 6],
    )


def _dof_params(dof: str, vessel: Vessel) -> tuple[DofParams, float]:
    """Return the modal parameters and heading-factor residual for one DOF."""
    if dof == "roll":
        return vessel.roll, vessel.roll_residual
    if dof == "pitch":
        return vessel.pitch, vessel.pitch_residual
    if dof == "heave":
        return vessel.heave, 0.0
    raise ValueError(f"unknown dof {dof!r}, expected one of {DOF_NAMES}")
