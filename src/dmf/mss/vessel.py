"""Load the MSS ShipX vessel structure from its MATLAB file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from scipy.io import loadmat

from dmf.typedefs import ComplexArray, FloatArray

# SNAME 6-DOF names, in MSS/ShipX storage order.
DOF_NAMES: Final[tuple[str, ...]] = ("surge", "sway", "heave", "roll", "pitch", "yaw")

# Index into `DOF_NAMES` for the three DOFs the corpus forecasts.
DOF_INDEX: Final[dict[str, int]] = {name: i for i, name in enumerate(DOF_NAMES)}


GRAVITY_M_S2: Final[float] = 9.80665


@dataclass(frozen=True)
class MSSVessel:
    """One MSS vessel structure, restricted to what motion synthesis needs."""

    name: str
    w_rad_s: FloatArray
    headings_rad: FloatArray
    amp: tuple[FloatArray, ...]
    phase: tuple[FloatArray, ...]
    length_m: float
    beam_m: float
    draft_m: float
    gm_t_m: float
    k44_m: float
    gravity_m_s2: float
    source: Path

    @property
    def roll_period_s(self) -> float:
        """Natural roll period from `T = 2*pi*k44/sqrt(g*GM_T)`, seconds."""
        return float(2.0 * np.pi * self.k44_m / np.sqrt(self.gravity_m_s2 * self.gm_t_m))

    def heading_index(self, heading_deg: float) -> int:
        """Index of the RAO heading grid point nearest `heading_deg`."""
        target = np.deg2rad(float(heading_deg) % 360.0)
        return int(np.argmin(np.abs(self.headings_rad - target)))

    def complex_rao(self, dof: str, heading_deg: float, speed_index: int = 0) -> ComplexArray:
        """Complex RAO for one DOF on the native frequency grid."""
        if dof not in DOF_INDEX:
            raise ValueError(f"unknown dof {dof!r}, expected one of {DOF_NAMES}")
        i = DOF_INDEX[dof]
        j = self.heading_index(heading_deg)
        a = np.asarray(self.amp[i][:, j, speed_index], dtype=np.float64)
        p = np.asarray(self.phase[i][:, j, speed_index], dtype=np.float64)
        return np.asarray(a * np.exp(1j * p), dtype=np.complex128)


def load_mss_vessel(path: Path) -> MSSVessel:
    """Read an MSS vessel `.mat` file."""
    if not path.exists():
        raise FileNotFoundError(f"MSS vessel file not found: {path}")
    raw = loadmat(str(path), struct_as_record=False, squeeze_me=True)
    if "vessel" not in raw:
        raise KeyError(f"{path} has no 'vessel' variable; variables: {sorted(raw)}")
    vessel = raw["vessel"]
    if not hasattr(vessel, "motionRAO"):
        raise KeyError(f"{path} has no 'motionRAO' field")
    rao = vessel.motionRAO
    main = vessel.main
    amp = tuple(np.asarray(a, dtype=np.float64) for a in rao.amp)
    phase = tuple(np.asarray(p, dtype=np.float64) for p in rao.phase)
    return MSSVessel(
        name=str(main.name),
        w_rad_s=np.asarray(rao.w, dtype=np.float64),
        headings_rad=np.asarray(vessel.headings, dtype=np.float64),
        amp=amp,
        phase=phase,
        length_m=float(main.Lpp),
        beam_m=float(main.B),
        draft_m=float(main.T),
        gm_t_m=float(main.GM_T),
        k44_m=float(main.k44),
        gravity_m_s2=float(main.g),
        source=path,
    )
