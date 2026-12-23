"""Vessel dynamic parameters and their YAML representation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = ["DofParams", "Vessel", "load_vessel"]


@dataclass(frozen=True)
class DofParams:
    """Second-order response of one DOF: undamped period (s), damping ratio, gain."""

    tn_s: float
    zeta: float
    gain: float


@dataclass(frozen=True)
class Vessel:
    """Hull dimensions (m), modal parameters and heading-factor floors."""

    name: str
    length_m: float
    draft_m: float
    beam_m: float
    roll: DofParams
    pitch: DofParams
    heave: DofParams
    roll_residual: float
    pitch_residual: float = 0.05


def load_vessel(path: Path) -> Vessel:
    """Load a vessel definition from YAML."""
    if not path.exists():
        raise FileNotFoundError(f"vessel config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of a vessel config must be a mapping")

    def _dof(key: str) -> DofParams:
        entry = raw.get(key)
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: missing or malformed '{key}' mapping")
        missing = {"tn_s", "zeta", "gain"} - set(entry)
        if missing:
            raise ValueError(f"{path}: '{key}' is missing {sorted(missing)}")
        tn_s = float(entry["tn_s"])
        zeta = float(entry["zeta"])
        gain = float(entry["gain"])
        if tn_s <= 0.0:
            raise ValueError(f"{path}: {key}.tn_s must be positive, got {tn_s}")
        if zeta <= 0.0:
            raise ValueError(f"{path}: {key}.zeta must be positive, got {zeta}")
        return DofParams(tn_s=tn_s, zeta=zeta, gain=gain)

    missing_top = {"name", "length_m", "draft_m", "beam_m", "roll_residual"} - set(raw)
    if missing_top:
        raise ValueError(f"{path}: missing required keys {sorted(missing_top)}")
    length_m = float(raw["length_m"])
    draft_m = float(raw["draft_m"])
    beam_m = float(raw["beam_m"])
    for label, value in (("length_m", length_m), ("draft_m", draft_m), ("beam_m", beam_m)):
        if value <= 0.0:
            raise ValueError(f"{path}: {label} must be positive, got {value}")
    roll_residual = float(raw["roll_residual"])
    pitch_residual = float(raw.get("pitch_residual", 0.05))
    for label, value in (
        ("roll_residual", roll_residual),
        ("pitch_residual", pitch_residual),
    ):
        if value < 0.0:
            raise ValueError(f"{path}: {label} must be non-negative, got {value}")
    return Vessel(
        name=str(raw["name"]),
        length_m=length_m,
        draft_m=draft_m,
        beam_m=beam_m,
        roll=_dof("roll"),
        pitch=_dof("pitch"),
        heave=_dof("heave"),
        roll_residual=roll_residual,
        pitch_residual=pitch_residual,
    )
