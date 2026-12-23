"""Corpus generation driver."""

import hashlib
import multiprocessing as mp
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dmf.config import SimConfig
from dmf.sim.encounter import is_encounter_monotonic, knots_to_m_s
from dmf.sim.imu import IDEAL_COLUMNS, IMU_COLUMNS, apply_observation_model
from dmf.sim.response import synthesize_motion
from dmf.sim.spectra import sample_components
from dmf.sim.vessel import Vessel, load_vessel

__all__ = [
    "CORPUS_SEED_NAMESPACE",
    "MANIFEST_NAME",
    "RealizationSpec",
    "generate_corpus",
    "realization_grid",
    "realization_path",
    "realization_seed_sequence",
    "simulate_realization",
]

# Mixed into every realization's seed; changing it changes the corpus.
CORPUS_SEED_NAMESPACE: int = 0x646D66_31

# File name of the corpus index written at the dataset root.
MANIFEST_NAME: str = "manifest.parquet"

# Directory holding the vessel YAML files, resolved relative to this source file so that generation
# does not depend on the process working directory.
VESSEL_CONFIG_DIR: Path = Path(__file__).resolve().parents[3] / "configs" / "sim" / "vessels"

# Stored dtype of every corpus column.
CORPUS_DTYPES: dict[str, str] = {
    "t": "float64",
    **dict.fromkeys(IDEAL_COLUMNS, "float32"),
    **dict.fromkeys(IMU_COLUMNS, "float32"),
    "seed": "int32",
    "ss": "str",
    "heading": "float32",
    "speed": "float32",
    "vessel": "str",
}

# Column order of a corpus file.
CORPUS_COLUMNS: tuple[str, ...] = tuple(CORPUS_DTYPES)


@dataclass(frozen=True)
class RealizationSpec:
    """Coordinates of one realization in the corpus grid."""

    seed: int
    sea_state: str
    heading_deg: float
    speed_kn: float
    vessel: str


def realization_seed_sequence(spec: RealizationSpec) -> np.random.SeedSequence:
    """Derive a realization's seed sequence from its grid coordinates alone."""
    key = f"{spec.vessel}|{spec.sea_state}|{spec.heading_deg:.6f}|{spec.speed_kn:.6f}|{spec.seed:d}"
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=16).digest()
    words = [int.from_bytes(digest[i : i + 4], "big") for i in range(0, 16, 4)]
    return np.random.SeedSequence([CORPUS_SEED_NAMESPACE, *words])


def realization_path(spec: RealizationSpec) -> Path:
    """Return the corpus-relative path of one realization's Parquet file."""
    name = (
        f"{spec.sea_state}_h{spec.heading_deg:05.1f}_"
        f"u{spec.speed_kn:04.1f}_s{spec.seed:03d}.parquet"
    )
    return Path(spec.vessel) / name


def realization_grid(cfg: SimConfig) -> list[RealizationSpec]:
    """Enumerate every realization in the corpus grid."""
    specs: list[RealizationSpec] = []
    for vessel in cfg.vessels:
        for sea in cfg.sea_states:
            for heading_deg in cfg.headings_deg:
                for speed_kn in cfg.speeds_kn:
                    specs.extend(
                        RealizationSpec(
                            seed=seed,
                            sea_state=sea.name,
                            heading_deg=float(heading_deg),
                            speed_kn=float(speed_kn),
                            vessel=vessel,
                        )
                        for seed in range(cfg.seeds_for(vessel))
                    )
    return specs


@cache
def _vessel(name: str) -> Vessel:
    """Load and cache one vessel definition."""
    path = VESSEL_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"unknown vessel {name!r}: no config at {path}")
    return load_vessel(path)


def simulate_realization(spec: RealizationSpec, cfg: SimConfig) -> pd.DataFrame:
    """Simulate one realization end to end."""
    sea = next((s for s in cfg.sea_states if s.name == spec.sea_state), None)
    if sea is None:
        known = [s.name for s in cfg.sea_states]
        raise ValueError(f"unknown sea state {spec.sea_state!r}, expected one of {known}")
    vessel = _vessel(spec.vessel)

    wave_seq, imu_seq = realization_seed_sequence(spec).spawn(2)
    n_keep = int(round(cfg.duration_s * cfg.fs_hz))
    n_total = n_keep + int(round(cfg.spinup_s * cfg.fs_hz))
    t_s = np.arange(n_total, dtype=np.float64) / cfg.fs_hz

    components = sample_components(
        hs_m=sea.hs_m,
        tp_s=sea.tp_s,
        gamma=sea.gamma,
        n_components=cfg.n_components,
        w_min_rad_s=cfg.w_min_rad_s,
        w_max_rad_s=cfg.w_max_rad_s,
        rng=np.random.default_rng(wave_seq),
        jitter=cfg.jitter_frequencies,
    )
    motion = synthesize_motion(
        components,
        vessel,
        spec.heading_deg,
        knots_to_m_s(spec.speed_kn),
        t_s,
    )

    clean = pd.DataFrame(
        {
            "t": motion.t_s,
            "roll": motion.roll_deg,
            "pitch": motion.pitch_deg,
            "heave": motion.heave_m,
            "roll_rate": motion.roll_rate_dps,
            "pitch_rate": motion.pitch_rate_dps,
            "heave_rate": motion.heave_rate_m_s,
            "heave_acc": motion.heave_acc_m_s2,
        }
    )
    observed = apply_observation_model(clean, "imu", cfg.fs_hz, np.random.default_rng(imu_seq))
    for clean_name, imu_name in zip(IDEAL_COLUMNS, IMU_COLUMNS, strict=False):
        clean[imu_name] = observed[clean_name]

    out = clean.iloc[n_total - n_keep :].reset_index(drop=True)
    out["seed"] = spec.seed
    out["ss"] = spec.sea_state
    out["heading"] = spec.heading_deg
    out["speed"] = spec.speed_kn
    out["vessel"] = spec.vessel
    return out[list(CORPUS_COLUMNS)].astype(CORPUS_DTYPES)


def _manifest_row(spec: RealizationSpec, cfg: SimConfig, n_rows: int) -> dict[str, Any]:
    """Build one manifest entry."""
    w_band = np.linspace(cfg.w_min_rad_s, cfg.w_max_rad_s, 256)
    return {
        "vessel": spec.vessel,
        "ss": spec.sea_state,
        "heading": spec.heading_deg,
        "speed": spec.speed_kn,
        "seed": spec.seed,
        "n_rows": n_rows,
        "fs_hz": cfg.fs_hz,
        "duration_s": cfg.duration_s,
        "spinup_s": cfg.spinup_s,
        "n_components": cfg.n_components,
        "jitter": cfg.jitter_frequencies,
        "encounter_monotonic": is_encounter_monotonic(
            w_band, knots_to_m_s(spec.speed_kn), spec.heading_deg
        ),
        "entropy": f"{realization_seed_sequence(spec).entropy}",
        "path": realization_path(spec).as_posix(),
    }


def _write_one(task: tuple[RealizationSpec, SimConfig, Path]) -> dict[str, Any]:
    """Simulate one realization and write its Parquet file."""
    spec, cfg, out_dir = task
    frame = simulate_realization(spec, cfg)
    path = out_dir / realization_path(spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
    return _manifest_row(spec, cfg, len(frame))


def _run_tasks(
    tasks: list[tuple[RealizationSpec, SimConfig, Path]], n_workers: int
) -> Iterator[dict[str, Any]]:
    """Execute realization tasks serially or across a process pool."""
    if n_workers == 1:
        yield from (_write_one(task) for task in tasks)
        return
    # Forking after a threaded BLAS is loaded can hang, so workers are spawned.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    with mp.get_context("spawn").Pool(processes=n_workers) as pool:
        yield from pool.imap_unordered(_write_one, tasks, chunksize=4)


def generate_corpus(cfg: SimConfig, out_dir: Path, n_workers: int) -> Path:
    """Generate the full corpus in parallel and write it to Parquet."""
    if n_workers < 1:
        raise ValueError(f"n_workers must be positive, got {n_workers}")
    specs = realization_grid(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(spec, cfg, out_dir) for spec in specs]

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    report_every = max(1, len(tasks) // 20)
    for done, row in enumerate(_run_tasks(tasks, n_workers), start=1):
        rows.append(row)
        if done % report_every == 0 or done == len(tasks):
            elapsed = time.perf_counter() - started
            rate = done / elapsed
            print(
                f"[corpus] {done}/{len(tasks)} realizations "
                f"({elapsed:6.1f} s elapsed, {rate:5.1f}/s, "
                f"eta {(len(tasks) - done) / rate:6.1f} s)",
                flush=True,
            )

    manifest = pd.DataFrame(rows).sort_values(
        ["vessel", "ss", "heading", "speed", "seed"], ignore_index=True
    )
    manifest.to_parquet(
        out_dir / MANIFEST_NAME, engine="pyarrow", compression="snappy", index=False
    )
    return out_dir
