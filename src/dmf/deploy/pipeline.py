"""ONNX export, parity check and latency sweep over the benchmarked models."""

from pathlib import Path

import pandas as pd
import torch

from dmf.deploy.export_onnx import export_model
from dmf.deploy.harness import BACKENDS, PROVIDERS_BY_BACKEND, BenchJob, run_job_subprocess
from dmf.deploy.parity import (
    PARITY_N_WINDOWS,
    PARITY_SEEDS,
    ParityResult,
    check_parity,
    check_torch_device_parity,
    random_parity_windows,
)
from dmf.deploy.targets import (
    DEFAULT_CHECKPOINT_ROOT,
    DEFAULT_ONNX_DIR,
    DEFAULT_TARGETS,
    ModelTarget,
    load_target,
    onnx_path_for,
)

__all__ = [
    "build_jobs",
    "export_targets",
    "latency_sweep",
    "parity_table",
    "stability_table",
]

# Batch 1 is the real-time case, batch 32 the throughput case.
DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 32)

PARITY_PROVIDERS: tuple[tuple[str, ...], ...] = (
    ("CPUExecutionProvider",),
    ("CUDAExecutionProvider", "CPUExecutionProvider"),
    ("TensorrtExecutionProvider", "CPUExecutionProvider"),
)

# Largest relative change between two sweeps that counts as stable.
STABILITY_TOLERANCE_FRAC: float = 0.10

CONFIG_KEYS: tuple[str, ...] = ("model", "backend", "device", "batch_size", "intra_op_threads")


def export_targets(
    targets: tuple[ModelTarget, ...] = DEFAULT_TARGETS,
    onnx_dir: Path = DEFAULT_ONNX_DIR,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> tuple[Path, ...]:
    """Export each target to ONNX and return the graph paths."""
    paths = []
    for target in targets:
        model = load_target(target, checkpoint_root=checkpoint_root)
        sample = torch.zeros((1, model.lookback, model.n_input_channels), dtype=torch.float32)
        paths.append(export_model(model, sample, onnx_path_for(target, onnx_dir)))
    return tuple(paths)


def _parity_row(key: str, draws: list[ParityResult]) -> dict[str, object]:
    """Summarise the draws of one (model, provider) pair by the worst one."""
    worst = max(draws, key=lambda draw: draw.max_abs_err)
    return {
        "model": key,
        "provider": worst.provider,
        "n_windows": worst.n_windows,
        "n_seeds": len(draws),
        "worst_seed": worst.seed,
        "max_abs_err": worst.max_abs_err,
        "mean_abs_err": worst.mean_abs_err,
        "output_abs_max": worst.output_abs_max,
        "tolerance": worst.tolerance,
        "scaled_tolerance": worst.scaled_tolerance,
        "passed": worst.passed,
        "passed_absolute": worst.passed_absolute,
    }


def parity_table(
    targets: tuple[ModelTarget, ...] = DEFAULT_TARGETS,
    onnx_dir: Path = DEFAULT_ONNX_DIR,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
    n_windows: int = PARITY_N_WINDOWS,
    tolerance: float = 1e-4,
    seeds: tuple[int, ...] = PARITY_SEEDS,
) -> pd.DataFrame:
    """Compare every runtime with PyTorch on the CPU, one row per (model, provider).

    GPU providers that do not load on this machine are skipped.
    """
    rows: list[dict[str, object]] = []
    for target in targets:
        model = load_target(target, checkpoint_root=checkpoint_root)
        windows = {
            seed: random_parity_windows(
                model.lookback, model.n_input_channels, n_windows=n_windows, seed=seed
            )
            for seed in seeds
        }
        graph = onnx_path_for(target, onnx_dir)
        for chain in PARITY_PROVIDERS:
            try:
                draws = [
                    check_parity(model, graph, x, tolerance=tolerance, seed=seed, providers=chain)
                    for seed, x in windows.items()
                ]
            except (ValueError, RuntimeError) as exc:
                if chain[0] == "CPUExecutionProvider":
                    raise
                print(f"parity: {target.key} skipped {chain[0]}: {exc}")
                continue
            rows.append(_parity_row(target.key, draws))
        if torch.cuda.is_available():
            draws = [
                check_torch_device_parity(model, x, device="cuda", tolerance=tolerance, seed=seed)
                for seed, x in windows.items()
            ]
            rows.append(_parity_row(target.key, draws))
    return pd.DataFrame(rows)


def build_jobs(
    targets: tuple[ModelTarget, ...] = DEFAULT_TARGETS,
    backends: tuple[str, ...] = BACKENDS,
    batch_sizes: tuple[int, ...] = DEFAULT_BATCH_SIZES,
    warmup_iters: int = 200,
    timed_iters: int = 2000,
    thread_counts: tuple[int, ...] = (1,),
    torch_devices: tuple[str, ...] = ("cpu", "cuda"),
    onnx_dir: Path = DEFAULT_ONNX_DIR,
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> tuple[BenchJob, ...]:
    """Build every configuration to time; ONNX Runtime backends fix their own device."""
    unknown = [b for b in backends if b not in BACKENDS]
    if unknown:
        raise ValueError(f"unknown backends {unknown}; known backends are {list(BACKENDS)}")
    return tuple(
        BenchJob(
            target_key=target.key,
            backend=backend,  # type: ignore[arg-type]
            batch_size=batch_size,
            device=device,
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            intra_op_threads=threads,
            onnx_dir=onnx_dir,
            checkpoint_root=checkpoint_root,
        )
        for target in targets
        for backend in backends
        for device in (("cpu",) if backend in PROVIDERS_BY_BACKEND else torch_devices)
        for batch_size in batch_sizes
        for threads in thread_counts
    )


def _provider_of(job: BenchJob) -> str | None:
    """Name of the parity row a job depends on; None for the PyTorch CPU reference."""
    if job.backend in PROVIDERS_BY_BACKEND:
        return PROVIDERS_BY_BACKEND[job.backend][0]
    return "torch:cuda" if job.resolved_device == "cuda" else None


def latency_sweep(
    jobs: tuple[BenchJob, ...], parity: pd.DataFrame, repeats: int = 1
) -> pd.DataFrame:
    """Time every job in its own process, skipping configurations that failed parity."""
    passed = {
        (str(row["model"]), str(row["provider"]))
        for row in parity.to_dict("records")
        if bool(row["passed"])
    }
    rows: list[dict[str, object]] = []
    for repeat in range(1, repeats + 1):
        for job in jobs:
            provider = _provider_of(job)
            if provider is not None and (job.target_key, provider) not in passed:
                print(f"latency: {job.label} not timed, no passing parity check")
                continue
            result = run_job_subprocess(job)
            rows.append(
                {
                    "model": job.target_key,
                    "backend": job.backend,
                    "device": job.resolved_device,
                    "batch_size": job.batch_size,
                    "intra_op_threads": result.intra_op_threads,
                    "repeat": repeat,
                    "p50_ms": result.p50_ms,
                    "p90_ms": result.p90_ms,
                    "p99_ms": result.p99_ms,
                    "mean_ms": result.mean_ms,
                    "std_ms": result.std_ms,
                    "throughput_windows_s": result.throughput_windows_s,
                    "peak_host_mem_mb": result.peak_host_mem_mb,
                    "peak_device_mem_mb": result.peak_device_mem_mb,
                    "warmup_iters": result.config.warmup_iters,
                    "timed_iters": result.config.timed_iters,
                    "cpu": result.env.get("cpu", ""),
                    "gpu": result.env.get("gpu", ""),
                    "torch": result.env.get("torch", ""),
                    "onnxruntime": result.env.get("onnxruntime", ""),
                }
            )
    return pd.DataFrame(rows)


def stability_table(latency: pd.DataFrame) -> pd.DataFrame:
    """Compare p50 and p99 of each configuration between the first two sweeps."""
    keys = list(CONFIG_KEYS)
    columns = [*keys, "p50_ms", "p99_ms"]
    out = latency.loc[latency["repeat"] == 1, columns].merge(
        latency.loc[latency["repeat"] == 2, columns], on=keys, suffixes=("_run1", "_run2")
    )
    for name in ("p50", "p99"):
        drift = out[f"{name}_ms_run2"] / out[f"{name}_ms_run1"] - 1.0
        out[f"{name}_drift_pct"] = 100.0 * drift
        out[f"{name}_within_10pct"] = drift.abs() <= STABILITY_TOLERANCE_FRAC
    return out
