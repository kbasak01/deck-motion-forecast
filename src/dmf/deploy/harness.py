"""One benchmark configuration, run in its own process."""

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from dmf.deploy.bench import BenchConfig, BenchResult, benchmark_onnxruntime, benchmark_torch
from dmf.deploy.export_onnx import graph_input_geometry
from dmf.deploy.parity import random_parity_windows
from dmf.deploy.providers import tf32_environment
from dmf.deploy.targets import (
    DEFAULT_CHECKPOINT_ROOT,
    DEFAULT_ONNX_DIR,
    load_target,
    onnx_path_for,
    target_by_key,
)
from dmf.typedefs import FloatArray

__all__ = [
    "BACKENDS",
    "BENCH_WINDOW_SEED",
    "DEVICE_BY_BACKEND",
    "PROVIDERS_BY_BACKEND",
    "Backend",
    "BenchJob",
    "bench_result_from_payload",
    "job_from_payload",
    "job_payload",
    "run_job",
    "run_job_subprocess",
]

Backend = Literal["torch-eager", "torch-compile", "ort-cpu", "ort-cuda", "ort-trt"]

BACKENDS: tuple[Backend, ...] = (
    "torch-eager",
    "torch-compile",
    "ort-cpu",
    "ort-cuda",
    "ort-trt",
)

# Execution providers requested per ORT backend, in ORT's priority order.
PROVIDERS_BY_BACKEND: dict[str, tuple[str, ...]] = {
    "ort-cpu": ("CPUExecutionProvider",),
    "ort-cuda": ("CUDAExecutionProvider", "CPUExecutionProvider"),
    "ort-trt": ("TensorrtExecutionProvider", "CPUExecutionProvider"),
}

# Device implied by each ORT backend.
DEVICE_BY_BACKEND: dict[str, str] = {
    "ort-cpu": "cpu",
    "ort-cuda": "cuda",
    "ort-trt": "cuda",
}

# Seed for the benchmark input windows.
BENCH_WINDOW_SEED: int = 20260910

# Distinct windows cycled through while timing.
BENCH_N_WINDOWS: int = 64

# Generous: TensorRT builds its engine in the first warm-up iteration.
CHILD_TIMEOUT_S: float = 3600.0


@dataclass(frozen=True)
class BenchJob:
    """One benchmark configuration."""

    target_key: str
    backend: Backend
    batch_size: int = 1
    device: str = "cpu"
    warmup_iters: int = 200
    timed_iters: int = 2000
    intra_op_threads: int = 1
    onnx_dir: Path = DEFAULT_ONNX_DIR
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT
    n_windows: int = BENCH_N_WINDOWS
    window_seed: int = BENCH_WINDOW_SEED

    @property
    def resolved_device(self) -> str:
        """Device this job actually runs on, `"cpu"` or `"cuda"`."""
        return DEVICE_BY_BACKEND.get(self.backend, self.device)

    @property
    def label(self) -> str:
        """Row label, e.g. `tcn-ort-cpu-b1-t1`."""
        parts = [self.target_key, self.backend]
        if self.backend not in DEVICE_BY_BACKEND:
            parts.append(self.resolved_device)
        parts.extend([f"b{self.batch_size}", f"t{self.intra_op_threads}"])
        return "-".join(parts)

    def bench_config(self) -> BenchConfig:
        """Return the `BenchConfig` this job implies."""
        return BenchConfig(
            warmup_iters=self.warmup_iters,
            timed_iters=self.timed_iters,
            batch_size=self.batch_size,
            device=self.resolved_device,
            synchronize=True,
            intra_op_threads=self.intra_op_threads,
        )


def run_job(job: BenchJob) -> BenchResult:
    """Run one benchmark configuration in the current process."""
    if job.backend not in BACKENDS:
        raise ValueError(f"unknown backend {job.backend!r}; known backends are {list(BACKENDS)}")
    target = target_by_key(job.target_key)
    cfg = job.bench_config()

    if job.backend in {"torch-eager", "torch-compile"}:
        model = load_target(target, checkpoint_root=job.checkpoint_root)
        windows = _windows(job, model.lookback, model.n_input_channels)
        return benchmark_torch(
            model,
            windows,
            cfg,
            job.label,
            compile_model=job.backend == "torch-compile",
        )

    onnx_path = onnx_path_for(target, job.onnx_dir)
    lookback, n_channels = graph_input_geometry(onnx_path)
    windows = _windows(job, lookback, n_channels)
    return benchmark_onnxruntime(
        onnx_path,
        windows,
        cfg,
        job.label,
        providers=PROVIDERS_BY_BACKEND[job.backend],
    )


def _windows(job: BenchJob, lookback: int, n_input_channels: int) -> FloatArray:
    """Draw the input windows one job cycles through."""
    return random_parity_windows(
        lookback,
        n_input_channels,
        n_windows=max(job.n_windows, job.batch_size),
        seed=job.window_seed,
    )


def job_payload(job: BenchJob) -> dict[str, Any]:
    """Serialise a job to a JSON-compatible mapping."""
    payload: dict[str, Any] = {
        "target_key": job.target_key,
        "backend": job.backend,
        "batch_size": job.batch_size,
        "device": job.device,
        "warmup_iters": job.warmup_iters,
        "timed_iters": job.timed_iters,
        "intra_op_threads": job.intra_op_threads,
        "onnx_dir": str(job.onnx_dir),
        "checkpoint_root": str(job.checkpoint_root),
        "n_windows": job.n_windows,
        "window_seed": job.window_seed,
    }
    return payload


def job_from_payload(payload: dict[str, Any]) -> BenchJob:
    """Rebuild a job from `job_payload`'s output."""
    backend: Backend = payload["backend"]
    return BenchJob(
        target_key=str(payload["target_key"]),
        backend=backend,
        batch_size=int(payload["batch_size"]),
        device=str(payload["device"]),
        warmup_iters=int(payload["warmup_iters"]),
        timed_iters=int(payload["timed_iters"]),
        intra_op_threads=int(payload["intra_op_threads"]),
        onnx_dir=Path(str(payload["onnx_dir"])),
        checkpoint_root=Path(str(payload["checkpoint_root"])),
        n_windows=int(payload["n_windows"]),
        window_seed=int(payload["window_seed"]),
    )


def bench_result_from_payload(payload: dict[str, Any]) -> BenchResult:
    """Rebuild a `BenchResult` from its serialised form."""
    config = BenchConfig(**payload["config"])
    fields = {k: v for k, v in payload.items() if k not in {"config", "providers_realized", "env"}}
    return BenchResult(
        providers_realized=tuple(str(p) for p in payload["providers_realized"]),
        config=config,
        env={str(k): str(v) for k, v in payload["env"].items()},
        **fields,
    )


def run_job_subprocess(
    job: BenchJob,
    python: str | None = None,
    timeout_s: float = CHILD_TIMEOUT_S,
) -> BenchResult:
    """Run one benchmark configuration in a fresh child process."""
    with tempfile.TemporaryDirectory(prefix="dmf-bench-") as tmp:
        job_path = Path(tmp) / "job.json"
        out_path = Path(tmp) / "result.json"
        job_path.write_text(json.dumps(job_payload(job)), encoding="utf-8")
        completed = subprocess.run(
            [
                python or sys.executable,
                "-m",
                "dmf.deploy.child",
                "--job",
                str(job_path),
                "--out",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            # NVIDIA_TF32_OVERRIDE is read when the CUDA context is created.
            env=tf32_environment(),
        )
        if completed.returncode != 0 or not out_path.is_file():
            raise RuntimeError(
                f"benchmark child for {job.label} exited {completed.returncode}\n"
                f"{completed.stderr.strip()}"
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    result = bench_result_from_payload(payload["results"][0])
    return replace(result, label=job.label)
