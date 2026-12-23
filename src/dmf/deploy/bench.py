"""Latency and throughput benchmarking."""

import json
import os
import platform
import resource
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from dmf.deploy.export_onnx import INPUT_NAME
from dmf.deploy.providers import disable_tf32, preload_gpu_libraries, session_providers
from dmf.models.base import BaseForecaster
from dmf.typedefs import FloatArray

__all__ = [
    "BYTES_PER_MIB",
    "GPU_PROVIDERS",
    "BenchConfig",
    "BenchResult",
    "benchmark_onnxruntime",
    "benchmark_torch",
    "environment_stamp",
    "write_benchmark_json",
]

BYTES_PER_MIB: float = 1024.0 * 1024.0

# ORT execution providers that place compute on the GPU.
GPU_PROVIDERS: frozenset[str] = frozenset({"CUDAExecutionProvider", "TensorrtExecutionProvider"})

_PERCENTILES: tuple[float, float, float] = (50.0, 90.0, 99.0)


@dataclass(frozen=True)
class BenchConfig:
    """Benchmark harness settings."""

    warmup_iters: int = 200
    timed_iters: int = 2000
    batch_size: int = 1
    device: str = "cpu"
    synchronize: bool = True
    intra_op_threads: int = 1


@dataclass(frozen=True)
class BenchResult:
    """Measured latency and throughput for one configuration."""

    label: str
    p50_ms: float
    p90_ms: float
    p99_ms: float
    mean_ms: float
    std_ms: float
    throughput_windows_s: float
    peak_host_mem_mb: float
    peak_device_mem_mb: float
    providers_realized: tuple[str, ...]
    intra_op_threads: int
    tf32: bool
    config: BenchConfig
    env: dict[str, str]


def _command_output(command: tuple[str, ...]) -> str:
    """Run a command and return its first line of output, or a marker on failure."""
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return "unavailable"
    if completed.returncode != 0:
        return "unavailable"
    for line in completed.stdout.splitlines():
        if line.strip():
            return line.strip()
    return "unavailable"


def _cpu_model() -> str:
    """Return the CPU model name."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def environment_stamp() -> dict[str, str]:
    """Collect the hardware and library versions behind a measurement."""
    import onnx
    import onnxruntime as ort

    try:
        import tensorrt

        tensorrt_version = str(tensorrt.__version__)
    except ImportError:
        tensorrt_version = "absent"

    gpu_name = "none"
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    driver = _command_output(("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"))
    return {
        "cpu": _cpu_model(),
        "cpu_count": str(len(os.sched_getaffinity(0))),
        "gpu": gpu_name,
        "nvidia_driver": driver,
        "cuda": str(torch.version.cuda or "none"),
        "cudnn": str(torch.backends.cudnn.version() or "none"),  # type: ignore[no-untyped-call]
        "torch": str(torch.__version__),
        "onnx": str(onnx.__version__),
        "onnxruntime": str(ort.__version__),
        "onnxruntime_package": "onnxruntime-gpu",
        "tensorrt": tensorrt_version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_default_threads": str(torch.get_num_threads()),
    }


def _peak_host_mem_mb() -> float:
    """Return this process's peak resident set size."""
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _cuda_free_bytes() -> int:
    """Return free device memory, bytes, or 0 when there is no CUDA device."""
    if not torch.cuda.is_available():
        return 0
    free, _total = torch.cuda.mem_get_info()
    return int(free)


def _batches(windows: FloatArray, batch_size: int) -> list[FloatArray]:
    """Slice windows into fixed-size batches, cycling if there are not enough."""
    if windows.ndim != 3:
        raise ValueError(f"windows must have shape (n, L, C_in), got {windows.shape}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    n = int(windows.shape[0])
    n_batches = max(1, n // batch_size)
    out: list[FloatArray] = []
    for i in range(n_batches):
        idx = [(i * batch_size + j) % n for j in range(batch_size)]
        out.append(np.ascontiguousarray(windows[idx], dtype=np.float32))
    return out


def _stats(samples_s: list[float]) -> tuple[float, float, float, float, float]:
    """Reduce per-iteration wall times to the reported latency statistics."""
    arr = np.asarray(samples_s, dtype=np.float64) * 1e3
    p50, p90, p99 = (float(v) for v in np.percentile(arr, _PERCENTILES))
    return p50, p90, p99, float(arr.mean()), float(arr.std(ddof=0))


def benchmark_torch(
    model: BaseForecaster,
    windows: FloatArray,
    cfg: BenchConfig,
    label: str,
    compile_model: bool = False,
) -> BenchResult:
    """Benchmark the PyTorch model, eager or compiled."""
    if cfg.device not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'cpu' or 'cuda', got {cfg.device!r}")
    if cfg.device == "cuda":
        if not cfg.synchronize:
            raise ValueError(
                "device='cuda' with synchronize=False would time kernel *launches*, not kernel "
                "completions, and report an impossibly fast result"
            )
        if not torch.cuda.is_available():
            raise ValueError("device='cuda' requested but no CUDA device is available")

    disable_tf32()
    torch.set_num_threads(cfg.intra_op_threads)
    device = torch.device(cfg.device)
    model.eval()
    model.to(device)
    runnable: Callable[[Tensor], Tensor] = torch.compile(model) if compile_model else model
    batches = _batches(windows, cfg.batch_size)
    on_cuda = cfg.device == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    def _one(batch: FloatArray) -> None:
        """Run one host-to-host iteration: NumPy in, NumPy out."""
        tensor = torch.from_numpy(batch).to(device)
        out = runnable(tensor)
        out.detach().cpu().numpy()

    with torch.no_grad():
        for i in range(cfg.warmup_iters):
            _one(batches[i % len(batches)])
        if on_cuda and cfg.synchronize:
            torch.cuda.synchronize(device)

        samples_s: list[float] = []
        for i in range(cfg.timed_iters):
            batch = batches[i % len(batches)]
            start = time.perf_counter()
            _one(batch)
            if on_cuda and cfg.synchronize:
                torch.cuda.synchronize(device)
            samples_s.append(time.perf_counter() - start)

    p50, p90, p99, mean, std = _stats(samples_s)
    peak_device = float(torch.cuda.max_memory_allocated(device)) / BYTES_PER_MIB if on_cuda else 0.0
    backend = "torch-compile" if compile_model else "torch-eager"
    return BenchResult(
        label=label,
        p50_ms=p50,
        p90_ms=p90,
        p99_ms=p99,
        mean_ms=mean,
        std_ms=std,
        throughput_windows_s=cfg.batch_size / (mean / 1e3),
        peak_host_mem_mb=_peak_host_mem_mb(),
        peak_device_mem_mb=peak_device,
        providers_realized=(f"{backend}:{cfg.device}",),
        intra_op_threads=torch.get_num_threads(),
        tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        config=cfg,
        env=environment_stamp(),
    )


def benchmark_onnxruntime(
    onnx_path: Path,
    windows: FloatArray,
    cfg: BenchConfig,
    label: str,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
) -> BenchResult:
    """Benchmark an ONNX graph under a given execution provider."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"no exported graph at {onnx_path}")
    if not providers:
        raise ValueError("providers must name at least one execution provider")

    import onnxruntime as ort

    preload_gpu_libraries()
    disable_tf32()
    wants_gpu = bool(GPU_PROVIDERS & set(providers))
    free_before = _cuda_free_bytes() if wants_gpu else 0

    options = ort.SessionOptions()
    options.intra_op_num_threads = cfg.intra_op_threads
    options.inter_op_num_threads = cfg.intra_op_threads
    session = ort.InferenceSession(
        str(onnx_path), sess_options=options, providers=session_providers(providers)
    )
    realized = tuple(str(p) for p in session.get_providers())
    if providers[0] not in realized:
        raise ValueError(f"requested {providers[0]!r} but the session realized {list(realized)}")

    torch.set_num_threads(cfg.intra_op_threads)
    batches = _batches(windows, cfg.batch_size)
    on_gpu = bool(GPU_PROVIDERS & set(realized))
    sync = on_gpu and cfg.synchronize and torch.cuda.is_available()
    free_min = free_before

    for i in range(cfg.warmup_iters):
        session.run([], {INPUT_NAME: batches[i % len(batches)]})
    if sync:
        torch.cuda.synchronize()
    if wants_gpu:
        free_min = min(free_min, _cuda_free_bytes())

    samples_s = []
    for i in range(cfg.timed_iters):
        batch = batches[i % len(batches)]
        start = time.perf_counter()
        session.run([], {INPUT_NAME: batch})
        if sync:
            torch.cuda.synchronize()
        samples_s.append(time.perf_counter() - start)
    if wants_gpu:
        free_min = min(free_min, _cuda_free_bytes())

    p50, p90, p99, mean, std = _stats(samples_s)
    peak_device = max(0.0, float(free_before - free_min) / BYTES_PER_MIB) if wants_gpu else 0.0
    return BenchResult(
        label=label,
        p50_ms=p50,
        p90_ms=p90,
        p99_ms=p99,
        mean_ms=mean,
        std_ms=std,
        throughput_windows_s=cfg.batch_size / (mean / 1e3),
        peak_host_mem_mb=_peak_host_mem_mb(),
        peak_device_mem_mb=peak_device,
        providers_realized=realized,
        intra_op_threads=int(options.intra_op_num_threads),
        tf32=False,
        config=cfg,
        env=environment_stamp(),
    )


def _as_serialisable(result: BenchResult) -> dict[str, Any]:
    """Flatten a result into a JSON-serialisable mapping."""
    payload: dict[str, Any] = asdict(result)
    payload["providers_realized"] = list(result.providers_realized)
    payload["config"] = asdict(result.config)
    payload["env"] = dict(result.env)
    return payload


def write_benchmark_json(results: tuple[BenchResult, ...], path: Path) -> Path:
    """Write benchmark results, with environment stamps, to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"results": [_as_serialisable(result) for result in results]}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
