"""Numerical parity between the PyTorch model and its exported ONNX graph."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dmf.deploy.export_onnx import INPUT_NAME, wrap_for_export
from dmf.deploy.providers import disable_tf32, preload_gpu_libraries, session_providers
from dmf.models.base import BaseForecaster
from dmf.typedefs import FloatArray

__all__ = [
    "PARITY_CHUNK",
    "PARITY_N_WINDOWS",
    "PARITY_SEED",
    "PARITY_SEEDS",
    "ParityResult",
    "check_parity",
    "check_torch_device_parity",
    "random_parity_windows",
]

PARITY_N_WINDOWS: int = 1000

PARITY_SEED: int = 20260909

# The reported error is the worst over these draws.
PARITY_SEEDS: tuple[int, ...] = (PARITY_SEED, 0, 1, 7, 42)

# Windows per forward pass; a quantile output for all 1000 windows takes 324 MiB per runtime.
PARITY_CHUNK: int = 50


@dataclass(frozen=True)
class ParityResult:
    """Outcome of a parity check: passes if max_abs_err < tolerance * max(1, |y|_max)."""

    max_abs_err: float
    mean_abs_err: float
    n_windows: int
    tolerance: float
    passed: bool
    output_abs_max: float = 0.0
    scale: float = 1.0
    scaled_tolerance: float = 1e-4
    passed_absolute: bool = False
    seed: int = -1
    provider: str = "CPUExecutionProvider"


def random_parity_windows(
    lookback: int,
    n_input_channels: int,
    n_windows: int = PARITY_N_WINDOWS,
    seed: int = PARITY_SEED,
) -> FloatArray:
    """Draw the random windows the parity check runs on."""
    rng = np.random.default_rng(seed)
    drawn: FloatArray = rng.standard_normal((n_windows, lookback, n_input_channels))
    return drawn


def check_parity(
    model: BaseForecaster,
    onnx_path: Path,
    windows: FloatArray,
    tolerance: float = 1e-4,
    seed: int = -1,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
) -> ParityResult:
    """Compare PyTorch and ONNX Runtime outputs over a batch of random windows."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"no exported graph at {onnx_path}")
    if windows.ndim != 3:
        raise ValueError(f"windows must have shape (n, L, C_in), got {windows.shape}")
    if windows.shape[1:] != (model.lookback, model.n_input_channels):
        raise ValueError(
            f"windows are (L={windows.shape[1]}, C_in={windows.shape[2]}) but the model "
            f"declares (L={model.lookback}, C_in={model.n_input_channels})"
        )
    if windows.shape[0] < 1:
        raise ValueError("windows must carry at least one window")

    import onnxruntime as ort

    preload_gpu_libraries()
    disable_tf32()
    session = ort.InferenceSession(str(onnx_path), providers=session_providers(providers))
    realized = tuple(str(name) for name in session.get_providers())
    if providers[0] not in realized:
        raise ValueError(
            f"requested {providers[0]!r} for the parity check but the session realized "
            f"{list(realized)}"
        )
    reference = wrap_for_export(model)
    reference.eval()

    max_abs_err = 0.0
    abs_err_sum = 0.0
    n_elements = 0
    output_abs_max = 0.0
    with torch.no_grad():
        for start in range(0, windows.shape[0], PARITY_CHUNK):
            chunk = np.ascontiguousarray(windows[start : start + PARITY_CHUNK], dtype=np.float32)
            expected_shape = model.output_shape(chunk.shape[0])
            torch_out = reference(torch.from_numpy(chunk)).numpy()
            (onnx_out,) = session.run([], {INPUT_NAME: chunk})
            for name, array in (("pytorch", torch_out), ("onnx", onnx_out)):
                if tuple(array.shape) != expected_shape:
                    raise ValueError(
                        f"{name} output shape {tuple(array.shape)} does not match the "
                        f"model's declared output_shape {expected_shape}"
                    )
            err = np.abs(torch_out.astype(np.float64) - onnx_out.astype(np.float64))
            max_abs_err = max(max_abs_err, float(err.max()))
            abs_err_sum += float(err.sum())
            n_elements += int(err.size)
            output_abs_max = max(output_abs_max, float(np.abs(torch_out).max()))

    scale = max(1.0, output_abs_max)
    return ParityResult(
        max_abs_err=max_abs_err,
        mean_abs_err=abs_err_sum / n_elements,
        n_windows=int(windows.shape[0]),
        tolerance=tolerance,
        passed=max_abs_err < tolerance * scale,
        output_abs_max=output_abs_max,
        scale=scale,
        scaled_tolerance=tolerance * scale,
        passed_absolute=max_abs_err < tolerance,
        seed=seed,
        provider=providers[0],
    )


def check_torch_device_parity(
    model: BaseForecaster,
    windows: FloatArray,
    device: str = "cuda",
    tolerance: float = 1e-4,
    seed: int = -1,
) -> ParityResult:
    """Compare the PyTorch model on a device against the same model on the CPU."""
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("device='cuda' requested but no CUDA device is available")
    disable_tf32()
    reference = wrap_for_export(model).eval()

    max_abs_err = 0.0
    abs_err_sum = 0.0
    n_elements = 0
    output_abs_max = 0.0
    with torch.no_grad():
        for start in range(0, windows.shape[0], PARITY_CHUNK):
            chunk = np.ascontiguousarray(windows[start : start + PARITY_CHUNK], dtype=np.float32)
            tensor = torch.from_numpy(chunk)
            cpu_out = reference(tensor).numpy().astype(np.float64)
            reference.to(device)
            device_out = reference(tensor.to(device)).detach().cpu().numpy().astype(np.float64)
            reference.to("cpu")
            err = np.abs(cpu_out - device_out)
            max_abs_err = max(max_abs_err, float(err.max()))
            abs_err_sum += float(err.sum())
            n_elements += int(err.size)
            output_abs_max = max(output_abs_max, float(np.abs(cpu_out).max()))

    scale = max(1.0, output_abs_max)
    return ParityResult(
        max_abs_err=max_abs_err,
        mean_abs_err=abs_err_sum / n_elements,
        n_windows=int(windows.shape[0]),
        tolerance=tolerance,
        passed=max_abs_err < tolerance * scale,
        output_abs_max=output_abs_max,
        scale=scale,
        scaled_tolerance=tolerance * scale,
        passed_absolute=max_abs_err < tolerance,
        seed=seed,
        provider=f"torch:{device}",
    )
