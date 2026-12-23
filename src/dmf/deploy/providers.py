"""ONNX Runtime GPU providers: library preloading and FP32 (TF32 off) settings."""

import contextlib

__all__ = [
    "CUDA_PROVIDER_OPTIONS",
    "PROVIDER_OPTIONS",
    "TF32_OVERRIDE_ENV",
    "disable_tf32",
    "preload_gpu_libraries",
    "session_providers",
    "tf32_environment",
]


def preload_gpu_libraries() -> None:
    """Import the packages whose shared libraries ORT's GPU providers need."""
    import torch  # noqa: F401  (import side effect: libcublas/libcublasLt/libcudnn)

    with contextlib.suppress(ImportError):
        import tensorrt  # noqa: F401  (import side effect: libnvinfer.so.10)


# NVIDIA's process-wide TF32 kill switch.
TF32_OVERRIDE_ENV: str = "NVIDIA_TF32_OVERRIDE"

# ONNX Runtime enables TF32 on this provider by default.
CUDA_PROVIDER_OPTIONS: dict[str, str] = {"use_tf32": "0"}

# Options by provider name.
PROVIDER_OPTIONS: dict[str, dict[str, str]] = {"CUDAExecutionProvider": CUDA_PROVIDER_OPTIONS}


def tf32_environment() -> dict[str, str]:
    """Return the environment a benchmark child must run under."""
    import os

    return {**os.environ, TF32_OVERRIDE_ENV: "0"}


def disable_tf32() -> None:
    """Force full FP32 arithmetic on every GPU path in this process."""
    import os

    import torch

    os.environ[TF32_OVERRIDE_ENV] = "0"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # The string form of the same request, which also covers matmul paths that consult it.
    torch.set_float32_matmul_precision("highest")


def session_providers(
    providers: tuple[str, ...],
) -> list[str | tuple[str, dict[str, str]]]:
    """Attach each provider's options, for `InferenceSession(providers=...)`."""
    return [
        (name, PROVIDER_OPTIONS[name]) if name in PROVIDER_OPTIONS else name for name in providers
    ]
