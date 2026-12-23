"""ONNX export."""

from pathlib import Path

import torch
from torch import Tensor, nn

from dmf.models.base import BaseForecaster
from dmf.models.heads import sort_quantiles

__all__ = [
    "INPUT_NAME",
    "OUTPUT_NAME",
    "export_model",
    "graph_dims",
    "graph_input_geometry",
    "wrap_for_export",
]

INPUT_NAME: str = "input"

OUTPUT_NAME: str = "output"


class _SortedQuantileGraph(nn.Module):
    """A quantile model plus the post-hoc quantile sort, as one traceable module."""

    def __init__(self, inner: BaseForecaster) -> None:
        """Wrap a quantile forecaster."""
        super().__init__()
        self.inner = inner

    def forward(self, x: Tensor) -> Tensor:
        """Forecast and sort the quantile axis ascending."""
        return sort_quantiles(self.inner.forward(x))


def wrap_for_export(model: BaseForecaster) -> nn.Module:
    """Return the module whose forward pass the exported graph must reproduce."""
    if model.head_kind == "quantile":
        return _SortedQuantileGraph(model)
    return model


def _declare_output_dims(path: Path, fixed_dims: tuple[int, ...], batch_symbol: str) -> None:
    """Re-declare the graph output's non-batch axes as the fixed extents they are."""
    import onnx

    proto = onnx.load(str(path))
    dims = proto.graph.output[0].type.tensor_type.shape.dim
    if len(dims) != 1 + len(fixed_dims):
        raise ValueError(
            f"{path}: graph output is rank {len(dims)} but the model declares rank "
            f"{1 + len(fixed_dims)}"
        )
    for dim, expected in zip(dims[1:], fixed_dims, strict=True):
        if dim.dim_value and dim.dim_value != expected:
            raise ValueError(
                f"{path}: graph output declares extent {dim.dim_value} where the model "
                f"declares {expected}"
            )
    dims[0].Clear()
    dims[0].dim_param = batch_symbol
    for dim, expected in zip(dims[1:], fixed_dims, strict=True):
        dim.Clear()
        dim.dim_value = expected
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))


def export_model(
    model: BaseForecaster,
    sample_input: Tensor,
    path: Path,
    opset: int = 18,
) -> Path:
    """Export a trained model to ONNX."""
    if sample_input.ndim != 3:
        raise ValueError(
            f"sample_input must have shape (B, L, C_in), got {tuple(sample_input.shape)}"
        )
    _, lookback, n_channels = sample_input.shape
    if (lookback, n_channels) != (model.lookback, model.n_input_channels):
        raise ValueError(
            f"sample_input is (L={lookback}, C_in={n_channels}) but the model declares "
            f"(L={model.lookback}, C_in={model.n_input_channels})"
        )
    if sample_input.shape[0] < 1:
        raise ValueError("sample_input must carry at least one window")

    model.eval()
    model.to("cpu")
    graph = wrap_for_export(model)
    graph.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            graph,
            (sample_input.detach().to("cpu").float(),),
            str(path),
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,  # the torch.export path needs onnxscript
        )
    _declare_output_dims(path, model.output_shape(1)[1:], "batch")
    return path


def graph_dims(path: Path) -> tuple[tuple[int | str, ...], tuple[int | str, ...]]:
    """Read the declared input and output dimensions of an exported graph."""
    if not path.is_file():
        raise FileNotFoundError(f"no exported graph at {path}")
    import onnx

    graph = onnx.load(str(path)).graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError(
            f"{path} declares {len(graph.input)} inputs and {len(graph.output)} outputs"
        )

    def _dims(value: object) -> tuple[int | str, ...]:
        """Render one value-info's shape as fixed extents and symbol names."""
        shape = value.type.tensor_type.shape  # type: ignore[attr-defined]
        return tuple(d.dim_param if d.dim_param else int(d.dim_value) for d in shape.dim)

    return _dims(graph.input[0]), _dims(graph.output[0])


def graph_input_geometry(path: Path) -> tuple[int, int]:
    """Return the fixed `(L, C_in)` of an exported graph, samples and channels."""
    input_dims, _ = graph_dims(path)
    if len(input_dims) != 3:
        raise ValueError(f"{path}: graph input is rank {len(input_dims)}, expected rank 3")
    lookback, n_channels = input_dims[1], input_dims[2]
    if not isinstance(lookback, int) or not isinstance(n_channels, int):
        raise ValueError(f"{path}: sequence and channel axes must be fixed, got {input_dims!r}")
    return lookback, n_channels
