"""Shared type aliases for array-typed signatures."""

import numpy as np
import numpy.typing as npt

__all__ = ["BoolArray", "ComplexArray", "FloatArray", "IntArray"]

# Real-valued array, float64.
type FloatArray = npt.NDArray[np.float64]

# Complex-valued array, complex128.
type ComplexArray = npt.NDArray[np.complex128]

# Integer array, int64.
type IntArray = npt.NDArray[np.int64]

# Boolean mask array.
type BoolArray = npt.NDArray[np.bool_]
