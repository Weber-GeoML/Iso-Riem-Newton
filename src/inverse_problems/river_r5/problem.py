"""Quadratic inverse problems restricted to a pullback submanifold."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class QuadraticInverseProblem:
    r"""The objective \(\mathcal L(x)=\tfrac12\|Ax-b\|_2^2\)."""

    A: Array
    b: Array

    def __post_init__(self) -> None:
        A = np.asarray(self.A, dtype=float)
        b = np.asarray(self.b, dtype=float).reshape(-1)
        if A.ndim != 2:
            raise ValueError("A must be a two-dimensional matrix")
        if A.shape[0] != b.size:
            raise ValueError("b must have one entry for each row of A")
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
            raise ValueError("A and b must be finite")
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "b", b)

    @property
    def ambient_dimension(self) -> int:
        return int(self.A.shape[1])

    def residual(self, x: Array) -> Array:
        return self.A @ np.asarray(x, dtype=float) - self.b

    def objective(self, x: Array) -> float:
        residual = self.residual(x)
        return 0.5 * float(residual @ residual)

    def ambient_gradient(self, x: Array) -> Array:
        return self.A.T @ self.residual(x)

