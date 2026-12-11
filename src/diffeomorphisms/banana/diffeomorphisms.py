"""Analytic banana and river diffeomorphisms used in the toy experiments."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _vector(value: Array) -> Array:
    return np.asarray(value, dtype=float).reshape(-1)


class Diffeomorphism(ABC):
    r"""Interface for \(\varphi\), \(\psi=\varphi^{-1}\), and derivatives of \(\psi\)."""

    name: str
    dimension: int

    @abstractmethod
    def phi(self, x: Array) -> Array:
        """Map an ambient point to latent coordinates."""

    @abstractmethod
    def psi(self, y: Array) -> Array:
        """Map latent coordinates to the ambient space."""

    @abstractmethod
    def jacobian_psi(self, y: Array) -> Array:
        r"""Return \(D\psi_y\)."""

    @abstractmethod
    def hessian_psi_action(self, y: Array, v: Array, w: Array) -> Array:
        r"""Return \(D^2\psi_y[v,w]\)."""


class BananaDiffeomorphism(Diffeomorphism):
    r"""The banana map

    \[
    \varphi(x_1,x_2)=(x_1-a x_2^2-\mathrm{offset},x_2),\qquad
    \psi(y_1,y_2)=(y_1+a y_2^2+\mathrm{offset},y_2).
    \]
    """

    name = "banana"
    dimension = 2

    def __init__(self, a: float = 1.0 / 9.0, offset: float = 0.0) -> None:
        self.a = float(a)
        self.offset = float(offset)

    def phi(self, x: Array) -> Array:
        x = _vector(x)
        return np.array(
            [x[0] - self.a * x[1] ** 2 - self.offset, x[1]], dtype=float
        )

    def psi(self, y: Array) -> Array:
        y = _vector(y)
        return np.array(
            [y[0] + self.a * y[1] ** 2 + self.offset, y[1]], dtype=float
        )

    def jacobian_psi(self, y: Array) -> Array:
        y = _vector(y)
        return np.array(
            [[1.0, 2.0 * self.a * y[1]], [0.0, 1.0]], dtype=float
        )

    def hessian_psi_action(self, y: Array, v: Array, w: Array) -> Array:
        del y
        v = _vector(v)
        w = _vector(w)
        return np.array([2.0 * self.a * v[1] * w[1], 0.0], dtype=float)


class RiverDiffeomorphism(Diffeomorphism):
    r"""The river map

    \[
    \varphi(x_1,x_2)=\bigl(x_1-\beta\sin x_2,\sinh(\eta x_2)\bigr).
    \]
    """

    name = "river"
    dimension = 2

    def __init__(self, beta: float = 5.0, eta: float = 0.25) -> None:
        if eta == 0:
            raise ValueError("eta must be nonzero")
        self.beta = float(beta)
        self.eta = float(eta)

    def phi(self, x: Array) -> Array:
        x = _vector(x)
        return np.array(
            [x[0] - self.beta * np.sin(x[1]), np.sinh(self.eta * x[1])],
            dtype=float,
        )

    def psi(self, y: Array) -> Array:
        y = _vector(y)
        t = np.arcsinh(y[1]) / self.eta
        return np.array([y[0] + self.beta * np.sin(t), t], dtype=float)

    def jacobian_psi(self, y: Array) -> Array:
        y = _vector(y)
        t = np.arcsinh(y[1]) / self.eta
        t_prime = 1.0 / (self.eta * np.sqrt(1.0 + y[1] ** 2))
        return np.array(
            [
                [1.0, self.beta * np.cos(t) * t_prime],
                [0.0, t_prime],
            ],
            dtype=float,
        )

    def hessian_psi_action(self, y: Array, v: Array, w: Array) -> Array:
        y = _vector(y)
        v = _vector(v)
        w = _vector(w)
        t = np.arcsinh(y[1]) / self.eta
        t_prime = 1.0 / (self.eta * np.sqrt(1.0 + y[1] ** 2))
        t_second = -y[1] / (self.eta * (1.0 + y[1] ** 2) ** 1.5)
        x1_second = self.beta * (
            -np.sin(t) * t_prime**2 + np.cos(t) * t_second
        )
        return (
            np.array([x1_second, t_second], dtype=float) * v[1] * w[1]
        )


DIFFEOMORPHISMS = {
    "banana": BananaDiffeomorphism,
    "river": RiverDiffeomorphism,
}


def make_diffeomorphism(name: str, parameters: dict | None = None) -> Diffeomorphism:
    """Construct a supported diffeomorphism from a JSON-compatible config."""

    try:
        cls = DIFFEOMORPHISMS[name]
    except KeyError as exc:
        supported = ", ".join(sorted(DIFFEOMORPHISMS))
        raise ValueError(f"unsupported diffeomorphism {name!r}; choose {supported}") from exc
    return cls(**(parameters or {}))
