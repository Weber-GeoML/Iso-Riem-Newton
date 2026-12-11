"""Pullback affine-subspace geometry and the RN/IRN coefficient maps."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .diffeomorphisms import Diffeomorphism
from .problem import QuadraticInverseProblem

Array = NDArray[np.float64]


class PullbackAffineSubspace:
    r"""The submanifold \(x(z)=\psi(y_0+Bz)\).

    The columns of ``B`` must be Euclidean orthonormal.  Consequently, the
    pulled-back frame ``U(z) = D psi(y(z)) B`` is orthonormal for the
    pullback Riemannian metric, even though it need not be orthonormal in the
    ambient Euclidean metric.
    """

    def __init__(self, diffeomorphism: Diffeomorphism, y0: Array, B: Array) -> None:
        self.diffeomorphism = diffeomorphism
        self.y0 = np.asarray(y0, dtype=float).reshape(-1)
        self.B = np.asarray(B, dtype=float)
        if self.B.ndim != 2 or self.B.shape[0] != self.y0.size:
            raise ValueError("B must have shape (ambient_dimension, manifold_dimension)")
        if diffeomorphism.dimension != self.y0.size:
            raise ValueError("diffeomorphism and y0 dimensions do not agree")
        if self.B.shape[1] == 0:
            raise ValueError("B must contain at least one basis vector")
        if not np.allclose(self.B.T @ self.B, np.eye(self.B.shape[1]), atol=1e-10):
            raise ValueError("the columns of B must be orthonormal")
        self.ambient_dimension = int(self.y0.size)
        self.manifold_dimension = int(self.B.shape[1])

    def _z(self, z: Array) -> Array:
        z = np.asarray(z, dtype=float).reshape(-1)
        if z.size != self.manifold_dimension:
            raise ValueError(
                f"z must have {self.manifold_dimension} entries, received {z.size}"
            )
        return z

    def y(self, z: Array) -> Array:
        z = self._z(z)
        return self.y0 + self.B @ z

    def x(self, z: Array) -> Array:
        return self.diffeomorphism.psi(self.y(z))

    def frame(self, z: Array) -> Array:
        return self.diffeomorphism.jacobian_psi(self.y(z)) @ self.B

    def gram_l2(self, z: Array) -> Array:
        U = self.frame(z)
        return U.T @ U

    def frame_derivative(self, z: Array, a: Array) -> Array:
        r"""Return \(DU(z)[a]\), with one output column per frame vector."""

        z = self._z(z)
        a = self._z(a)
        y = self.y(z)
        latent_direction = self.B @ a
        columns = [
            self.diffeomorphism.hessian_psi_action(
                y, latent_direction, self.B[:, j]
            )
            for j in range(self.manifold_dimension)
        ]
        return np.column_stack(columns)

    def rn_coefficients(
        self, z: Array, problem: QuadraticInverseProblem
    ) -> Array:
        r"""Return \(q(z)=U(z)^T\nabla_{\mathbb R^n}\mathcal L(x(z))\)."""

        U = self.frame(z)
        return U.T @ problem.ambient_gradient(self.x(z))

    def rn_field(self, z: Array, problem: QuadraticInverseProblem) -> Array:
        q = self.rn_coefficients(z, problem)
        return self.frame(z) @ q

    def rn_jacobian(self, z: Array, problem: QuadraticInverseProblem) -> Array:
        r"""Return the analytic coefficient Jacobian \(J_q(z)=Dq(z)\)."""

        z = self._z(z)
        U = self.frame(z)
        h = problem.ambient_gradient(self.x(z))
        J = U.T @ problem.A.T @ problem.A @ U
        for j in range(self.manifold_dimension):
            unit_j = np.zeros(self.manifold_dimension)
            unit_j[j] = 1.0
            dU_j = self.frame_derivative(z, unit_j)
            J[:, j] += dU_j.T @ h
        return J

    def projected_l2_coefficients(
        self, z: Array, problem: QuadraticInverseProblem
    ) -> Array:
        r"""Return \(\xi(z)=G(z)^{-1}q(z)\)."""

        G = self.gram_l2(z)
        q = self.rn_coefficients(z, problem)
        return np.linalg.solve(G, q)

    def projected_l2_field(
        self, z: Array, problem: QuadraticInverseProblem
    ) -> Array:
        xi = self.projected_l2_coefficients(z, problem)
        return self.frame(z) @ xi

    def gram_derivative(self, z: Array, a: Array) -> Array:
        U = self.frame(z)
        dU = self.frame_derivative(z, a)
        return dU.T @ U + U.T @ dU

    def projected_l2_jacobian(
        self, z: Array, problem: QuadraticInverseProblem
    ) -> Array:
        r"""Return the analytic ordinary Jacobian \(J_\xi(z)=D\xi(z)\)."""

        z = self._z(z)
        G = self.gram_l2(z)
        xi = self.projected_l2_coefficients(z, problem)
        Jq = self.rn_jacobian(z, problem)
        Jxi = np.empty_like(Jq)
        for j in range(self.manifold_dimension):
            unit_j = np.zeros(self.manifold_dimension)
            unit_j[j] = 1.0
            dG_j = self.gram_derivative(z, unit_j)
            Jxi[:, j] = np.linalg.solve(G, Jq[:, j] - dG_j @ xi)
        return Jxi

    def target_error_rn(self, z: Array, z_star: Array) -> float:
        r"""Return the pullback Riemannian distance \(\|z-z_\star\|_2\)."""

        return float(np.linalg.norm(self._z(z) - self._z(z_star)))

    def target_error_irn(self, z: Array, z_star: Array) -> float:
        r"""Return the ambient target error \(\|x(z)-x(z_\star)\|_2\)."""

        return float(np.linalg.norm(self.x(z) - self.x(z_star)))

    def speed_statistics_1d(self, z: Array) -> tuple[float, float]:
        r"""Return \(S=\|U\|_2^2\) and \(S'=2\langle U',U\rangle\)."""

        self._require_curve()
        z = self._z(z)
        U = self.frame(z)[:, 0]
        dU = self.frame_derivative(z, np.ones(1))[:, 0]
        S = float(U @ U)
        S_prime = float(2.0 * (dU @ U))
        if not np.isfinite(S) or S <= 0.0:
            raise ValueError(f"the pullback curve is not immersed at z={z.tolist()}")
        return S, S_prime

    def full_iso_jacobian_1d(
        self, z: Array, problem: QuadraticInverseProblem
    ) -> float:
        r"""Return the full scalar iso-Jacobian for projected-gradient IRN.

        With \(F=q\), \(S=\|U\|_2^2\), and \(\xi=F/S\), the one-dimensional
        iso-Newton operator is multiplication by

        \[
        J_{\mathrm{iso}}
        =\xi' + \tfrac12(S'/S)\xi
        =\frac{F'-\tfrac12F S'/S}{S}.
        \]

        This is evaluated directly.  No solve with the ordinary Jacobian
        \(J_\xi\) and no split rescaling are used.
        """

        self._require_curve()
        F = float(self.rn_coefficients(z, problem)[0])
        F_prime = float(self.rn_jacobian(z, problem)[0, 0])
        S, S_prime = self.speed_statistics_1d(z)
        return float((F_prime - 0.5 * F * S_prime / S) / S)

    def iso_exp_lambda_1d(
        self,
        z: Array,
        a: float,
        *,
        tolerance: float = 1e-11,
        quadrature_order: int = 32,
        max_bisections: int = 80,
        max_lambda: float = 1e6,
    ) -> float:
        r"""Solve the one-dimensional iso-exponential arclength equation."""

        self._require_curve()
        z_scalar = float(self._z(z)[0])
        a = float(a)
        if a == 0.0:
            return 0.0
        initial_speed = float(np.linalg.norm(self.frame(np.array([z_scalar]))[:, 0]))
        nodes, weights = np.polynomial.legendre.leggauss(int(quadrature_order))

        def integrated_speed(lam: float) -> float:
            # Gauss-Legendre quadrature on [0, lam] for ||U(z+s a)||.
            sample_s = 0.5 * lam * (nodes + 1.0)
            speeds = np.array(
                [
                    np.linalg.norm(
                        self.frame(np.array([z_scalar + float(s) * a]))[:, 0]
                    )
                    for s in sample_s
                ],
                dtype=float,
            )
            return float(0.5 * lam * (weights @ speeds))

        lo, hi = 0.0, 1.0
        while integrated_speed(hi) < initial_speed:
            hi *= 2.0
            if hi > max_lambda:
                raise RuntimeError("could not bracket the iso-exponential scaling factor")

        scale = max(1.0, hi)
        for _ in range(int(max_bisections)):
            mid = 0.5 * (lo + hi)
            if integrated_speed(mid) < initial_speed:
                lo = mid
            else:
                hi = mid
            if hi - lo <= tolerance * scale:
                break
        return float(0.5 * (lo + hi))

    def _require_curve(self) -> None:
        if self.manifold_dimension != 1:
            raise NotImplementedError(
                "the exact full iso-Jacobian is currently implemented only for m=1"
            )
