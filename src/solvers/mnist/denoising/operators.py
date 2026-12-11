"""Transparent PyTorch operators for the MNIST RN/IRN experiment.

The functions in this module depend only on a small geometry interface:

``x(z)``
    Decode one coordinate vector to the ambient space.
``frame(z, create_graph=...)``
    Return the ambient-by-coordinate Jacobian ``Dx(z)``.
``directional_first_second(z, a, create_graph=...)``
    Return ``Dx(z)[a]`` and ``D2x(z)[a, a]``.

The denoising objective is ``0.5 * ||x(z) - datum||**2``.  Exact IRN is
computed by the projected-nullspace reduction.  Every numerical assumption is
reported explicitly; there is no pseudoinverse, least-squares solve, split-IRN
fallback, RN fallback, or damping hidden in the direction routines.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Protocol

import torch


Tensor = torch.Tensor


class PullbackGeometry(Protocol):
    """Structural interface required by the operator layer."""

    def x(self, z: Tensor) -> Tensor: ...

    def frame(self, z: Tensor, *, create_graph: bool = False) -> Tensor: ...

    def directional_first_second(
        self, z: Tensor, a: Tensor, *, create_graph: bool = False
    ) -> tuple[Tensor, Tensor]: ...


class OperatorFailure(RuntimeError):
    """An explicit operator-evaluation failure with a stable status code."""

    def __init__(
        self, status: str, message: str, *, diagnostics: object | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class OperatorSettings:
    """Numerical gates shared by the transparent direction routines."""

    stationarity_tolerance: float = 0.0
    rank_tolerance_multiplier: float = 100.0
    minimum_rank_tolerance: float = 0.0
    maximum_gram_condition: float = 1e10
    linear_solve_relative_tolerance: float = 1e-10
    transverse_relative_tolerance: float = 1e-10
    longitudinal_relative_tolerance: float = 1e-10
    longitudinal_absolute_tolerance: float = 0.0
    direction_relative_tolerance: float = 1e-10
    maximum_direction_norm: float = 1e6

    def __post_init__(self) -> None:
        nonnegative = (
            self.stationarity_tolerance,
            self.minimum_rank_tolerance,
            self.linear_solve_relative_tolerance,
            self.transverse_relative_tolerance,
            self.longitudinal_relative_tolerance,
            self.longitudinal_absolute_tolerance,
            self.direction_relative_tolerance,
        )
        if any(value < 0.0 for value in nonnegative):
            raise ValueError("operator tolerances must be nonnegative")
        if self.rank_tolerance_multiplier <= 0.0:
            raise ValueError("rank_tolerance_multiplier must be positive")
        finite_positive = (
            ("maximum_gram_condition", self.maximum_gram_condition),
            ("maximum_direction_norm", self.maximum_direction_norm),
        )
        for name, value in finite_positive:
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class ProjectedQuantities:
    """The denoising quantities ``U``, ``G``, ``q`` and ``xi=G^{-1}q``."""

    x: Tensor
    residual: Tensor
    U: Tensor
    G: Tensor
    gram_diagnostics: MatrixDiagnostics
    q: Tensor
    xi: Tensor


@dataclass(frozen=True)
class MatrixDiagnostics:
    """SVD diagnostics using one explicit dtype-scaled rank decision."""

    singular_values: Tensor
    rank: int
    nullity: int
    sigma_max: float
    sigma_min: float
    condition: float
    rank_tolerance: float


@dataclass(frozen=True)
class RNDirectionResult:
    status: str
    message: str
    direction: Tensor | None
    q: Tensor
    jacobian: Tensor
    matrix: MatrixDiagnostics
    backward_residual: Tensor | None = None
    relative_backward_residual: float | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "success"


@dataclass(frozen=True)
class ExactIRNDiagnostics:
    """Diagnostics for the projected-nullspace exact-IRN construction."""

    gram_diagnostics: MatrixDiagnostics | None = None
    transverse_basis: Tensor | None = None
    transverse_matrix: Tensor | None = None
    transverse_matrix_diagnostics: MatrixDiagnostics | None = None
    null_vector: Tensor | None = None
    j_null_vector: Tensor | None = None
    beta: float | None = None
    correction_null_vector: float | None = None
    longitudinal_denominator: float | None = None
    relative_denominator_cancellation: float | None = None
    perpendicular_collinearity_residual: float | None = None
    transverse_leakage: float | None = None
    relative_transverse_leakage: float | None = None
    correction_direction: float | None = None
    direction_norm: float | None = None
    backward_residual: Tensor | None = None
    relative_backward_residual: float | None = None
    effective_transverse_tolerance: float | None = None
    effective_direction_tolerance: float | None = None


@dataclass(frozen=True)
class ExactIRNDirectionResult:
    status: str
    message: str
    direction: Tensor | None
    xi: Tensor
    jacobian: Tensor
    diagnostics: ExactIRNDiagnostics

    @property
    def succeeded(self) -> bool:
        return self.status == "success"


@dataclass(frozen=True)
class SplitIRNDirectionResult:
    """Restricted split formula, retained only as an explicit cross-check."""

    status: str
    message: str
    direction: Tensor | None
    a0: Tensor | None
    correction_a0: float | None
    denominator: float | None
    xi: Tensor
    jacobian: Tensor
    matrix: MatrixDiagnostics
    backward_residual: Tensor | None = None
    relative_backward_residual: float | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "success"


@dataclass(frozen=True)
class DirectionCrossCheck:
    status: str
    message: str
    passed: bool
    difference_norm: float | None
    relative_difference: float | None
    tolerance: float


def _coordinate_vector(z: Tensor) -> Tensor:
    value = torch.as_tensor(z)
    if value.ndim != 1:
        raise ValueError("z must be a one-dimensional coordinate tensor")
    if not value.is_floating_point():
        raise ValueError("z must use a floating-point dtype")
    return value


def _datum_vector(datum: Tensor, reference: Tensor) -> Tensor:
    return torch.as_tensor(
        datum, dtype=reference.dtype, device=reference.device
    ).reshape(-1)


def _detached(value: Tensor) -> Tensor:
    return value.detach().clone()


def _is_finite(*values: Tensor) -> bool:
    return all(bool(torch.isfinite(value).all()) for value in values)


def _effective_tolerance(value: Tensor, requested: float) -> float:
    return max(float(requested), 100.0 * torch.finfo(value.dtype).eps)


def matrix_diagnostics(
    matrix: Tensor, settings: OperatorSettings = OperatorSettings()
) -> MatrixDiagnostics:
    """Return an SVD rank decision without silently using a pseudoinverse."""

    value = torch.as_tensor(matrix)
    if value.ndim != 2:
        raise ValueError("matrix diagnostics require a rank-two tensor")
    singular_values = torch.linalg.svdvals(value.detach())
    rows, columns = value.shape
    if singular_values.numel() == 0:
        sigma_max = 0.0
        sigma_min = float("inf")
        rank_tolerance = settings.minimum_rank_tolerance
        rank = 0
        condition = 1.0
    else:
        sigma_max = float(singular_values[0])
        sigma_min = float(singular_values[-1])
        rank_tolerance = max(
            settings.minimum_rank_tolerance,
            settings.rank_tolerance_multiplier
            * torch.finfo(value.dtype).eps
            * max(rows, columns)
            * sigma_max,
        )
        rank = int(torch.count_nonzero(singular_values > rank_tolerance))
        condition = (
            float("inf")
            if rank < min(rows, columns) or sigma_min == 0.0
            else sigma_max / sigma_min
        )
    return MatrixDiagnostics(
        singular_values=_detached(singular_values),
        rank=rank,
        nullity=columns - rank,
        sigma_max=sigma_max,
        sigma_min=sigma_min,
        condition=condition,
        rank_tolerance=float(rank_tolerance),
    )


def rn_coefficients(
    geometry: PullbackGeometry,
    z: Tensor,
    datum: Tensor,
    *,
    create_graph: bool = False,
) -> Tensor:
    r"""Return ``q(z)=Dx(z)^T(x(z)-datum)``."""

    value = _coordinate_vector(z)
    x = geometry.x(value).reshape(-1)
    U = geometry.frame(value, create_graph=create_graph)
    residual = x - _datum_vector(datum, x)
    if U.ndim != 2 or U.shape != (x.numel(), value.numel()):
        raise OperatorFailure(
            "invalid_shape",
            "frame(z) must have shape (ambient dimension, coordinate dimension)",
        )
    return U.transpose(0, 1) @ residual


def projected_quantities(
    geometry: PullbackGeometry,
    z: Tensor,
    datum: Tensor,
    *,
    create_graph: bool = False,
    settings: OperatorSettings = OperatorSettings(),
) -> ProjectedQuantities:
    r"""Return ``U``, ``G=U^TU``, ``q`` and ``xi=G^{-1}q``."""

    value = _coordinate_vector(z)
    x = geometry.x(value).reshape(-1)
    U = geometry.frame(value, create_graph=create_graph)
    residual = x - _datum_vector(datum, x)
    if U.ndim != 2 or U.shape != (x.numel(), value.numel()):
        raise OperatorFailure(
            "invalid_shape",
            "frame(z) must have shape (ambient dimension, coordinate dimension)",
        )
    q = U.transpose(0, 1) @ residual
    G = U.transpose(0, 1) @ U
    if not _is_finite(x, residual, U, q, G):
        raise OperatorFailure("nonfinite", "projected quantities are non-finite")
    gram_diagnostics = matrix_diagnostics(G, settings)
    if gram_diagnostics.rank != value.numel():
        raise OperatorFailure(
            "gram_singular",
            "the tangent Gram matrix is numerically rank deficient "
            f"(rank={gram_diagnostics.rank}/{value.numel()}, "
            f"rank tolerance={gram_diagnostics.rank_tolerance:.3e})",
            diagnostics=gram_diagnostics,
        )
    if gram_diagnostics.condition > settings.maximum_gram_condition:
        raise OperatorFailure(
            "gram_ill_conditioned",
            "the tangent Gram matrix exceeds the configured condition limit "
            f"({gram_diagnostics.condition:.3e} > "
            f"{settings.maximum_gram_condition:.3e})",
            diagnostics=gram_diagnostics,
        )
    try:
        xi = torch.linalg.solve(G, q)
    except RuntimeError as exc:
        raise OperatorFailure(
            "gram_singular", f"the tangent Gram solve failed: {exc}"
        ) from exc
    if not _is_finite(xi):
        raise OperatorFailure("nonfinite", "the projected coefficients are non-finite")
    return ProjectedQuantities(
        x=x,
        residual=residual,
        U=U,
        G=G,
        gram_diagnostics=gram_diagnostics,
        q=q,
        xi=xi,
    )


def rn_jacobian(
    geometry: PullbackGeometry, z: Tensor, datum: Tensor
) -> Tensor:
    """Return the exact autodiff Jacobian ``Jq=Dq``."""

    value = _coordinate_vector(z).detach().clone().requires_grad_(True)
    try:
        return torch.autograd.functional.jacobian(
            lambda argument: rn_coefficients(
                geometry, argument, datum, create_graph=True
            ),
            value,
            create_graph=False,
            strict=False,
            vectorize=False,
        )
    except RuntimeError as exc:
        raise OperatorFailure(
            "autodiff_failed", f"autodiff evaluation of Jq failed: {exc}"
        ) from exc


def projected_jacobian(
    geometry: PullbackGeometry,
    z: Tensor,
    datum: Tensor,
    *,
    settings: OperatorSettings = OperatorSettings(),
) -> Tensor:
    """Return the exact autodiff Jacobian ``Jxi=D(G^{-1}q)``."""

    value = _coordinate_vector(z).detach().clone().requires_grad_(True)
    try:
        return torch.autograd.functional.jacobian(
            lambda argument: projected_quantities(
                geometry,
                argument,
                datum,
                create_graph=True,
                settings=settings,
            ).xi,
            value,
            create_graph=False,
            strict=False,
            vectorize=False,
        )
    except OperatorFailure:
        raise
    except RuntimeError as exc:
        raise OperatorFailure(
            "autodiff_failed", f"autodiff evaluation of Jxi failed: {exc}"
        ) from exc


def iso_correction(
    geometry: PullbackGeometry,
    z: Tensor,
    direction: Tensor,
    *,
    speed_tolerance: float = 0.0,
) -> Tensor:
    r"""Return ``<D2x[a,a],Dx[a]> / ||Dx[a]||^2``."""

    value = _coordinate_vector(z)
    a = _coordinate_vector(direction).to(dtype=value.dtype, device=value.device)
    if a.shape != value.shape:
        raise ValueError("direction and z must have the same shape")
    if float(torch.linalg.vector_norm(a.detach())) == 0.0:
        return torch.zeros((), dtype=value.dtype, device=value.device)
    try:
        first, second = geometry.directional_first_second(
            value, a, create_graph=False
        )
    except RuntimeError as exc:
        raise OperatorFailure(
            "autodiff_failed",
            f"directional first/second derivative evaluation failed: {exc}",
        ) from exc
    first = first.reshape(-1)
    second = second.reshape(-1)
    denominator = torch.dot(first, first)
    if (
        not _is_finite(first, second, denominator)
        or float(denominator) <= speed_tolerance
    ):
        raise OperatorFailure(
            "nonimmersed_direction",
            "the directional ambient speed is zero or non-finite",
        )
    return torch.dot(second, first) / denominator


def _normalized_backward_residual(
    linear_term: Tensor, correction_term: Tensor, field: Tensor
) -> tuple[Tensor, float]:
    residual = linear_term + correction_term + field
    scale = (
        float(torch.linalg.vector_norm(linear_term))
        + float(torch.linalg.vector_norm(correction_term))
        + float(torch.linalg.vector_norm(field))
    )
    denominator = max(scale, torch.finfo(field.dtype).tiny)
    return residual, float(torch.linalg.vector_norm(residual)) / denominator


def rn_direction(
    geometry: PullbackGeometry,
    z: Tensor,
    datum: Tensor,
    *,
    q: Tensor | None = None,
    jacobian: Tensor | None = None,
    settings: OperatorSettings = OperatorSettings(),
) -> RNDirectionResult:
    """Solve ``Jq a = -q`` with explicit rank and residual checks."""

    value = _coordinate_vector(z)
    try:
        coefficients = (
            rn_coefficients(geometry, value, datum, create_graph=False)
            if q is None
            else torch.as_tensor(q, dtype=value.dtype, device=value.device)
        ).detach()
        Jq = (
            rn_jacobian(geometry, value, datum)
            if jacobian is None
            else torch.as_tensor(
                jacobian, dtype=value.dtype, device=value.device
            )
        ).detach()
    except OperatorFailure as exc:
        empty = torch.zeros(
            (value.numel(), value.numel()), dtype=value.dtype, device=value.device
        )
        diagnostics = matrix_diagnostics(empty, settings)
        return RNDirectionResult(
            exc.status, str(exc), None, torch.zeros_like(value), empty, diagnostics
        )
    diagnostics = matrix_diagnostics(Jq, settings)
    if not _is_finite(coefficients, Jq):
        return RNDirectionResult(
            "nonfinite", "q or Jq is non-finite", None, coefficients, Jq, diagnostics
        )
    if diagnostics.rank != value.numel():
        return RNDirectionResult(
            "rn_direction_failed",
            "Jq is singular or numerically rank deficient",
            None,
            coefficients,
            Jq,
            diagnostics,
        )
    try:
        direction = torch.linalg.solve(Jq, -coefficients)
    except RuntimeError as exc:
        return RNDirectionResult(
            "rn_direction_failed",
            f"the Jq solve failed: {exc}",
            None,
            coefficients,
            Jq,
            diagnostics,
        )
    residual = Jq @ direction + coefficients
    scale = max(
        float(torch.linalg.vector_norm(Jq @ direction))
        + float(torch.linalg.vector_norm(coefficients)),
        torch.finfo(value.dtype).tiny,
    )
    relative = float(torch.linalg.vector_norm(residual)) / scale
    tolerance = _effective_tolerance(
        value, settings.linear_solve_relative_tolerance
    )
    if not _is_finite(direction, residual) or relative > tolerance:
        return RNDirectionResult(
            "direction_residual_failed",
            "the RN direction failed its normalized backward-residual check",
            None,
            coefficients,
            Jq,
            diagnostics,
            _detached(residual),
            relative,
        )
    return RNDirectionResult(
        "success",
        "the exact RN direction passed all checks",
        _detached(direction),
        _detached(coefficients),
        _detached(Jq),
        diagnostics,
        _detached(residual),
        relative,
    )


def exact_projected_nullspace_irn_direction(
    geometry: PullbackGeometry,
    z: Tensor,
    datum: Tensor,
    *,
    projected: ProjectedQuantities | None = None,
    jacobian: Tensor | None = None,
    settings: OperatorSettings = OperatorSettings(),
) -> ExactIRNDirectionResult:
    r"""Compute the exact IRN direction by projected-nullspace reduction.

    With ``J=Jxi`` and nonzero ``xi``, an exact direction must lie in the
    kernel of ``Q_perp^T J``.  When this kernel is one-dimensional, its unit
    generator ``u`` obeys ``Ju=beta*xi`` and the exact direction is

    ``a = -u / (beta + c_z(u))``.
    """

    value = _coordinate_vector(z)
    diagnostics = ExactIRNDiagnostics()
    try:
        quantities = (
            projected_quantities(
                geometry,
                value,
                datum,
                create_graph=False,
                settings=settings,
            )
            if projected is None
            else projected
        )
        diagnostics = replace(
            diagnostics, gram_diagnostics=quantities.gram_diagnostics
        )
        xi = quantities.xi.detach()
        Jxi = (
            projected_jacobian(geometry, value, datum, settings=settings)
            if jacobian is None
            else torch.as_tensor(
                jacobian, dtype=value.dtype, device=value.device
            )
        ).detach()
    except OperatorFailure as exc:
        if isinstance(exc.diagnostics, MatrixDiagnostics):
            diagnostics = replace(
                diagnostics, gram_diagnostics=exc.diagnostics
            )
        return ExactIRNDirectionResult(
            exc.status,
            str(exc),
            None,
            torch.zeros_like(value),
            torch.zeros(
                (value.numel(), value.numel()),
                dtype=value.dtype,
                device=value.device,
            ),
            diagnostics,
        )
    if Jxi.shape != (value.numel(), value.numel()):
        return ExactIRNDirectionResult(
            "invalid_shape",
            "Jxi must be square with the coordinate dimension",
            None,
            xi,
            Jxi,
            diagnostics,
        )
    if not _is_finite(xi, Jxi):
        return ExactIRNDirectionResult(
            "nonfinite", "xi or Jxi is non-finite", None, xi, Jxi, diagnostics
        )
    xi_norm = float(torch.linalg.vector_norm(xi))
    if xi_norm <= settings.stationarity_tolerance:
        return ExactIRNDirectionResult(
            "stationary",
            "xi satisfies the stationarity tolerance; no direction is required",
            None,
            _detached(xi),
            _detached(Jxi),
            diagnostics,
        )

    dimension = value.numel()
    if dimension == 1:
        Q_perp_t = torch.empty((0, 1), dtype=value.dtype, device=value.device)
        transverse_matrix = torch.empty(
            (0, 1), dtype=value.dtype, device=value.device
        )
        null_vector = torch.ones_like(value)
    else:
        _, _, Vh_xi = torch.linalg.svd(
            xi.reshape(1, -1), full_matrices=True
        )
        Q_perp_t = Vh_xi[1:, :]
        transverse_matrix = Q_perp_t @ Jxi
        _, _, Vh_transverse = torch.linalg.svd(
            transverse_matrix, full_matrices=True
        )
        null_vector = Vh_transverse[-1, :]
    transverse_diagnostics = matrix_diagnostics(transverse_matrix, settings)
    diagnostics = replace(
        diagnostics,
        transverse_basis=_detached(Q_perp_t.transpose(0, 1)),
        transverse_matrix=_detached(transverse_matrix),
        transverse_matrix_diagnostics=transverse_diagnostics,
        null_vector=_detached(null_vector),
    )
    expected_rank = dimension - 1
    if (
        transverse_diagnostics.rank != expected_rank
        or transverse_diagnostics.nullity != 1
    ):
        return ExactIRNDirectionResult(
            "exact_irn_transverse_rank_deficient",
            "Q_perp^T Jxi does not have the required one-dimensional kernel",
            None,
            _detached(xi),
            _detached(Jxi),
            diagnostics,
        )

    j_null = Jxi @ null_vector
    beta_tensor = torch.dot(xi, j_null) / torch.dot(xi, xi)
    collinearity = float(torch.linalg.vector_norm(Q_perp_t @ j_null))
    leakage_tensor = j_null - beta_tensor * xi
    leakage = float(torch.linalg.vector_norm(leakage_tensor))
    leakage_scale = max(
        float(torch.linalg.vector_norm(j_null))
        + abs(float(beta_tensor)) * xi_norm,
        torch.finfo(value.dtype).tiny,
    )
    relative_leakage = leakage / leakage_scale
    transverse_tolerance = _effective_tolerance(
        value, settings.transverse_relative_tolerance
    )
    diagnostics = replace(
        diagnostics,
        j_null_vector=_detached(j_null),
        beta=float(beta_tensor),
        perpendicular_collinearity_residual=collinearity,
        transverse_leakage=leakage,
        relative_transverse_leakage=relative_leakage,
        effective_transverse_tolerance=transverse_tolerance,
    )
    if not _is_finite(j_null, beta_tensor, leakage_tensor) or (
        relative_leakage > transverse_tolerance
    ):
        return ExactIRNDirectionResult(
            "direction_residual_failed",
            "the null direction is not numerically longitudinal to xi",
            None,
            _detached(xi),
            _detached(Jxi),
            diagnostics,
        )

    try:
        correction_u = iso_correction(geometry, value, null_vector)
    except OperatorFailure as exc:
        return ExactIRNDirectionResult(
            exc.status,
            str(exc),
            None,
            _detached(xi),
            _detached(Jxi),
            diagnostics,
        )
    denominator_tensor = beta_tensor + correction_u
    cancellation_scale = abs(float(beta_tensor)) + abs(float(correction_u))
    relative_cancellation = abs(float(denominator_tensor)) / max(
        cancellation_scale, torch.finfo(value.dtype).tiny
    )
    longitudinal_tolerance = _effective_tolerance(
        value, settings.longitudinal_relative_tolerance
    )
    diagnostics = replace(
        diagnostics,
        correction_null_vector=float(correction_u),
        longitudinal_denominator=float(denominator_tensor),
        relative_denominator_cancellation=relative_cancellation,
    )
    if (
        not _is_finite(correction_u, denominator_tensor)
        or abs(float(denominator_tensor))
        <= settings.longitudinal_absolute_tolerance
        or relative_cancellation <= longitudinal_tolerance
    ):
        return ExactIRNDirectionResult(
            "exact_irn_longitudinal_singular",
            "beta+c_z(u) is zero or numerically cancelled",
            None,
            _detached(xi),
            _detached(Jxi),
            diagnostics,
        )

    scale = -1.0 / denominator_tensor
    direction = scale * null_vector
    correction_direction = scale * correction_u
    direction_norm = float(torch.linalg.vector_norm(direction))
    linear_term = Jxi @ direction
    correction_term = correction_direction * xi
    residual, relative_residual = _normalized_backward_residual(
        linear_term, correction_term, xi
    )
    direction_tolerance = _effective_tolerance(
        value, settings.direction_relative_tolerance
    )
    diagnostics = replace(
        diagnostics,
        correction_direction=float(correction_direction),
        direction_norm=direction_norm,
        backward_residual=_detached(residual),
        relative_backward_residual=relative_residual,
        effective_direction_tolerance=direction_tolerance,
    )
    if (
        not _is_finite(direction, residual)
        or direction_norm > settings.maximum_direction_norm
        or relative_residual > direction_tolerance
    ):
        return ExactIRNDirectionResult(
            "direction_residual_failed",
            "the exact IRN direction failed its full homogeneous residual check",
            None,
            _detached(xi),
            _detached(Jxi),
            diagnostics,
        )
    return ExactIRNDirectionResult(
        "success",
        "the projected-nullspace exact IRN direction passed all checks",
        _detached(direction),
        _detached(xi),
        _detached(Jxi),
        diagnostics,
    )


def split_irn_direction(
    geometry: PullbackGeometry,
    z: Tensor,
    datum: Tensor,
    *,
    projected: ProjectedQuantities | None = None,
    jacobian: Tensor | None = None,
    settings: OperatorSettings = OperatorSettings(),
) -> SplitIRNDirectionResult:
    """Compute the restricted split formula, with no fallback."""

    value = _coordinate_vector(z)
    try:
        quantities = (
            projected_quantities(
                geometry,
                value,
                datum,
                create_graph=False,
                settings=settings,
            )
            if projected is None
            else projected
        )
        xi = quantities.xi.detach()
        Jxi = (
            projected_jacobian(geometry, value, datum, settings=settings)
            if jacobian is None
            else torch.as_tensor(
                jacobian, dtype=value.dtype, device=value.device
            )
        ).detach()
    except OperatorFailure as exc:
        empty = torch.zeros(
            (value.numel(), value.numel()), dtype=value.dtype, device=value.device
        )
        matrix = matrix_diagnostics(empty, settings)
        return SplitIRNDirectionResult(
            exc.status,
            str(exc),
            None,
            None,
            None,
            None,
            torch.zeros_like(value),
            empty,
            matrix,
        )
    matrix = matrix_diagnostics(Jxi, settings)
    if not _is_finite(xi, Jxi):
        return SplitIRNDirectionResult(
            "nonfinite",
            "xi or Jxi is non-finite",
            None,
            None,
            None,
            None,
            xi,
            Jxi,
            matrix,
        )
    if matrix.rank != value.numel():
        return SplitIRNDirectionResult(
            "split_jacobian_singular",
            "Jxi is singular or numerically rank deficient",
            None,
            None,
            None,
            None,
            _detached(xi),
            _detached(Jxi),
            matrix,
        )
    try:
        a0 = torch.linalg.solve(Jxi, -xi)
        correction_a0 = iso_correction(geometry, value, a0)
    except RuntimeError as exc:
        return SplitIRNDirectionResult(
            "split_jacobian_singular",
            f"the split Jxi solve failed: {exc}",
            None,
            None,
            None,
            None,
            _detached(xi),
            _detached(Jxi),
            matrix,
        )
    except OperatorFailure as exc:
        return SplitIRNDirectionResult(
            exc.status,
            str(exc),
            None,
            _detached(a0),
            None,
            None,
            _detached(xi),
            _detached(Jxi),
            matrix,
        )
    denominator_tensor = 1.0 - correction_a0
    relative_cancellation = abs(float(denominator_tensor)) / max(
        1.0 + abs(float(correction_a0)), torch.finfo(value.dtype).tiny
    )
    longitudinal_tolerance = _effective_tolerance(
        value, settings.longitudinal_relative_tolerance
    )
    if (
        not _is_finite(a0, correction_a0, denominator_tensor)
        or abs(float(denominator_tensor))
        <= settings.longitudinal_absolute_tolerance
        or relative_cancellation <= longitudinal_tolerance
    ):
        return SplitIRNDirectionResult(
            "split_denominator_singular",
            "1-c_z(a0) is zero or numerically cancelled",
            None,
            _detached(a0),
            float(correction_a0),
            float(denominator_tensor),
            _detached(xi),
            _detached(Jxi),
            matrix,
        )
    direction = a0 / denominator_tensor
    correction_direction = correction_a0 / denominator_tensor
    linear_term = Jxi @ direction
    correction_term = correction_direction * xi
    residual, relative_residual = _normalized_backward_residual(
        linear_term, correction_term, xi
    )
    tolerance = _effective_tolerance(
        value, settings.direction_relative_tolerance
    )
    if not _is_finite(direction, residual) or relative_residual > tolerance:
        return SplitIRNDirectionResult(
            "direction_residual_failed",
            "the split direction failed the full homogeneous residual check",
            None,
            _detached(a0),
            float(correction_a0),
            float(denominator_tensor),
            _detached(xi),
            _detached(Jxi),
            matrix,
            _detached(residual),
            relative_residual,
        )
    return SplitIRNDirectionResult(
        "success",
        "the split IRN direction passed all checks",
        _detached(direction),
        _detached(a0),
        float(correction_a0),
        float(denominator_tensor),
        _detached(xi),
        _detached(Jxi),
        matrix,
        _detached(residual),
        relative_residual,
    )


def cross_check_exact_and_split(
    exact: ExactIRNDirectionResult,
    split: SplitIRNDirectionResult,
    *,
    relative_tolerance: float = 1e-9,
) -> DirectionCrossCheck:
    """Compare two successful exact formulas without substituting either one."""

    if not exact.succeeded or not split.succeeded:
        return DirectionCrossCheck(
            "unavailable",
            "both direction constructions must succeed before comparison",
            False,
            None,
            None,
            relative_tolerance,
        )
    assert exact.direction is not None
    assert split.direction is not None
    difference = float(torch.linalg.vector_norm(exact.direction - split.direction))
    scale = max(
        float(torch.linalg.vector_norm(exact.direction)),
        float(torch.linalg.vector_norm(split.direction)),
        torch.finfo(exact.direction.dtype).tiny,
    )
    relative = difference / scale
    tolerance = _effective_tolerance(exact.direction, relative_tolerance)
    passed = relative <= tolerance
    return DirectionCrossCheck(
        "success" if passed else "mismatch",
        "exact and split directions agree" if passed else "direction formulas disagree",
        passed,
        difference,
        relative,
        tolerance,
    )
