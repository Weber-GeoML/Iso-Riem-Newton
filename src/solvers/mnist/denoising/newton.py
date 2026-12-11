"""Pure full-step Newton suffixes and one-step readiness probes for MNIST.

This module deliberately contains no Armijo logic.  Pure RN, exact IRN and
split IRN run until the common ambient residual ``||U xi||`` reaches the
configured tolerance or an explicit method-specific failure occurs.  The
contraction probe is a separate primitive and is never consulted by a pure
run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import math
import time
from typing import Any

import torch

from .descent import DescentCosts
from .geometry import (
    IsoExpFailure,
    IsoExpSettings,
    MNISTPullbackAffineSubspace,
)
from .operators import (
    DirectionCrossCheck,
    ExactIRNDiagnostics,
    MatrixDiagnostics,
    OperatorFailure,
    OperatorSettings,
    ProjectedQuantities,
    RNDirectionResult,
    SplitIRNDirectionResult,
    cross_check_exact_and_split,
    exact_projected_nullspace_irn_direction,
    projected_jacobian,
    projected_quantities,
    rn_direction,
    rn_jacobian,
    split_irn_direction,
)
from .settings import NewtonSettings
from .robust_irn import (CONSISTENT64_RETRY_V1, CONSISTENT64_RETRY_V2, IRN_SOLVER_MODES, ORIENTATION_FAILURE,
    fresh_direction_certificate, fresh_endpoint_certificate, precision_limited_iso_failure,
    frozen_iso_settings, frozen_operator_settings, lift_chart_to64, tensor_identity)


Tensor = torch.Tensor

RN = "rn"
IRN_EXACT = "irn_exact"
IRN_SPLIT = "irn_split"
NEWTON_METHODS = (RN, IRN_EXACT, IRN_SPLIT)

ITERATION_CAP_REACHED = "iteration_cap_reached"
TERMINAL_CONVERGED = "converged"
TERMINAL_INCONCLUSIVE = "inconclusive"
TERMINAL_FAILED = "failed"


def classify_newton_terminal_status(status: str) -> str:
    """Classify a pure Newton terminal status without erasing its precise cause.

    ``max_iter`` is accepted only for compatibility with already-serialized
    Newton results.  New runs report ``iteration_cap_reached``.
    """

    if status == "residual_tolerance":
        return TERMINAL_CONVERGED
    if status in {ITERATION_CAP_REACHED, "max_iter"}:
        return TERMINAL_INCONCLUSIVE
    return TERMINAL_FAILED


@dataclass(frozen=True)
class NewtonSuffixCosts:
    """High-level suffix work, kept separate from a supplied PG prefix."""

    projected_quantities_evaluations: int
    objective_evaluations: int
    jq_evaluations: int
    jxi_evaluations: int
    rn_direction_solves: int
    exact_irn_direction_solves: int
    split_irn_direction_solves: int
    split_cross_checks: int
    iso_exp_evaluations: int
    iso_scale_iterations: int
    valid_trial_evaluations: int
    accepted_steps: int
    failed_steps: int
    probe_evaluations: int
    probe_contraction_failures: int
    wall_time_seconds: float


@dataclass(frozen=True)
class MatrixDiagnosticsRecord:
    """Deeply immutable snapshot of one matrix SVD/rank decision."""

    singular_values: tuple[float, ...]
    rank: int
    nullity: int
    sigma_max: float
    sigma_min: float
    condition: float
    rank_tolerance: float


@dataclass(frozen=True)
class RNDiagnosticsRecord:
    matrix: MatrixDiagnosticsRecord
    backward_residual: tuple[float, ...] | None
    relative_backward_residual: float | None


@dataclass(frozen=True)
class ExactIRNDiagnosticsRecord:
    gram: MatrixDiagnosticsRecord | None
    transverse_matrix: MatrixDiagnosticsRecord | None
    beta: float | None
    correction_null_vector: float | None
    longitudinal_denominator: float | None
    relative_denominator_cancellation: float | None
    perpendicular_collinearity_residual: float | None
    transverse_leakage: float | None
    relative_transverse_leakage: float | None
    correction_direction: float | None
    direction_norm: float | None
    backward_residual: tuple[float, ...] | None
    relative_backward_residual: float | None
    effective_transverse_tolerance: float | None
    effective_direction_tolerance: float | None


@dataclass(frozen=True)
class SplitIRNDiagnosticsRecord:
    matrix: MatrixDiagnosticsRecord
    a0: tuple[float, ...] | None
    correction_a0: float | None
    denominator: float | None
    backward_residual: tuple[float, ...] | None
    relative_backward_residual: float | None


@dataclass(frozen=True)
class SplitCrossCheckRecord:
    status: str
    message: str
    passed: bool
    difference_norm: float | None
    relative_difference: float | None
    tolerance: float


@dataclass
class _CostCounter:
    projected_quantities_evaluations: int = 0
    objective_evaluations: int = 0
    jq_evaluations: int = 0
    jxi_evaluations: int = 0
    rn_direction_solves: int = 0
    exact_irn_direction_solves: int = 0
    split_irn_direction_solves: int = 0
    split_cross_checks: int = 0
    iso_exp_evaluations: int = 0
    iso_scale_iterations: int = 0
    valid_trial_evaluations: int = 0
    accepted_steps: int = 0
    failed_steps: int = 0
    probe_evaluations: int = 0
    probe_contraction_failures: int = 0
    _started_at: float = field(default_factory=time.perf_counter, repr=False)
    _fresh_irn_certificate: bool = field(default=False, repr=False)
    _fresh_endpoint_certificate: bool = field(default=False, repr=False)
    _capture_endpoint_failure: bool = field(default=False, repr=False)
    _iteration: int | None = field(default=None, repr=False)
    _precision_events: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def snapshot(self) -> NewtonSuffixCosts:
        return NewtonSuffixCosts(
            projected_quantities_evaluations=self.projected_quantities_evaluations,
            objective_evaluations=self.objective_evaluations,
            jq_evaluations=self.jq_evaluations,
            jxi_evaluations=self.jxi_evaluations,
            rn_direction_solves=self.rn_direction_solves,
            exact_irn_direction_solves=self.exact_irn_direction_solves,
            split_irn_direction_solves=self.split_irn_direction_solves,
            split_cross_checks=self.split_cross_checks,
            iso_exp_evaluations=self.iso_exp_evaluations,
            iso_scale_iterations=self.iso_scale_iterations,
            valid_trial_evaluations=self.valid_trial_evaluations,
            accepted_steps=self.accepted_steps,
            failed_steps=self.failed_steps,
            probe_evaluations=self.probe_evaluations,
            probe_contraction_failures=self.probe_contraction_failures,
            wall_time_seconds=time.perf_counter() - self._started_at,
        )


@dataclass(frozen=True)
class NewtonIteration:
    iteration: int
    event: str
    z: tuple[float, ...]
    x: tuple[float, ...]
    objective: float
    common_residual: float
    q_norm: float
    xi_norm: float
    direction_status: str | None
    direction_message: str | None
    direction: tuple[float, ...] | None
    direction_norm: float | None
    direction_relative_backward_residual: float | None
    rn_diagnostics: RNDiagnosticsRecord | None
    exact_irn_diagnostics: ExactIRNDiagnosticsRecord | None
    split_diagnostics: SplitIRNDiagnosticsRecord | None
    split_cross_check: SplitCrossCheckRecord | None
    trial_z: tuple[float, ...] | None
    trial_x: tuple[float, ...] | None
    trial_objective: float | None
    trial_common_residual: float | None
    quadratic_ratio: float | None
    observed_order: float | None
    iso_scale: float | None
    split_status: str | None
    split_cross_check_status: str | None
    split_relative_difference: float | None
    error: str | None


@dataclass(frozen=True)
class NewtonRunResult:
    method: str
    status: str
    message: str
    num_steps: int
    z_start: Tensor
    z_final: Tensor
    x_final: Tensor
    objective_final: float
    common_residual_final: float
    history: tuple[NewtonIteration, ...]
    prefix_costs: DescentCosts | None
    suffix_costs: NewtonSuffixCosts
    split_cross_check_requested: bool
    precision_events: tuple[dict[str, Any], ...] = ()

    @property
    def reached_common_tolerance(self) -> bool:
        return self.status == "residual_tolerance"

    @property
    def terminal_classification(self) -> str:
        """Return ``converged``, ``inconclusive`` or ``failed``."""

        return classify_newton_terminal_status(self.status)


@dataclass(frozen=True)
class NewtonProbeResult:
    method: str
    status: str
    message: str
    passed: bool
    contraction_factor: float
    contraction_ratio: float | None
    z_start: Tensor
    z_trial: Tensor | None
    residual_start: float
    residual_trial: float | None
    iteration: NewtonIteration | None
    prefix_costs: DescentCosts | None
    suffix_costs: NewtonSuffixCosts


@dataclass(frozen=True)
class _State:
    z: Tensor
    quantities: ProjectedQuantities
    objective: float
    common_residual: float
    q_norm: float
    xi_norm: float


@dataclass(frozen=True)
class _DirectionAttempt:
    status: str
    message: str
    direction: Tensor | None
    relative_backward_residual: float | None
    rn_diagnostics: RNDiagnosticsRecord | None = None
    exact_irn_diagnostics: ExactIRNDiagnosticsRecord | None = None
    split_diagnostics: SplitIRNDiagnosticsRecord | None = None
    split_cross_check: SplitCrossCheckRecord | None = None
    split_status: str | None = None
    split_cross_check_status: str | None = None
    split_relative_difference: float | None = None


@dataclass(frozen=True)
class _UpdateAttempt:
    status: str
    message: str
    z_trial: Tensor | None
    iso_scale: float | None


def _as_tuple(value: Tensor) -> tuple[float, ...]:
    return tuple(float(item) for item in value.detach().cpu().reshape(-1))


def _matrix_record(value: MatrixDiagnostics) -> MatrixDiagnosticsRecord:
    return MatrixDiagnosticsRecord(
        singular_values=_as_tuple(value.singular_values),
        rank=value.rank,
        nullity=value.nullity,
        sigma_max=value.sigma_max,
        sigma_min=value.sigma_min,
        condition=value.condition,
        rank_tolerance=value.rank_tolerance,
    )


def _rn_record(value: RNDirectionResult) -> RNDiagnosticsRecord:
    return RNDiagnosticsRecord(
        matrix=_matrix_record(value.matrix),
        backward_residual=None
        if value.backward_residual is None
        else _as_tuple(value.backward_residual),
        relative_backward_residual=value.relative_backward_residual,
    )


def _exact_record(value: ExactIRNDiagnostics) -> ExactIRNDiagnosticsRecord:
    return ExactIRNDiagnosticsRecord(
        gram=None
        if value.gram_diagnostics is None
        else _matrix_record(value.gram_diagnostics),
        transverse_matrix=None
        if value.transverse_matrix_diagnostics is None
        else _matrix_record(value.transverse_matrix_diagnostics),
        beta=value.beta,
        correction_null_vector=value.correction_null_vector,
        longitudinal_denominator=value.longitudinal_denominator,
        relative_denominator_cancellation=(
            value.relative_denominator_cancellation
        ),
        perpendicular_collinearity_residual=(
            value.perpendicular_collinearity_residual
        ),
        transverse_leakage=value.transverse_leakage,
        relative_transverse_leakage=value.relative_transverse_leakage,
        correction_direction=value.correction_direction,
        direction_norm=value.direction_norm,
        backward_residual=None
        if value.backward_residual is None
        else _as_tuple(value.backward_residual),
        relative_backward_residual=value.relative_backward_residual,
        effective_transverse_tolerance=value.effective_transverse_tolerance,
        effective_direction_tolerance=value.effective_direction_tolerance,
    )


def _split_record(value: SplitIRNDirectionResult) -> SplitIRNDiagnosticsRecord:
    return SplitIRNDiagnosticsRecord(
        matrix=_matrix_record(value.matrix),
        a0=None if value.a0 is None else _as_tuple(value.a0),
        correction_a0=value.correction_a0,
        denominator=value.denominator,
        backward_residual=None
        if value.backward_residual is None
        else _as_tuple(value.backward_residual),
        relative_backward_residual=value.relative_backward_residual,
    )


def _cross_check_record(value: DirectionCrossCheck) -> SplitCrossCheckRecord:
    return SplitCrossCheckRecord(
        status=value.status,
        message=value.message,
        passed=value.passed,
        difference_norm=value.difference_norm,
        relative_difference=value.relative_difference,
        tolerance=value.tolerance,
    )


def _norm(value: Tensor) -> float:
    work = value.detach().reshape(-1)
    if work.dtype in (torch.float16, torch.bfloat16, torch.float32):
        work = work.to(dtype=torch.float64)
    return float(torch.linalg.vector_norm(work))


def _objective(residual: Tensor) -> float:
    work = residual.detach().reshape(-1)
    if work.dtype in (torch.float16, torch.bfloat16, torch.float32):
        work = work.to(dtype=torch.float64)
    return float(0.5 * torch.dot(work, work))


def _coordinate(z: Tensor) -> Tensor:
    value = torch.as_tensor(z)
    if value.ndim != 1 or not value.is_floating_point():
        raise ValueError("z must be a one-dimensional floating-point tensor")
    return value.detach().clone()


def _validate_escape_radius(value: float | None) -> None:
    if value is not None and (not math.isfinite(value) or value <= 0.0):
        raise ValueError("escape_radius must be finite and positive, or None")


def _escaped(z: Tensor, x: Tensor | None, radius: float | None) -> bool:
    if radius is None:
        return False
    return _norm(z) > radius or (x is not None and _norm(x) > radius)


def _evaluate_state(
    geometry: Any,
    datum: Tensor,
    z: Tensor,
    *,
    operator_settings: OperatorSettings,
    costs: _CostCounter,
) -> _State:
    costs.projected_quantities_evaluations += 1
    quantities = projected_quantities(
        geometry,
        z,
        datum,
        create_graph=False,
        settings=operator_settings,
    )
    costs.objective_evaluations += 1
    objective = _objective(quantities.residual)
    common_residual = _norm(quantities.U @ quantities.xi)
    q_norm = _norm(quantities.q)
    xi_norm = _norm(quantities.xi)
    scalars = (objective, common_residual, q_norm, xi_norm)
    tensors = (
        z,
        quantities.x,
        quantities.U,
        quantities.G,
        quantities.q,
        quantities.xi,
    )
    if not all(math.isfinite(value) for value in scalars) or not all(
        bool(torch.isfinite(value).all()) for value in tensors
    ):
        raise OperatorFailure("nonfinite", "the Newton state is non-finite")
    return _State(
        z=z.detach().clone(),
        quantities=quantities,
        objective=objective,
        common_residual=common_residual,
        q_norm=q_norm,
        xi_norm=xi_norm,
    )


def _direction_attempt(
    method: str,
    geometry: Any,
    datum: Tensor,
    state: _State,
    *,
    operator_settings: OperatorSettings,
    cross_check_split: bool,
    costs: _CostCounter,
) -> _DirectionAttempt:
    if method == RN:
        costs.jq_evaluations += 1
        try:
            Jq = rn_jacobian(geometry, state.z, datum)
        except OperatorFailure as exc:
            return _DirectionAttempt(exc.status, str(exc), None, None)
        costs.rn_direction_solves += 1
        result = rn_direction(
            geometry,
            state.z,
            datum,
            q=state.quantities.q,
            jacobian=Jq,
            settings=operator_settings,
        )
        return _DirectionAttempt(
            result.status,
            result.message,
            result.direction,
            result.relative_backward_residual,
            rn_diagnostics=_rn_record(result),
        )

    costs.jxi_evaluations += 1
    try:
        Jxi = projected_jacobian(
            geometry,
            state.z,
            datum,
            settings=operator_settings,
        )
    except OperatorFailure as exc:
        return _DirectionAttempt(exc.status, str(exc), None, None)

    if method == IRN_SPLIT:
        costs.split_irn_direction_solves += 1
        split = split_irn_direction(
            geometry,
            state.z,
            datum,
            projected=state.quantities,
            jacobian=Jxi,
            settings=operator_settings,
        )
        return _DirectionAttempt(
            split.status,
            split.message,
            split.direction,
            split.relative_backward_residual,
            split_diagnostics=_split_record(split),
            split_status=split.status,
        )

    costs.exact_irn_direction_solves += 1
    exact = exact_projected_nullspace_irn_direction(
        geometry,
        state.z,
        datum,
        projected=state.quantities,
        jacobian=Jxi,
        settings=operator_settings,
    )
    if costs._fresh_irn_certificate and exact.status == "success":
        try:
            certificate = fresh_direction_certificate(
                geometry, state.z, state.quantities, exact, operator_settings, torch.float32,
            )
        except (OperatorFailure, RuntimeError, ValueError) as exc:
            certificate = {"kind": "coherent64_direction_certificate", "passed": False,
                "arithmetic_dtype": "float64", "error": str(exc)}
        costs._precision_events.append({**certificate, "iteration": costs._iteration if costs._iteration is not None else costs.exact_irn_direction_solves - 1})
        if not certificate["passed"]:
            return _DirectionAttempt(
                "direction_residual_failed", "the coherent64 IRN fresh full-equation certificate failed",
                None, certificate.get("fresh_full_relative"),
                exact_irn_diagnostics=_exact_record(exact.diagnostics),
            )
    split_status: str | None = None
    check_status: str | None = None
    relative_difference: float | None = None
    split_diagnostics: SplitIRNDiagnosticsRecord | None = None
    check_record: SplitCrossCheckRecord | None = None
    if cross_check_split:
        # The exact and split candidates intentionally receive the same Jxi.
        costs.split_irn_direction_solves += 1
        split = split_irn_direction(
            geometry,
            state.z,
            datum,
            projected=state.quantities,
            jacobian=Jxi,
            settings=operator_settings,
        )
        costs.split_cross_checks += 1
        check = cross_check_exact_and_split(exact, split)
        split_diagnostics = _split_record(split)
        check_record = _cross_check_record(check)
        split_status = split.status
        check_status = check.status
        relative_difference = check.relative_difference
    return _DirectionAttempt(
        exact.status,
        exact.message,
        exact.direction,
        exact.diagnostics.relative_backward_residual,
        exact_irn_diagnostics=_exact_record(exact.diagnostics),
        split_diagnostics=split_diagnostics,
        split_cross_check=check_record,
        split_status=split_status,
        split_cross_check_status=check_status,
        split_relative_difference=relative_difference,
    )


def _full_update(
    method: str,
    geometry: Any,
    state: _State,
    direction: Tensor,
    *,
    iso_exp_settings: IsoExpSettings | None,
    costs: _CostCounter,
    irn_update_map: str = "iso_exp",
) -> _UpdateAttempt:
    if method == RN or irn_update_map == "exp":
        z_trial = state.z + direction
        if not bool(torch.isfinite(z_trial).all()):
            return _UpdateAttempt(
                "nonfinite", ("the RN update is non-finite" if method == RN else "the IRN ordinary Exp update is non-finite"), None, None
            )
        return _UpdateAttempt(
            "success", ("the full RN coordinate update is valid" if method == RN else "the full IRN ordinary Exp update is valid"), z_trial.detach(), None
        )
    costs.iso_exp_evaluations += 1
    try:
        if isinstance(geometry, MNISTPullbackAffineSubspace):
            update = geometry.iso_exp(
                state.z,
                direction,
                iso_exp_settings,
                point_at_z=state.quantities.x,
                frame_at_z=state.quantities.U,
            )
        else:
            update = geometry.iso_exp(state.z, direction, iso_exp_settings)
    except (RuntimeError, ValueError) as exc:
        if isinstance(exc, IsoExpFailure):
            costs.iso_scale_iterations += exc.iso_scale_iterations
            if (costs._capture_endpoint_failure and isinstance(geometry, MNISTPullbackAffineSubspace)
                    and geometry.dtype == direction.dtype == state.z.dtype == torch.float32
                    and geometry.device.type == "cpu" and precision_limited_iso_failure(str(exc))):
                costs._precision_events.append({"kind": "native32_iso_exp_precision_failure",
                    "iteration": costs._iteration, "message": str(exc),
                    "native_target_length": float(torch.linalg.vector_norm(state.quantities.U @ direction)),
                    "native_direction": tensor_identity(direction), "native_coordinate": tensor_identity(state.z),
                    "num_bisections": exc.num_bisections, "num_doublings": exc.num_doublings})
        return _UpdateAttempt(
            "iso_exp_failed", f"the full IRN iso-exp failed: {exc}", None, None
        )
    costs.iso_scale_iterations += int(update.iso_scale_iterations)
    if costs._fresh_endpoint_certificate:
        try:
            certificate = fresh_endpoint_certificate(geometry, state.z, direction, update,
                IsoExpSettings() if iso_exp_settings is None else iso_exp_settings)
        except (RuntimeError, ValueError, TypeError) as exc:
            costs._precision_events.append({"kind": "coherent64_endpoint_certificate", "passed": False,
                "iteration": costs._iteration, "error": str(exc)})
            return _UpdateAttempt("iso_exp_failed", str(exc), None, None)
        costs._precision_events.append({**certificate, "iteration": costs._iteration})
    z_trial = update.z_next.detach()
    iso_scale = float(update.lambda_estimate)
    if not bool(torch.isfinite(z_trial).all()) or not math.isfinite(iso_scale):
        return _UpdateAttempt(
            "nonfinite",
            "the IRN iso-exp returned a non-finite point or scale",
            None,
            None,
        )
    return _UpdateAttempt(
        "success",
        "the full IRN iso-exp update is valid",
        z_trial,
        iso_scale,
    )


def _rate_diagnostics(
    previous_residual: float | None,
    current_residual: float,
    next_residual: float,
) -> tuple[float | None, float | None]:
    quadratic_ratio = None
    if current_residual > 0.0 and math.isfinite(next_residual):
        value = next_residual / current_residual**2
        if math.isfinite(value):
            quadratic_ratio = value
    observed_order = None
    if (
        previous_residual is not None
        and previous_residual > 0.0
        and current_residual > 0.0
        and next_residual > 0.0
    ):
        denominator = math.log(current_residual / previous_residual)
        numerator = math.log(next_residual / current_residual)
        if denominator != 0.0:
            value = numerator / denominator
            if math.isfinite(value):
                observed_order = value
    return quadratic_ratio, observed_order


def _record_without_trial(
    iteration: int,
    state: _State,
    *,
    event: str,
    direction: _DirectionAttempt | None = None,
    update: _UpdateAttempt | None = None,
    error: str | None = None,
) -> NewtonIteration:
    return NewtonIteration(
        iteration=iteration,
        event=event,
        z=_as_tuple(state.z),
        x=_as_tuple(state.quantities.x),
        objective=state.objective,
        common_residual=state.common_residual,
        q_norm=state.q_norm,
        xi_norm=state.xi_norm,
        direction_status=None if direction is None else direction.status,
        direction_message=None if direction is None else direction.message,
        direction=None
        if direction is None or direction.direction is None
        else _as_tuple(direction.direction),
        direction_norm=None
        if direction is None or direction.direction is None
        else _norm(direction.direction),
        direction_relative_backward_residual=None
        if direction is None
        else direction.relative_backward_residual,
        rn_diagnostics=None if direction is None else direction.rn_diagnostics,
        exact_irn_diagnostics=None
        if direction is None
        else direction.exact_irn_diagnostics,
        split_diagnostics=None
        if direction is None
        else direction.split_diagnostics,
        split_cross_check=None
        if direction is None
        else direction.split_cross_check,
        trial_z=None
        if update is None or update.z_trial is None
        else _as_tuple(update.z_trial),
        trial_x=None,
        trial_objective=None,
        trial_common_residual=None,
        quadratic_ratio=None,
        observed_order=None,
        iso_scale=None if update is None else update.iso_scale,
        split_status=None if direction is None else direction.split_status,
        split_cross_check_status=None
        if direction is None
        else direction.split_cross_check_status,
        split_relative_difference=None
        if direction is None
        else direction.split_relative_difference,
        error=error,
    )


def _record_trial(
    iteration: int,
    state: _State,
    direction: _DirectionAttempt,
    update: _UpdateAttempt,
    trial: _State,
    *,
    event: str,
    quadratic_ratio: float | None,
    observed_order: float | None,
) -> NewtonIteration:
    assert direction.direction is not None
    assert update.z_trial is not None
    return NewtonIteration(
        iteration=iteration,
        event=event,
        z=_as_tuple(state.z),
        x=_as_tuple(state.quantities.x),
        objective=state.objective,
        common_residual=state.common_residual,
        q_norm=state.q_norm,
        xi_norm=state.xi_norm,
        direction_status=direction.status,
        direction_message=direction.message,
        direction=_as_tuple(direction.direction),
        direction_norm=_norm(direction.direction),
        direction_relative_backward_residual=direction.relative_backward_residual,
        rn_diagnostics=direction.rn_diagnostics,
        exact_irn_diagnostics=direction.exact_irn_diagnostics,
        split_diagnostics=direction.split_diagnostics,
        split_cross_check=direction.split_cross_check,
        trial_z=_as_tuple(update.z_trial),
        trial_x=_as_tuple(trial.quantities.x),
        trial_objective=trial.objective,
        trial_common_residual=trial.common_residual,
        quadratic_ratio=quadratic_ratio,
        observed_order=observed_order,
        iso_scale=update.iso_scale,
        split_status=direction.split_status,
        split_cross_check_status=direction.split_cross_check_status,
        split_relative_difference=direction.split_relative_difference,
        error=None,
    )


def _failure_result(
    method: str,
    z_start: Tensor,
    z_final: Tensor,
    geometry: Any,
    *,
    status: str,
    message: str,
    history: list[NewtonIteration],
    prefix_costs: DescentCosts | None,
    costs: _CostCounter,
    split_cross_check_requested: bool,
    state: _State | None,
) -> NewtonRunResult:
    if state is None:
        try:
            x_final = geometry.x(z_final).reshape(-1).detach()
        except (RuntimeError, ValueError):
            x_final = torch.empty(0, dtype=z_final.dtype, device=z_final.device)
        objective_final = float("nan")
        common_residual_final = float("nan")
    else:
        x_final = state.quantities.x.reshape(-1).detach().clone()
        objective_final = state.objective
        common_residual_final = state.common_residual
    return NewtonRunResult(
        method=method,
        status=status,
        message=message,
        num_steps=costs.accepted_steps,
        z_start=z_start.detach().clone(),
        z_final=z_final.detach().clone(),
        x_final=x_final,
        objective_final=objective_final,
        common_residual_final=common_residual_final,
        history=tuple(history),
        prefix_costs=prefix_costs,
        suffix_costs=costs.snapshot(),
        split_cross_check_requested=split_cross_check_requested,
        precision_events=tuple(costs._precision_events),
    )


def _run_full_newton_native(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    method: str,
    *,
    newton_settings: NewtonSettings | None = None,
    operator_settings: OperatorSettings = OperatorSettings(),
    iso_exp_settings: IsoExpSettings | None = None,
    prefix_costs: DescentCosts | None = None,
    cross_check_split: bool = False,
    escape_radius: float | None = 1e6,
    irn_update_map: str = "iso_exp",
    _fresh_irn_certificate: bool = False,
    _initial_direction: _DirectionAttempt | None = None,
    _fresh_endpoint_certificate: bool = False,
    _capture_endpoint_failure: bool = False,
) -> NewtonRunResult:
    """Run a full-step suffix; IRN endpoint defaults to the original iso-exp.

    ``exp`` uses the same flat pullback chart and coordinate tangent convention
    as RN: B is orthonormal, hence the pullback metric is identity and
    Exp_z(a) = z + a. The ambient Gram metric is not used for this map.
    The IRN direction and all subsequent state safeguards are unchanged.
    """

    if irn_update_map not in {"iso_exp", "exp"}:
        raise ValueError("irn_update_map must be iso_exp or exp")
    if method not in NEWTON_METHODS:
        raise ValueError(f"method must be one of {NEWTON_METHODS}")
    if cross_check_split and method != IRN_EXACT:
        raise ValueError("split cross-checking is available only for irn_exact")
    settings = NewtonSettings() if newton_settings is None else newton_settings
    if not isinstance(settings, NewtonSettings):
        raise TypeError("newton_settings must be a NewtonSettings instance")
    if iso_exp_settings is not None and not isinstance(
        iso_exp_settings, IsoExpSettings
    ):
        raise TypeError("iso_exp_settings must be an IsoExpSettings instance")
    _validate_escape_radius(escape_radius)
    z_start = _coordinate(z0)
    costs = _CostCounter(_fresh_irn_certificate=_fresh_irn_certificate,
        _fresh_endpoint_certificate=_fresh_endpoint_certificate,
        _capture_endpoint_failure=_capture_endpoint_failure)
    history: list[NewtonIteration] = []
    try:
        state = _evaluate_state(
            geometry,
            datum,
            z_start,
            operator_settings=operator_settings,
            costs=costs,
        )
    except OperatorFailure as exc:
        return _failure_result(
            method,
            z_start,
            z_start,
            geometry,
            status=exc.status,
            message=str(exc),
            history=history,
            prefix_costs=prefix_costs,
            costs=costs,
            split_cross_check_requested=cross_check_split,
            state=None,
        )
    if _escaped(state.z, state.quantities.x, escape_radius):
        history.append(
            _record_without_trial(
                0,
                state,
                event="escaped",
                error="the supplied Newton start exceeds the escape radius",
            )
        )
        return _failure_result(
            method,
            z_start,
            z_start,
            geometry,
            status="escaped",
            message="the supplied Newton start exceeds the escape radius",
            history=history,
            prefix_costs=prefix_costs,
            costs=costs,
            split_cross_check_requested=cross_check_split,
            state=state,
        )

    previous_residual: float | None = None
    for iteration in range(settings.max_iter):
        costs._iteration = iteration
        if state.common_residual <= settings.common_residual_tolerance:
            history.append(
                _record_without_trial(
                    iteration, state, event="residual_tolerance"
                )
            )
            return _failure_result(
                method,
                z_start,
                state.z,
                geometry,
                status="residual_tolerance",
                message="the common projected-gradient residual reached tolerance",
                history=history,
                prefix_costs=prefix_costs,
                costs=costs,
                split_cross_check_requested=cross_check_split,
                state=state,
            )

        if iteration == 0 and _initial_direction is not None:
            direction = _initial_direction
            if direction.direction is None or direction.direction.dtype != state.z.dtype:
                raise ValueError("the retained endpoint-retry direction must match the work dtype")
        else:
            direction = _direction_attempt(
                method, geometry, datum, state, operator_settings=operator_settings,
                cross_check_split=cross_check_split, costs=costs,
            )
        if direction.status != "success" or direction.direction is None:
            costs.failed_steps += 1
            history.append(
                _record_without_trial(
                    iteration,
                    state,
                    event=direction.status,
                    direction=direction,
                    error=direction.message,
                )
            )
            return _failure_result(
                method,
                z_start,
                state.z,
                geometry,
                status=direction.status,
                message=direction.message,
                history=history,
                prefix_costs=prefix_costs,
                costs=costs,
                split_cross_check_requested=cross_check_split,
                state=state,
            )

        update = _full_update(
            method,
            geometry,
            state,
            direction.direction,
            irn_update_map=irn_update_map,
            iso_exp_settings=iso_exp_settings,
            costs=costs,
        )
        if update.status != "success" or update.z_trial is None:
            costs.failed_steps += 1
            history.append(
                _record_without_trial(
                    iteration,
                    state,
                    event=update.status,
                    direction=direction,
                    update=update,
                    error=update.message,
                )
            )
            return _failure_result(
                method,
                z_start,
                state.z,
                geometry,
                status=update.status,
                message=update.message,
                history=history,
                prefix_costs=prefix_costs,
                costs=costs,
                split_cross_check_requested=cross_check_split,
                state=state,
            )
        if _escaped(update.z_trial, None, escape_radius):
            costs.failed_steps += 1
            message = "the proposed Newton coordinate exceeds the escape radius"
            history.append(
                _record_without_trial(
                    iteration,
                    state,
                    event="escaped",
                    direction=direction,
                    update=update,
                    error=message,
                )
            )
            return _failure_result(
                method,
                z_start,
                state.z,
                geometry,
                status="escaped",
                message=message,
                history=history,
                prefix_costs=prefix_costs,
                costs=costs,
                split_cross_check_requested=cross_check_split,
                state=state,
            )
        try:
            trial = _evaluate_state(
                geometry,
                datum,
                update.z_trial,
                operator_settings=operator_settings,
                costs=costs,
            )
        except OperatorFailure as exc:
            costs.failed_steps += 1
            history.append(
                _record_without_trial(
                    iteration,
                    state,
                    event=exc.status,
                    direction=direction,
                    update=update,
                    error=str(exc),
                )
            )
            return _failure_result(
                method,
                z_start,
                state.z,
                geometry,
                status=exc.status,
                message=str(exc),
                history=history,
                prefix_costs=prefix_costs,
                costs=costs,
                split_cross_check_requested=cross_check_split,
                state=state,
            )
        costs.valid_trial_evaluations += 1
        # Local-rate diagnostics are observational only.  They are recorded in
        # the history but never decide whether a valid Newton step continues.
        quadratic_ratio, observed_order = _rate_diagnostics(
            previous_residual,
            state.common_residual,
            trial.common_residual,
        )
        if _escaped(trial.z, trial.quantities.x, escape_radius):
            costs.failed_steps += 1
            message = "the proposed Newton ambient point exceeds the escape radius"
            history.append(
                _record_trial(
                    iteration,
                    state,
                    direction,
                    update,
                    trial,
                    event="escaped",
                    quadratic_ratio=quadratic_ratio,
                    observed_order=observed_order,
                )
            )
            return _failure_result(
                method,
                z_start,
                state.z,
                geometry,
                status="escaped",
                message=message,
                history=history,
                prefix_costs=prefix_costs,
                costs=costs,
                split_cross_check_requested=cross_check_split,
                state=state,
            )
        reached = trial.common_residual <= settings.common_residual_tolerance
        history.append(
            _record_trial(
                iteration,
                state,
                direction,
                update,
                trial,
                event="residual_tolerance" if reached else "step_taken",
                quadratic_ratio=quadratic_ratio,
                observed_order=observed_order,
            )
        )
        costs.accepted_steps += 1
        previous_residual = state.common_residual
        state = trial
        if reached:
            return _failure_result(
                method,
                z_start,
                state.z,
                geometry,
                status="residual_tolerance",
                message="the common projected-gradient residual reached tolerance",
                history=history,
                prefix_costs=prefix_costs,
                costs=costs,
                split_cross_check_requested=cross_check_split,
                state=state,
            )

    return _failure_result(
        method,
        z_start,
        state.z,
        geometry,
        status=ITERATION_CAP_REACHED,
        message=(
            "the pure full-step Newton iteration cap was reached without "
            "convergence; the outcome is inconclusive"
        ),
        history=history,
        prefix_costs=prefix_costs,
        costs=costs,
        split_cross_check_requested=cross_check_split,
        state=state,
    )


def run_full_newton(
    geometry: Any, datum: Tensor, z0: Tensor, method: str, *,
    newton_settings: NewtonSettings | None = None,
    operator_settings: OperatorSettings = OperatorSettings(),
    iso_exp_settings: IsoExpSettings | None = None,
    prefix_costs: DescentCosts | None = None,
    cross_check_split: bool = False,
    escape_radius: float | None = 1e6,
    irn_update_map: str = "iso_exp",
    irn_solver_mode: str = "legacy",
) -> NewtonRunResult:
    """Legacy by default; v2 also retries a named scalar-precision map failure.

    Retry model/fields/direction/maps remain64. No candidate is downcast. The
    original32 accepted state is retained if no64 update or convergence is
    committed. A zero-update64 convergence is an explicit reevaluation event.
    """
    if irn_solver_mode not in IRN_SOLVER_MODES:
        raise ValueError(f"irn_solver_mode must be one of {IRN_SOLVER_MODES}")
    started = time.perf_counter()
    first = _run_full_newton_native(
        geometry, datum, z0, method, newton_settings=newton_settings,
        operator_settings=operator_settings, iso_exp_settings=iso_exp_settings,
        prefix_costs=prefix_costs, cross_check_split=cross_check_split,
        escape_radius=escape_radius, irn_update_map=irn_update_map,
        **({"_capture_endpoint_failure": True} if irn_solver_mode == CONSISTENT64_RETRY_V2 else {}),
    )
    native_iso = next((e for e in first.precision_events if e.get("kind") == "native32_iso_exp_precision_failure"), None)
    direction_retry = (irn_solver_mode in {CONSISTENT64_RETRY_V1, CONSISTENT64_RETRY_V2}
        and first.status == "direction_residual_failed" and first.message == ORIENTATION_FAILURE)
    endpoint_retry = (irn_solver_mode == CONSISTENT64_RETRY_V2 and irn_update_map == "iso_exp"
        and first.status == "iso_exp_failed" and native_iso is not None
        and iso_exp_settings is not None and iso_exp_settings.scalar_search_mode == "residual"
        and bool(first.history) and first.history[-1].direction is not None)
    eligible = ((direction_retry or endpoint_retry) and method == IRN_EXACT
        and isinstance(geometry, MNISTPullbackAffineSubspace) and geometry.dtype == torch.float32
        and first.z_final.dtype == torch.float32 and isinstance(datum, Tensor) and datum.dtype == torch.float32
        and (not endpoint_retry or geometry.device.type == "cpu"))
    if not eligible:
        return first
    event: dict[str, Any] = {"kind": "consistent64_precision_transition", "policy": irn_solver_mode,
        "iteration": first.num_steps, "from_dtype": "float32", "to_dtype": "float64",
        "native_failure": asdict(first.history[-1]), "native_source_objective": first.objective_final,
        "native_source_common_residual": first.common_residual_final,
        "native_coordinate": tensor_identity(first.z_final), "native_point": tensor_identity(first.x_final),
        "native_point_values": _as_tuple(first.x_final), "committed": False, "direction_downcast": False}
    if irn_solver_mode == CONSISTENT64_RETRY_V2:
        event.update(retry_trigger="endpoint" if endpoint_retry else "direction",
            irn_update_map=irn_update_map,
            target_policy="fresh_coherent64_frame_tangent_norm" if irn_update_map == "iso_exp" else "coordinate_z_plus_a",
            native_iso_exp_failure=native_iso,
            initial_direction_policy="exact_lift_of_successful_native32_direction" if endpoint_retry else "recomputed_coherent64_direction")
    try:
        lifted, lift_metadata = lift_chart_to64(geometry)
        work_settings = frozen_operator_settings(operator_settings, torch.float32)
        work_iso = frozen_iso_settings(iso_exp_settings, torch.float32)
        work_z = first.z_final.to(dtype=torch.float64)
        work_datum = torch.as_tensor(datum, device=work_z.device).to(dtype=torch.float64)
        if not torch.equal(work_z.to(dtype=first.z_final.dtype), first.z_final):
            raise ValueError("retry changed stored coordinates")
        if not torch.equal(work_datum.to(dtype=datum.dtype), datum):
            raise ValueError("retry changed stored datum")
        settings = NewtonSettings() if newton_settings is None else newton_settings
        remaining = settings.max_iter - first.num_steps
        initial_direction = None
        if endpoint_retry:
            record = first.history[-1]
            a32 = torch.tensor(record.direction, dtype=torch.float32, device=work_z.device)
            if tensor_identity(a32) != native_iso["native_direction"]:
                raise ValueError("retained native direction identity changed")
            initial_direction = _DirectionAttempt(record.direction_status, record.direction_message,
                a32.to(dtype=torch.float64), record.direction_relative_backward_residual,
                rn_diagnostics=record.rn_diagnostics, exact_irn_diagnostics=record.exact_irn_diagnostics,
                split_diagnostics=record.split_diagnostics, split_cross_check=record.split_cross_check,
                split_status=record.split_status, split_cross_check_status=record.split_cross_check_status,
                split_relative_difference=record.split_relative_difference)
            event.update(native_direction_identity=tensor_identity(a32),
                lifted_direction_identity=tensor_identity(initial_direction.direction),
                first_direction_certificate_origin="native_float32; no float64 Newton equation claim")
        event.update(lift_metadata=lift_metadata, frozen_operator_settings=asdict(work_settings),
            frozen_iso_settings=asdict(work_iso), lifted_coordinate=tensor_identity(work_z),
            lifted_datum=tensor_identity(work_datum), native_datum=tensor_identity(datum))
    except (OperatorFailure, RuntimeError, ValueError, TypeError) as exc:
        event.update(retry_status="precision_preparation_failed", retry_error=str(exc))
        return replace(first, message=first.message + "; coherent64 preparation failed: " + str(exc),
            precision_events=(event,), suffix_costs=replace(first.suffix_costs, wall_time_seconds=time.perf_counter() - started))
    # A native call starts a clean local-rate history; no32/64 rate ratios mix.
    # Native numerical safeguards return structured failures; programming errors propagate.
    second = _run_full_newton_native(
        lifted, work_datum, work_z, method,
        newton_settings=replace(settings, max_iter=remaining), operator_settings=work_settings,
        iso_exp_settings=work_iso, prefix_costs=None, cross_check_split=cross_check_split,
        escape_radius=escape_radius, irn_update_map=irn_update_map, _fresh_irn_certificate=True,
        **({"_initial_direction": initial_direction, "_fresh_endpoint_certificate": True}
           if irn_solver_mode == CONSISTENT64_RETRY_V2 else {}),
    )
    counts = {item.name: getattr(first.suffix_costs, item.name) + getattr(second.suffix_costs, item.name)
              for item in fields(NewtonSuffixCosts) if item.name != "wall_time_seconds"}
    # The rescued32 solve is internal work, not a second failed optimizer update.
    counts["failed_steps"] -= 1
    costs = NewtonSuffixCosts(**counts, wall_time_seconds=time.perf_counter() - started)
    committed = second.num_steps > 0 or second.status == "residual_tolerance"
    event.update(committed=committed, retry_status=second.status, retry_message=second.message,
        retry_accepted_updates=second.num_steps, commitment=("reevaluation_converged" if second.num_steps == 0 and committed
            else "first_accepted64_update" if committed else "not_committed"),
        retry_history=tuple(asdict(record) for record in second.history),
        rate_diagnostics_reset=True, all_subsequent_solver_and_map_arithmetic="float64")
    if second.history:
        event.update(reevaluated_source_objective=second.history[0].objective,
            reevaluated_source_common_residual=second.history[0].common_residual,
            reevaluated_point_values=second.history[0].x)
    precision_events = (event,) + tuple({**record, "iteration": record.get("iteration", 0) + first.num_steps}
                                     for record in second.precision_events)
    if not committed:
        last = replace(first.history[-1], event=second.status,
            error="coherent64 retry failed before accepting an update: " + second.message)
        return replace(first, status=second.status, message="coherent64 retry failed: " + second.message,
            history=first.history[:-1] + (last,), suffix_costs=costs, precision_events=precision_events)
    history = first.history[:-1] + tuple(replace(record, iteration=record.iteration + first.num_steps)
                                        for record in second.history)
    return replace(second, z_start=first.z_start, num_steps=first.num_steps + second.num_steps,
        history=history, prefix_costs=prefix_costs, suffix_costs=costs, precision_events=precision_events)


def run_rn(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    **kwargs: Any,
) -> NewtonRunResult:
    return run_full_newton(geometry, datum, z0, RN, **kwargs)


def run_irn_exact(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    **kwargs: Any,
) -> NewtonRunResult:
    return run_full_newton(geometry, datum, z0, IRN_EXACT, **kwargs)


def run_irn_split(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    **kwargs: Any,
) -> NewtonRunResult:
    return run_full_newton(geometry, datum, z0, IRN_SPLIT, **kwargs)


def run_newton_probe(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    method: str,
    *,
    contraction_factor: float = 0.8,
    operator_settings: OperatorSettings = OperatorSettings(),
    iso_exp_settings: IsoExpSettings | None = None,
    prefix_costs: DescentCosts | None = None,
    cross_check_split: bool = False,
    escape_radius: float | None = 1e6,
) -> NewtonProbeResult:
    """Evaluate one full candidate and classify its common-residual contraction."""

    if method not in NEWTON_METHODS:
        raise ValueError(f"method must be one of {NEWTON_METHODS}")
    if cross_check_split and method != IRN_EXACT:
        raise ValueError("split cross-checking is available only for irn_exact")
    if not math.isfinite(contraction_factor) or not 0.0 < contraction_factor < 1.0:
        raise ValueError("contraction_factor must lie strictly between zero and one")
    _validate_escape_radius(escape_radius)
    z_start = _coordinate(z0)
    costs = _CostCounter(probe_evaluations=1)
    try:
        state = _evaluate_state(
            geometry,
            datum,
            z_start,
            operator_settings=operator_settings,
            costs=costs,
        )
    except OperatorFailure as exc:
        return NewtonProbeResult(
            method,
            exc.status,
            str(exc),
            False,
            contraction_factor,
            None,
            z_start,
            None,
            float("nan"),
            None,
            None,
            prefix_costs,
            costs.snapshot(),
        )
    if _escaped(state.z, state.quantities.x, escape_radius):
        iteration = _record_without_trial(
            0,
            state,
            event="escaped",
            error="the supplied probe start exceeds the escape radius",
        )
        return NewtonProbeResult(
            method,
            "escaped",
            "the supplied probe start exceeds the escape radius",
            False,
            contraction_factor,
            None,
            z_start,
            None,
            state.common_residual,
            None,
            iteration,
            prefix_costs,
            costs.snapshot(),
        )
    if state.common_residual == 0.0:
        return NewtonProbeResult(
            method,
            "already_converged",
            "the common residual is already zero; no probe is required",
            False,
            contraction_factor,
            None,
            z_start,
            None,
            state.common_residual,
            None,
            _record_without_trial(0, state, event="already_converged"),
            prefix_costs,
            costs.snapshot(),
        )
    direction = _direction_attempt(
        method,
        geometry,
        datum,
        state,
        operator_settings=operator_settings,
        cross_check_split=cross_check_split,
        costs=costs,
    )
    if direction.status != "success" or direction.direction is None:
        costs.failed_steps += 1
        iteration = _record_without_trial(
            0,
            state,
            event=direction.status,
            direction=direction,
            error=direction.message,
        )
        return NewtonProbeResult(
            method,
            direction.status,
            direction.message,
            False,
            contraction_factor,
            None,
            z_start,
            None,
            state.common_residual,
            None,
            iteration,
            prefix_costs,
            costs.snapshot(),
        )
    update = _full_update(
        method,
        geometry,
        state,
        direction.direction,
        iso_exp_settings=iso_exp_settings,
        costs=costs,
    )
    if update.status != "success" or update.z_trial is None:
        costs.failed_steps += 1
        iteration = _record_without_trial(
            0,
            state,
            event=update.status,
            direction=direction,
            update=update,
            error=update.message,
        )
        return NewtonProbeResult(
            method,
            update.status,
            update.message,
            False,
            contraction_factor,
            None,
            z_start,
            None,
            state.common_residual,
            None,
            iteration,
            prefix_costs,
            costs.snapshot(),
        )
    if _escaped(update.z_trial, None, escape_radius):
        costs.failed_steps += 1
        message = "the proposed probe coordinate exceeds the escape radius"
        iteration = _record_without_trial(
            0,
            state,
            event="escaped",
            direction=direction,
            update=update,
            error=message,
        )
        return NewtonProbeResult(
            method,
            "escaped",
            message,
            False,
            contraction_factor,
            None,
            z_start,
            update.z_trial,
            state.common_residual,
            None,
            iteration,
            prefix_costs,
            costs.snapshot(),
        )
    try:
        trial = _evaluate_state(
            geometry,
            datum,
            update.z_trial,
            operator_settings=operator_settings,
            costs=costs,
        )
    except OperatorFailure as exc:
        costs.failed_steps += 1
        iteration = _record_without_trial(
            0,
            state,
            event=exc.status,
            direction=direction,
            update=update,
            error=str(exc),
        )
        return NewtonProbeResult(
            method,
            exc.status,
            str(exc),
            False,
            contraction_factor,
            None,
            z_start,
            update.z_trial,
            state.common_residual,
            None,
            iteration,
            prefix_costs,
            costs.snapshot(),
        )
    costs.valid_trial_evaluations += 1
    quadratic_ratio, _ = _rate_diagnostics(
        None, state.common_residual, trial.common_residual
    )
    ratio = trial.common_residual / state.common_residual
    if _escaped(trial.z, trial.quantities.x, escape_radius):
        costs.failed_steps += 1
        message = "the proposed probe ambient point exceeds the escape radius"
        iteration = _record_trial(
            0,
            state,
            direction,
            update,
            trial,
            event="escaped",
            quadratic_ratio=quadratic_ratio,
            observed_order=None,
        )
        return NewtonProbeResult(
            method,
            "escaped",
            message,
            False,
            contraction_factor,
            ratio,
            z_start,
            trial.z.detach().clone(),
            state.common_residual,
            trial.common_residual,
            iteration,
            prefix_costs,
            costs.snapshot(),
        )
    passed = trial.common_residual <= contraction_factor * state.common_residual
    if not passed:
        costs.probe_contraction_failures += 1
    iteration = _record_trial(
        0,
        state,
        direction,
        update,
        trial,
        event="probe_passed" if passed else "probe_failed",
        quadratic_ratio=quadratic_ratio,
        observed_order=None,
    )
    return NewtonProbeResult(
        method=method,
        status="probe_passed" if passed else "probe_failed",
        message=(
            "the full Newton candidate passed the contraction gate"
            if passed
            else "the full Newton candidate did not contract enough"
        ),
        passed=passed,
        contraction_factor=contraction_factor,
        contraction_ratio=ratio,
        z_start=z_start,
        z_trial=trial.z.detach().clone(),
        residual_start=state.common_residual,
        residual_trial=trial.common_residual,
        iteration=iteration,
        prefix_costs=prefix_costs,
        suffix_costs=costs.snapshot(),
    )


__all__ = [
    "ExactIRNDiagnosticsRecord",
    "ITERATION_CAP_REACHED",
    "IRN_EXACT",
    "IRN_SPLIT",
    "MatrixDiagnosticsRecord",
    "NEWTON_METHODS",
    "RN",
    "NewtonIteration",
    "NewtonProbeResult",
    "NewtonRunResult",
    "NewtonSuffixCosts",
    "RNDiagnosticsRecord",
    "SplitCrossCheckRecord",
    "SplitIRNDiagnosticsRecord",
    "TERMINAL_CONVERGED",
    "TERMINAL_FAILED",
    "TERMINAL_INCONCLUSIVE",
    "classify_newton_terminal_status",
    "run_full_newton",
    "run_irn_exact",
    "run_irn_split",
    "run_newton_probe",
    "run_rn",
]
