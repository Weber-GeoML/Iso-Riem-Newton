"""Frozen descent trajectories for MNIST warm-start construction.

The four public policies deliberately combine two direction/update pairs with
either a fixed full step or the frozen Armijo rule:

``fixed_ird`` and ``armijo_ird``
    Direction ``-xi`` and the chart-stable iso-exponential.
``fixed_rd`` and ``armijo_rd``
    Direction ``-q`` and the flat pullback-coordinate update ``z + alpha d``.

Both are monitored with the same ambient projected-gradient residual
``rho = ||U xi||_2``.  The unified policies stop at the first strict crossing
``rho < 0.3`` and record that state immutably.  Legacy Armijo entry points keep
their earlier ``0.002`` terminal tolerance and checkpoint ladder so existing
studies remain reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import torch

from .geometry import IsoExpFailure, IsoExpSettings, MNISTPullbackAffineSubspace
from .operators import OperatorFailure, OperatorSettings, projected_quantities


Tensor = torch.Tensor

L2_PROJECTED_GRADIENT = "l2_projected_gradient"
PULLBACK_RIEMANNIAN_DESCENT = "pullback_riemannian_descent"
DESCENT_METHODS = (L2_PROJECTED_GRADIENT, PULLBACK_RIEMANNIAN_DESCENT)

FIXED_RD = "fixed_rd"
FIXED_IRD = "fixed_ird"
ARMIJO_RD = "armijo_rd"
ARMIJO_IRD = "armijo_ird"
DESCENT_POLICIES = (FIXED_RD, FIXED_IRD, ARMIJO_RD, ARMIJO_IRD)

ARMIJO_C1 = 1e-4
ARMIJO_ALPHAS = tuple(2.0 ** (-j) for j in range(17))
PG_CHECKPOINT_LEVELS = (0.3, 0.1, 0.03, 0.01, 0.003)
TERMINAL_RESIDUAL = 0.002
SWITCH_RESIDUAL = 0.3
FIXED_STEP_SIZE = 1.0
MAX_DESCENT_STEPS = 100


@dataclass(frozen=True)
class DescentCosts:
    """High-level work counters, without pretending to count flow kernels."""

    projected_quantities_evaluations: int
    objective_evaluations: int
    line_search_trials: int
    iso_exp_evaluations: int
    iso_scale_iterations: int
    rejected_trials: int
    accepted_steps: int
    wall_time_seconds: float


@dataclass(frozen=True)
class PGCheckpoint:
    """A deeply immutable first crossing of one common-residual threshold.

    The accepted-step fields are ``None`` only when the initial state already
    satisfies the requested terminal condition.
    """

    residual_level: float
    iteration: int
    objective: float
    common_residual: float
    q_norm: float
    xi_norm: float
    accepted_alpha: float | None
    accepted_alpha_exponent: int | None
    consecutive_alpha_one: int
    elapsed_seconds: float
    z: tuple[float, ...]
    x: tuple[float, ...]
    costs: DescentCosts

    def coordinate_tensor(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Materialize an independent coordinate tensor for a later branch."""

        return torch.tensor(self.z, device=device, dtype=dtype)


@dataclass(frozen=True)
class DescentIteration:
    iteration: int
    event: str
    objective: float
    common_residual: float
    q_norm: float
    xi_norm: float
    direction_norm: float | None
    directional_derivative: float | None
    attempted_alphas: tuple[float, ...]
    accepted_alpha: float | None
    accepted_alpha_exponent: int | None
    trial_objective: float | None
    armijo_bound: float | None
    rejected_trials: int
    accepted_iso_scale: float | None
    ambient_step_norm: float | None
    consecutive_alpha_one: int
    last_trial_error: str | None
    elapsed_seconds: float


@dataclass(frozen=True)
class DescentResult:
    method: str
    status: str
    message: str
    num_steps: int
    z_final: Tensor
    x_final: Tensor
    z_trajectory: Tensor
    x_trajectory: Tensor
    objective_final: float
    common_residual_final: float
    history: tuple[DescentIteration, ...]
    pg_checkpoints: tuple[PGCheckpoint, ...]
    costs: DescentCosts
    final_consecutive_alpha_one: int
    max_consecutive_alpha_one: int

    @property
    def reached_terminal_residual(self) -> bool:
        return self.status == "residual_tolerance"

    @property
    def reached_switch_residual(self) -> bool:
        return self.status == "switch_residual"

    @property
    def switch_checkpoint(self) -> PGCheckpoint | None:
        if self.status == "switch_residual" and self.pg_checkpoints:
            return self.pg_checkpoints[0]
        return None


@dataclass
class _CostCounter:
    projected_quantities_evaluations: int = 0
    objective_evaluations: int = 0
    line_search_trials: int = 0
    iso_exp_evaluations: int = 0
    iso_scale_iterations: int = 0
    rejected_trials: int = 0
    accepted_steps: int = 0

    def snapshot(self, wall_time_seconds: float) -> DescentCosts:
        return DescentCosts(
            projected_quantities_evaluations=self.projected_quantities_evaluations,
            objective_evaluations=self.objective_evaluations,
            line_search_trials=self.line_search_trials,
            iso_exp_evaluations=self.iso_exp_evaluations,
            iso_scale_iterations=self.iso_scale_iterations,
            rejected_trials=self.rejected_trials,
            accepted_steps=self.accepted_steps,
            wall_time_seconds=wall_time_seconds,
        )


def _as_tuple(value: Tensor) -> tuple[float, ...]:
    return tuple(float(item) for item in value.detach().cpu().reshape(-1))


def _datum_like(datum: Tensor, reference: Tensor) -> Tensor:
    return torch.as_tensor(
        datum, device=reference.device, dtype=reference.dtype
    ).reshape(-1)


def _objective_from_residual(residual: Tensor) -> float:
    """Accumulate Armijo objective values in float64 when available."""

    work = residual.reshape(-1)
    if work.dtype in (torch.float16, torch.bfloat16, torch.float32):
        work = work.to(dtype=torch.float64)
    return float(0.5 * torch.dot(work, work))


def _objective_from_point(point: Tensor, datum: Tensor) -> float:
    value = point.reshape(-1)
    return _objective_from_residual(value - _datum_like(datum, value))


def _norm(value: Tensor) -> float:
    work = value.reshape(-1)
    if work.dtype in (torch.float16, torch.bfloat16, torch.float32):
        work = work.to(dtype=torch.float64)
    return float(torch.linalg.vector_norm(work))


def _dot(left: Tensor, right: Tensor) -> float:
    lhs = left.reshape(-1)
    rhs = right.reshape(-1)
    if lhs.dtype in (torch.float16, torch.bfloat16, torch.float32):
        lhs = lhs.to(dtype=torch.float64)
        rhs = rhs.to(dtype=torch.float64)
    return float(torch.dot(lhs, rhs))


def _trial_error_message(exc: RuntimeError | ValueError) -> str:
    """Keep an operator status when a trial has invalid projected geometry."""

    if isinstance(exc, OperatorFailure):
        return f"{type(exc).__name__}[{exc.status}]: {exc}"
    return f"{type(exc).__name__}: {exc}"


def _iso_exp_from_projected_state(
    geometry: Any,
    z: Tensor,
    direction: Tensor,
    settings: IsoExpSettings | None,
    quantities: Any,
) -> Any:
    """Reuse the official chart point/frame without changing generic APIs."""

    if isinstance(geometry, MNISTPullbackAffineSubspace):
        return geometry.iso_exp(
            z,
            direction,
            settings,
            point_at_z=quantities.x,
            frame_at_z=quantities.U,
        )
    return geometry.iso_exp(z, direction, settings)


def _capture_checkpoints(
    captured: dict[float, PGCheckpoint],
    *,
    levels: tuple[float, ...],
    strict: bool,
    iteration: int,
    objective: float,
    common_residual: float,
    q_norm: float,
    xi_norm: float,
    accepted_alpha: float | None,
    accepted_alpha_exponent: int | None,
    consecutive_alpha_one: int,
    elapsed_seconds: float,
    z: Tensor,
    x: Tensor,
    costs: _CostCounter,
) -> None:
    for level in levels:
        crossed = common_residual < level if strict else common_residual <= level
        if level not in captured and crossed:
            captured[level] = PGCheckpoint(
                residual_level=level,
                iteration=iteration,
                objective=objective,
                common_residual=common_residual,
                q_norm=q_norm,
                xi_norm=xi_norm,
                accepted_alpha=accepted_alpha,
                accepted_alpha_exponent=accepted_alpha_exponent,
                consecutive_alpha_one=consecutive_alpha_one,
                elapsed_seconds=elapsed_seconds,
                z=_as_tuple(z),
                x=_as_tuple(x),
                costs=costs.snapshot(elapsed_seconds),
            )


def _validate_run_settings(
    *,
    residual_threshold: float,
    max_steps: int,
    fixed_step_size: float | None = None,
) -> None:
    if not math.isfinite(float(residual_threshold)) or residual_threshold <= 0.0:
        raise ValueError("residual threshold must be finite and positive")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if fixed_step_size is not None and (
        not math.isfinite(float(fixed_step_size)) or fixed_step_size <= 0.0
    ):
        raise ValueError("fixed_step_size must be finite and positive")


def run_armijo_descent(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    method: str,
    *,
    iso_exp_settings: IsoExpSettings | None = None,
    operator_settings: OperatorSettings | None = None,
    terminal_residual: float = TERMINAL_RESIDUAL,
    checkpoint_levels: tuple[float, ...] = PG_CHECKPOINT_LEVELS,
    capture_all_methods: bool = False,
    strict_residual: bool = False,
    max_steps: int = MAX_DESCENT_STEPS,
    result_method: str | None = None,
    terminal_status: str = "residual_tolerance",
) -> DescentResult:
    """Run one frozen Armijo arm with explicit failure accounting.

    The additional keyword controls support the unified policy dispatcher.
    Defaults intentionally reproduce the legacy behavior.
    """

    if method not in DESCENT_METHODS:
        raise ValueError(f"method must be one of {DESCENT_METHODS}")
    _validate_run_settings(
        residual_threshold=terminal_residual,
        max_steps=max_steps,
    )
    if not checkpoint_levels or any(
        not math.isfinite(float(level)) or level <= 0.0
        for level in checkpoint_levels
    ):
        raise ValueError("checkpoint_levels must contain finite positive values")
    if len(set(checkpoint_levels)) != len(checkpoint_levels):
        raise ValueError("checkpoint_levels must not contain duplicates")
    if not isinstance(terminal_status, str) or not terminal_status:
        raise ValueError("terminal_status must be a nonempty string")
    if iso_exp_settings is not None and not isinstance(
        iso_exp_settings, IsoExpSettings
    ):
        raise TypeError("iso_exp_settings must be an IsoExpSettings instance")
    if operator_settings is None:
        operator_settings = OperatorSettings()
    elif not isinstance(operator_settings, OperatorSettings):
        raise TypeError("operator_settings must be an OperatorSettings instance")

    z = torch.as_tensor(z0)
    if z.ndim != 1 or not z.is_floating_point():
        raise ValueError("z0 must be a one-dimensional floating-point tensor")
    z = z.detach().clone()

    costs = _CostCounter()
    history: list[DescentIteration] = []
    checkpoints: dict[float, PGCheckpoint] = {}
    z_states: list[Tensor] = []
    x_states: list[Tensor] = []
    consecutive_full_steps = 0
    max_consecutive_full_steps = 0
    last_accepted_alpha: float | None = None
    last_accepted_exponent: int | None = None
    validated_state_quantities: Any | None = None
    status = "max_iter"
    message = f"maximum of {max_steps} accepted descent steps reached"
    start_time = time.perf_counter()

    objective = float("nan")
    common_residual = float("nan")
    x = geometry.x(z).reshape(-1).detach()

    for iteration in range(max_steps + 1):
        try:
            if validated_state_quantities is None:
                costs.projected_quantities_evaluations += 1
                quantities = projected_quantities(
                    geometry,
                    z,
                    datum,
                    create_graph=False,
                    settings=operator_settings,
                )
            else:
                quantities = validated_state_quantities
                validated_state_quantities = None
        except OperatorFailure as exc:
            status = exc.status
            message = str(exc)
            objective = float("nan")
            common_residual = float("nan")
            elapsed_seconds = time.perf_counter() - start_time
            z_states.append(z.detach().clone())
            x_states.append(x.detach().clone())
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=float("nan"),
                    common_residual=float("nan"),
                    q_norm=float("nan"),
                    xi_norm=float("nan"),
                    direction_norm=None,
                    directional_derivative=None,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=elapsed_seconds,
                )
            )
            break
        objective = _objective_from_residual(quantities.residual)
        costs.objective_evaluations += 1
        common_residual = _norm(quantities.U @ quantities.xi)
        q_norm = _norm(quantities.q)
        xi_norm = _norm(quantities.xi)
        x = quantities.x.reshape(-1).detach()
        z_states.append(z.detach().clone())
        x_states.append(x.detach().clone())
        elapsed_seconds = time.perf_counter() - start_time

        state_is_finite = all(
            math.isfinite(value)
            for value in (objective, common_residual, q_norm, xi_norm)
        ) and all(
            bool(torch.isfinite(value).all())
            for value in (
                z,
                quantities.x,
                quantities.U,
                quantities.G,
                quantities.q,
                quantities.xi,
            )
        )
        if not state_is_finite:
            status = "nonfinite"
            message = "non-finite descent state encountered"
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=None,
                    directional_derivative=None,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )
            break

        should_capture = capture_all_methods or method == L2_PROJECTED_GRADIENT
        if should_capture and (
            last_accepted_alpha is not None
            or (capture_all_methods and iteration == 0)
        ):
            _capture_checkpoints(
                checkpoints,
                levels=checkpoint_levels,
                strict=strict_residual,
                iteration=iteration,
                objective=objective,
                common_residual=common_residual,
                q_norm=q_norm,
                xi_norm=xi_norm,
                accepted_alpha=last_accepted_alpha,
                accepted_alpha_exponent=last_accepted_exponent,
                consecutive_alpha_one=consecutive_full_steps,
                elapsed_seconds=elapsed_seconds,
                z=z,
                x=x,
                costs=costs,
            )

        residual_reached = (
            common_residual < terminal_residual
            if strict_residual
            else common_residual <= terminal_residual
        )
        if residual_reached:
            status = terminal_status
            message = (
                "common projected-gradient residual reached the frozen "
                f"{terminal_residual:g} threshold"
            )
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=None,
                    directional_derivative=None,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )
            break

        if iteration == max_steps:
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=None,
                    directional_derivative=None,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )
            break

        direction = (
            -quantities.xi
            if method == L2_PROJECTED_GRADIENT
            else -quantities.q
        ).detach()
        direction_norm = _norm(direction)
        directional_derivative = _dot(quantities.q, direction)
        if not math.isfinite(directional_derivative) or directional_derivative >= 0.0:
            status = "non_descent_direction"
            message = "the frozen method did not produce a strict descent direction"
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=direction_norm,
                    directional_derivative=directional_derivative,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )
            break

        accepted: tuple[
            int,
            float,
            Tensor,
            Tensor,
            float,
            float,
            float | None,
            float,
            Any,
        ] | None = None
        attempted_alphas: list[float] = []
        rejected_this_step = 0
        last_trial_error: str | None = None

        for exponent, alpha in enumerate(ARMIJO_ALPHAS):
            attempted_alphas.append(alpha)
            costs.line_search_trials += 1
            accepted_iso_scale: float | None = None
            try:
                if method == L2_PROJECTED_GRADIENT:
                    costs.iso_exp_evaluations += 1
                    update = _iso_exp_from_projected_state(
                        geometry,
                        z,
                        alpha * direction,
                        iso_exp_settings,
                        quantities,
                    )
                    costs.iso_scale_iterations += update.iso_scale_iterations
                    trial_z = update.z_next.detach()
                    trial_x = update.x_next.reshape(-1).detach()
                    accepted_iso_scale = update.lambda_estimate
                    ambient_step_norm = update.ambient_step_norm
                else:
                    trial_z = (z + alpha * direction).detach()
                    trial_x = geometry.x(trial_z).reshape(-1).detach()
                    ambient_step_norm = _norm(trial_x - x)
                trial_objective = _objective_from_point(trial_x, datum)
                costs.objective_evaluations += 1
            except (RuntimeError, ValueError) as exc:
                if isinstance(exc, IsoExpFailure):
                    costs.iso_scale_iterations += exc.iso_scale_iterations
                rejected_this_step += 1
                costs.rejected_trials += 1
                last_trial_error = _trial_error_message(exc)
                continue

            armijo_bound = objective + ARMIJO_C1 * alpha * directional_derivative
            if (
                math.isfinite(trial_objective)
                and trial_objective <= armijo_bound
            ):
                costs.projected_quantities_evaluations += 1
                try:
                    trial_quantities = projected_quantities(
                        geometry,
                        trial_z,
                        datum,
                        create_graph=False,
                        settings=operator_settings,
                    )
                except (RuntimeError, ValueError) as exc:
                    rejected_this_step += 1
                    costs.rejected_trials += 1
                    last_trial_error = _trial_error_message(exc)
                    continue
                accepted = (
                    exponent,
                    alpha,
                    trial_z,
                    trial_x,
                    trial_objective,
                    armijo_bound,
                    accepted_iso_scale,
                    ambient_step_norm,
                    trial_quantities,
                )
                break

            rejected_this_step += 1
            costs.rejected_trials += 1

        if accepted is None:
            status = "line_search_failed"
            message = (
                "none of the frozen Armijo trials 2^-j, j=0,...,16, "
                "was accepted"
            )
            if last_trial_error is not None:
                message += f"; last trial error: {last_trial_error}"
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=direction_norm,
                    directional_derivative=directional_derivative,
                    attempted_alphas=tuple(attempted_alphas),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=rejected_this_step,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=last_trial_error,
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )
            break

        (
            accepted_exponent,
            accepted_alpha,
            next_z,
            next_x,
            trial_objective,
            armijo_bound,
            accepted_iso_scale,
            ambient_step_norm,
            next_quantities,
        ) = accepted
        if accepted_alpha == 1.0:
            consecutive_full_steps += 1
        else:
            consecutive_full_steps = 0
        max_consecutive_full_steps = max(
            max_consecutive_full_steps, consecutive_full_steps
        )
        costs.accepted_steps += 1
        history.append(
            DescentIteration(
                iteration=iteration,
                event="step_taken",
                objective=objective,
                common_residual=common_residual,
                q_norm=q_norm,
                xi_norm=xi_norm,
                direction_norm=direction_norm,
                directional_derivative=directional_derivative,
                attempted_alphas=tuple(attempted_alphas),
                accepted_alpha=accepted_alpha,
                accepted_alpha_exponent=accepted_exponent,
                trial_objective=trial_objective,
                armijo_bound=armijo_bound,
                rejected_trials=rejected_this_step,
                accepted_iso_scale=accepted_iso_scale,
                ambient_step_norm=ambient_step_norm,
                consecutive_alpha_one=consecutive_full_steps,
                last_trial_error=last_trial_error,
                elapsed_seconds=time.perf_counter() - start_time,
            )
        )
        last_accepted_alpha = accepted_alpha
        last_accepted_exponent = accepted_exponent
        z = next_z
        x = next_x
        validated_state_quantities = next_quantities

    ordered_checkpoints = tuple(
        checkpoints[level] for level in checkpoint_levels if level in checkpoints
    )
    final_elapsed_seconds = time.perf_counter() - start_time
    return DescentResult(
        method=method if result_method is None else result_method,
        status=status,
        message=message,
        num_steps=costs.accepted_steps,
        z_final=z.detach().clone(),
        x_final=x.detach().clone(),
        z_trajectory=torch.stack(z_states),
        x_trajectory=torch.stack(x_states),
        objective_final=objective,
        common_residual_final=common_residual,
        history=tuple(history),
        pg_checkpoints=ordered_checkpoints,
        costs=costs.snapshot(final_elapsed_seconds),
        final_consecutive_alpha_one=consecutive_full_steps,
        max_consecutive_alpha_one=max_consecutive_full_steps,
    )


def run_fixed_descent(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    method: str,
    *,
    fixed_step_size: float = FIXED_STEP_SIZE,
    terminal_residual: float = SWITCH_RESIDUAL,
    checkpoint_levels: tuple[float, ...] = (SWITCH_RESIDUAL,),
    strict_residual: bool = True,
    max_steps: int = MAX_DESCENT_STEPS,
    iso_exp_settings: IsoExpSettings | None = None,
    operator_settings: OperatorSettings | None = None,
    terminal_status: str = "switch_residual",
) -> DescentResult:
    """Run fixed RD or fixed IRD without line search or fallback."""

    if method not in (FIXED_RD, FIXED_IRD):
        raise ValueError(f"method must be one of {(FIXED_RD, FIXED_IRD)}")
    _validate_run_settings(
        residual_threshold=terminal_residual,
        max_steps=max_steps,
        fixed_step_size=fixed_step_size,
    )
    if not checkpoint_levels or any(
        not math.isfinite(float(level)) or level <= 0.0
        for level in checkpoint_levels
    ):
        raise ValueError("checkpoint_levels must contain finite positive values")
    if len(set(checkpoint_levels)) != len(checkpoint_levels):
        raise ValueError("checkpoint_levels must not contain duplicates")
    if iso_exp_settings is not None and not isinstance(
        iso_exp_settings, IsoExpSettings
    ):
        raise TypeError("iso_exp_settings must be an IsoExpSettings instance")
    if operator_settings is None:
        operator_settings = OperatorSettings()
    elif not isinstance(operator_settings, OperatorSettings):
        raise TypeError("operator_settings must be an OperatorSettings instance")
    if not isinstance(terminal_status, str) or not terminal_status:
        raise ValueError("terminal_status must be a nonempty string")

    z = torch.as_tensor(z0)
    if z.ndim != 1 or not z.is_floating_point():
        raise ValueError("z0 must be a one-dimensional floating-point tensor")
    z = z.detach().clone()

    costs = _CostCounter()
    history: list[DescentIteration] = []
    checkpoints: dict[float, PGCheckpoint] = {}
    z_states: list[Tensor] = []
    x_states: list[Tensor] = []
    consecutive_full_steps = 0
    max_consecutive_full_steps = 0
    last_accepted_alpha: float | None = None
    last_accepted_exponent: int | None = None
    validated_state_quantities: Any | None = None
    status = "max_iter"
    message = f"maximum of {max_steps} accepted descent steps reached"
    start_time = time.perf_counter()

    objective = float("nan")
    common_residual = float("nan")
    x = geometry.x(z).reshape(-1).detach()

    for iteration in range(max_steps + 1):
        try:
            if validated_state_quantities is None:
                costs.projected_quantities_evaluations += 1
                quantities = projected_quantities(
                    geometry,
                    z,
                    datum,
                    create_graph=False,
                    settings=operator_settings,
                )
            else:
                quantities = validated_state_quantities
                validated_state_quantities = None
        except OperatorFailure as exc:
            status = exc.status
            message = str(exc)
            objective = float("nan")
            common_residual = float("nan")
            elapsed_seconds = time.perf_counter() - start_time
            z_states.append(z.detach().clone())
            x_states.append(x.detach().clone())
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=float("nan"),
                    common_residual=float("nan"),
                    q_norm=float("nan"),
                    xi_norm=float("nan"),
                    direction_norm=None,
                    directional_derivative=None,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=elapsed_seconds,
                )
            )
            break

        objective = _objective_from_residual(quantities.residual)
        costs.objective_evaluations += 1
        common_residual = _norm(quantities.U @ quantities.xi)
        q_norm = _norm(quantities.q)
        xi_norm = _norm(quantities.xi)
        x = quantities.x.reshape(-1).detach()
        z_states.append(z.detach().clone())
        x_states.append(x.detach().clone())
        elapsed_seconds = time.perf_counter() - start_time

        state_is_finite = all(
            math.isfinite(value)
            for value in (objective, common_residual, q_norm, xi_norm)
        ) and all(
            bool(torch.isfinite(value).all())
            for value in (
                z,
                quantities.x,
                quantities.U,
                quantities.G,
                quantities.q,
                quantities.xi,
            )
        )
        if not state_is_finite:
            status = "nonfinite"
            message = "non-finite descent state encountered"
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=None,
                    directional_derivative=None,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=elapsed_seconds,
                )
            )
            break

        _capture_checkpoints(
            checkpoints,
            levels=checkpoint_levels,
            strict=strict_residual,
            iteration=iteration,
            objective=objective,
            common_residual=common_residual,
            q_norm=q_norm,
            xi_norm=xi_norm,
            accepted_alpha=last_accepted_alpha,
            accepted_alpha_exponent=last_accepted_exponent,
            consecutive_alpha_one=consecutive_full_steps,
            elapsed_seconds=elapsed_seconds,
            z=z,
            x=x,
            costs=costs,
        )

        residual_reached = (
            common_residual < terminal_residual
            if strict_residual
            else common_residual <= terminal_residual
        )
        if residual_reached:
            status = terminal_status
            message = (
                "common projected-gradient residual reached the frozen "
                f"{terminal_residual:g} threshold"
            )
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=None,
                    directional_derivative=None,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=elapsed_seconds,
                )
            )
            break

        if iteration == max_steps:
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=None,
                    directional_derivative=None,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=elapsed_seconds,
                )
            )
            break

        direction = (
            -quantities.q if method == FIXED_RD else -quantities.xi
        ).detach()
        direction_norm = _norm(direction)
        directional_derivative = _dot(quantities.q, direction)
        if not math.isfinite(directional_derivative) or directional_derivative >= 0.0:
            status = "non_descent_direction"
            message = "the frozen method did not produce a strict descent direction"
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=direction_norm,
                    directional_derivative=directional_derivative,
                    attempted_alphas=(),
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=0,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=None,
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )
            break

        accepted_iso_scale: float | None = None
        attempted_alphas = (float(fixed_step_size),)
        try:
            if method == FIXED_IRD:
                costs.iso_exp_evaluations += 1
                update = _iso_exp_from_projected_state(
                    geometry,
                    z,
                    fixed_step_size * direction,
                    iso_exp_settings,
                    quantities,
                )
                costs.iso_scale_iterations += update.iso_scale_iterations
                trial_z = update.z_next.detach()
                trial_x = update.x_next.reshape(-1).detach()
                accepted_iso_scale = update.lambda_estimate
                ambient_step_norm = update.ambient_step_norm
            else:
                trial_z = (z + fixed_step_size * direction).detach()
                trial_x = geometry.x(trial_z).reshape(-1).detach()
                ambient_step_norm = _norm(trial_x - x)
            trial_objective = _objective_from_point(trial_x, datum)
            costs.objective_evaluations += 1
            if not math.isfinite(trial_objective):
                raise ValueError("the fixed-step trial objective is non-finite")
            costs.projected_quantities_evaluations += 1
            trial_quantities = projected_quantities(
                geometry,
                trial_z,
                datum,
                create_graph=False,
                settings=operator_settings,
            )
        except (RuntimeError, ValueError) as exc:
            if isinstance(exc, IsoExpFailure):
                costs.iso_scale_iterations += exc.iso_scale_iterations
            costs.rejected_trials += 1
            if isinstance(exc, OperatorFailure):
                status = exc.status
            elif method == FIXED_IRD:
                status = "iso_exp_failed"
            else:
                status = "fixed_step_failed"
            message = (
                f"the frozen {method} step failed without fallback: "
                f"{_trial_error_message(exc)}"
            )
            history.append(
                DescentIteration(
                    iteration=iteration,
                    event=status,
                    objective=objective,
                    common_residual=common_residual,
                    q_norm=q_norm,
                    xi_norm=xi_norm,
                    direction_norm=direction_norm,
                    directional_derivative=directional_derivative,
                    attempted_alphas=attempted_alphas,
                    accepted_alpha=None,
                    accepted_alpha_exponent=None,
                    trial_objective=None,
                    armijo_bound=None,
                    rejected_trials=1,
                    accepted_iso_scale=None,
                    ambient_step_norm=None,
                    consecutive_alpha_one=consecutive_full_steps,
                    last_trial_error=_trial_error_message(exc),
                    elapsed_seconds=time.perf_counter() - start_time,
                )
            )
            break

        if fixed_step_size == 1.0:
            consecutive_full_steps += 1
            accepted_exponent: int | None = 0
        else:
            consecutive_full_steps = 0
            accepted_exponent = None
        max_consecutive_full_steps = max(
            max_consecutive_full_steps, consecutive_full_steps
        )
        costs.accepted_steps += 1
        history.append(
            DescentIteration(
                iteration=iteration,
                event="step_taken",
                objective=objective,
                common_residual=common_residual,
                q_norm=q_norm,
                xi_norm=xi_norm,
                direction_norm=direction_norm,
                directional_derivative=directional_derivative,
                attempted_alphas=attempted_alphas,
                accepted_alpha=float(fixed_step_size),
                accepted_alpha_exponent=accepted_exponent,
                trial_objective=trial_objective,
                armijo_bound=None,
                rejected_trials=0,
                accepted_iso_scale=accepted_iso_scale,
                ambient_step_norm=ambient_step_norm,
                consecutive_alpha_one=consecutive_full_steps,
                last_trial_error=None,
                elapsed_seconds=time.perf_counter() - start_time,
            )
        )
        last_accepted_alpha = float(fixed_step_size)
        last_accepted_exponent = accepted_exponent
        z = trial_z
        x = trial_x
        validated_state_quantities = trial_quantities

    ordered_checkpoints = tuple(
        checkpoints[level] for level in checkpoint_levels if level in checkpoints
    )
    final_elapsed_seconds = time.perf_counter() - start_time
    return DescentResult(
        method=method,
        status=status,
        message=message,
        num_steps=costs.accepted_steps,
        z_final=z.detach().clone(),
        x_final=x.detach().clone(),
        z_trajectory=torch.stack(z_states),
        x_trajectory=torch.stack(x_states),
        objective_final=objective,
        common_residual_final=common_residual,
        history=tuple(history),
        pg_checkpoints=ordered_checkpoints,
        costs=costs.snapshot(final_elapsed_seconds),
        final_consecutive_alpha_one=consecutive_full_steps,
        max_consecutive_alpha_one=max_consecutive_full_steps,
    )


def run_l2_projected_gradient(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    *,
    iso_exp_settings: IsoExpSettings | None = None,
    operator_settings: OperatorSettings | None = None,
) -> DescentResult:
    return run_armijo_descent(
        geometry,
        datum,
        z0,
        L2_PROJECTED_GRADIENT,
        iso_exp_settings=iso_exp_settings,
        operator_settings=operator_settings,
    )


def run_pullback_riemannian_descent(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    *,
    operator_settings: OperatorSettings | None = None,
) -> DescentResult:
    return run_armijo_descent(
        geometry,
        datum,
        z0,
        PULLBACK_RIEMANNIAN_DESCENT,
        operator_settings=operator_settings,
    )


def _run_policy_to_threshold(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    policy: str,
    *,
    residual_threshold: float,
    strict_residual: bool,
    terminal_status: str,
    max_steps: int,
    fixed_step_size: float,
    iso_exp_settings: IsoExpSettings | None,
    operator_settings: OperatorSettings | None,
) -> DescentResult:
    checkpoint_levels = (float(residual_threshold),)
    if policy in (FIXED_RD, FIXED_IRD):
        return run_fixed_descent(
            geometry,
            datum,
            z0,
            policy,
            fixed_step_size=fixed_step_size,
            terminal_residual=residual_threshold,
            checkpoint_levels=checkpoint_levels,
            strict_residual=strict_residual,
            max_steps=max_steps,
            iso_exp_settings=iso_exp_settings,
            operator_settings=operator_settings,
            terminal_status=terminal_status,
        )

    legacy_method = (
        PULLBACK_RIEMANNIAN_DESCENT if policy == ARMIJO_RD else L2_PROJECTED_GRADIENT
    )
    return run_armijo_descent(
        geometry,
        datum,
        z0,
        legacy_method,
        iso_exp_settings=iso_exp_settings,
        operator_settings=operator_settings,
        terminal_residual=residual_threshold,
        checkpoint_levels=checkpoint_levels,
        capture_all_methods=True,
        strict_residual=strict_residual,
        max_steps=max_steps,
        result_method=policy,
        terminal_status=terminal_status,
    )


def run_descent_policy(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    policy: str,
    *,
    switch_residual: float = SWITCH_RESIDUAL,
    max_steps: int = MAX_DESCENT_STEPS,
    fixed_step_size: float = FIXED_STEP_SIZE,
    iso_exp_settings: IsoExpSettings | None = None,
    operator_settings: OperatorSettings | None = None,
) -> DescentResult:
    """Run one approved warm-start policy to ``rho < switch_residual``."""

    if policy not in DESCENT_POLICIES:
        raise ValueError(f"policy must be one of {DESCENT_POLICIES}")
    return _run_policy_to_threshold(
        geometry,
        datum,
        z0,
        policy,
        residual_threshold=switch_residual,
        strict_residual=True,
        terminal_status="switch_residual",
        max_steps=max_steps,
        fixed_step_size=fixed_step_size,
        iso_exp_settings=iso_exp_settings,
        operator_settings=operator_settings,
    )


def run_descent_continuation(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    policy: str,
    *,
    residual_tolerance: float = TERMINAL_RESIDUAL,
    max_steps: int = MAX_DESCENT_STEPS,
    fixed_step_size: float = FIXED_STEP_SIZE,
    iso_exp_settings: IsoExpSettings | None = None,
    operator_settings: OperatorSettings | None = None,
) -> DescentResult:
    """Continue one policy to the inclusive common residual tolerance.

    ``max_steps`` is the continuation budget.  A caller enforcing a total
    100-step budget should pass ``100 - prefix.num_steps``.
    """

    if policy not in DESCENT_POLICIES:
        raise ValueError(f"policy must be one of {DESCENT_POLICIES}")
    return _run_policy_to_threshold(
        geometry,
        datum,
        z0,
        policy,
        residual_threshold=residual_tolerance,
        strict_residual=False,
        terminal_status="residual_tolerance",
        max_steps=max_steps,
        fixed_step_size=fixed_step_size,
        iso_exp_settings=iso_exp_settings,
        operator_settings=operator_settings,
    )


def run_fixed_rd(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    **kwargs: Any,
) -> DescentResult:
    return run_descent_policy(geometry, datum, z0, FIXED_RD, **kwargs)


def run_fixed_ird(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    **kwargs: Any,
) -> DescentResult:
    return run_descent_policy(geometry, datum, z0, FIXED_IRD, **kwargs)


def run_armijo_rd(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    **kwargs: Any,
) -> DescentResult:
    return run_descent_policy(geometry, datum, z0, ARMIJO_RD, **kwargs)


def run_armijo_ird(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    **kwargs: Any,
) -> DescentResult:
    return run_descent_policy(geometry, datum, z0, ARMIJO_IRD, **kwargs)


__all__ = [
    "ARMIJO_IRD",
    "ARMIJO_RD",
    "ARMIJO_ALPHAS",
    "ARMIJO_C1",
    "DESCENT_POLICIES",
    "DESCENT_METHODS",
    "DescentCosts",
    "DescentIteration",
    "DescentResult",
    "FIXED_IRD",
    "FIXED_RD",
    "FIXED_STEP_SIZE",
    "L2_PROJECTED_GRADIENT",
    "MAX_DESCENT_STEPS",
    "PGCheckpoint",
    "PG_CHECKPOINT_LEVELS",
    "PULLBACK_RIEMANNIAN_DESCENT",
    "SWITCH_RESIDUAL",
    "TERMINAL_RESIDUAL",
    "run_armijo_ird",
    "run_armijo_rd",
    "run_armijo_descent",
    "run_descent_continuation",
    "run_descent_policy",
    "run_fixed_descent",
    "run_fixed_ird",
    "run_fixed_rd",
    "run_l2_projected_gradient",
    "run_pullback_riemannian_descent",
]
