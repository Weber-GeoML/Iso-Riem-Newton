"""Separate RN and full one-dimensional IRN iteration loops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import PullbackAffineSubspace
from .problem import QuadraticInverseProblem
from .river_isoexp import (
    supports_river, river_iso_exp, RiverIsoExpError, RiverPhysicalEscape,
    RiverEndpointResolution,
)


@dataclass(frozen=True)
class SolverSettings:
    max_iter: int = 30
    target_tolerance_rn: float = 1e-8
    target_tolerance_irn: float = 1e-8
    stationarity_tolerance_rn: float = 1e-10
    stationarity_tolerance_irn: float = 1e-10
    step_tolerance_rn: float = 1e-13
    step_tolerance_irn: float = 1e-13
    linear_solve_sigma_tolerance: float = 1e-14
    escape_radius: float = 1e6
    iso_exp_tolerance: float = 1e-11
    iso_quadrature_order: int = 32


@dataclass
class MethodResult:
    method: str
    status: str
    message: str
    num_steps: int
    z_final: np.ndarray
    y_final: np.ndarray
    x_final: np.ndarray
    history: list[dict[str, Any]]
    arrays: dict[str, np.ndarray]

    @property
    def reached_target(self) -> bool:
        return self.status == "reached_target"


def _json_vector(value: np.ndarray) -> list[float]:
    return np.asarray(value, dtype=float).reshape(-1).tolist()


def _matrix_diagnostics(matrix: np.ndarray) -> tuple[float, float]:
    values = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)
    sigma_min = float(values[-1])
    sigma_max = float(values[0])
    condition = float(np.inf if sigma_min == 0.0 else sigma_max / sigma_min)
    return sigma_min, condition


def _is_finite(*values: object) -> bool:
    for value in values:
        if isinstance(value, (float, int, np.floating, np.integer)):
            if not np.isfinite(value):
                return False
        elif not np.all(np.isfinite(np.asarray(value, dtype=float))):
            return False
    return True


def _escaped(model: PullbackAffineSubspace, z: np.ndarray, radius: float) -> bool:
    return bool(np.linalg.norm(z) > radius or np.linalg.norm(model.x(z)) > radius)


def _add_quadratic_ratios(history: list[dict[str, Any]], error_key: str) -> None:
    for record in history:
        record["quadratic_ratio"] = None
    for current, following in zip(history[:-1], history[1:]):
        error = float(current[error_key])
        next_error = float(following[error_key])
        if error > 0.0 and np.isfinite(error) and np.isfinite(next_error):
            current["quadratic_ratio"] = next_error / error**2


def _stack(values: list[np.ndarray], width: int) -> np.ndarray:
    if not values:
        return np.empty((0, width), dtype=float)
    return np.vstack([np.asarray(value, dtype=float).reshape(1, -1) for value in values])


def run_rn(
    model: PullbackAffineSubspace,
    problem: QuadraticInverseProblem,
    z0: np.ndarray,
    z_star: np.ndarray,
    settings: SolverSettings,
    *,
    verbose: bool = True,
) -> MethodResult:
    r"""Run Riemannian Newton with \(q\), \(J_q\), and the exact pullback update."""

    z = np.asarray(z0, dtype=float).reshape(-1).copy()
    z_star = np.asarray(z_star, dtype=float).reshape(-1)
    history: list[dict[str, Any]] = []
    z_states: list[np.ndarray] = []
    y_states: list[np.ndarray] = []
    x_states: list[np.ndarray] = []
    q_states: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    steps: list[np.ndarray] = []
    applied_steps = 0
    status = "max_iter"
    message = "maximum iteration count reached"

    for k in range(settings.max_iter + 1):
        y = model.y(z)
        x = model.x(z)
        objective = problem.objective(x)
        q = model.rn_coefficients(z, problem)
        q_norm = float(np.linalg.norm(q))
        target_error = model.target_error_rn(z, z_star)
        common_target_error = target_error
        frame = model.frame(z)[:, 0]
        common_field_norm = float(abs(float(q[0])) / np.sqrt(float(frame @ frame)))
        record: dict[str, Any] = {
            "k": k,
            "event": "state",
            "objective": objective,
            "target_error_z": target_error,
            "q_norm": q_norm,
            "common_target_error_z": common_target_error,
            "common_projected_gradient_norm": common_field_norm,
            "q_json": _json_vector(q),
            "z_json": _json_vector(z),
            "y_json": _json_vector(y),
            "x_json": _json_vector(x),
            "jq_sigma_min": None,
            "jq_condition": None,
            "a_rn_json": None,
            "z_step_norm": None,
        }
        z_states.append(z.copy())
        y_states.append(y.copy())
        x_states.append(x.copy())
        q_states.append(q.copy())

        if not _is_finite(z, y, x, objective, q, q_norm, target_error, common_target_error, common_field_norm):
            status, message = "nonfinite", "non-finite RN state encountered"
            record["event"] = status
            history.append(record)
            break
        if common_target_error <= settings.target_tolerance_rn:
            status, message = "reached_target", "RN target criterion satisfied"
            record["event"] = status
            history.append(record)
            break
        if common_field_norm <= settings.stationarity_tolerance_rn:
            status = "stationary_other"
            message = "shared projected-gradient norm is small, but shared coordinate target criterion is not satisfied"
            record["event"] = status
            history.append(record)
            break
        if k == settings.max_iter:
            record["event"] = status
            history.append(record)
            break

        Jq = model.rn_jacobian(z, problem)
        sigma_min, condition = _matrix_diagnostics(Jq)
        record["jq_sigma_min"] = sigma_min
        record["jq_condition"] = condition
        if not _is_finite(Jq, sigma_min, condition) or (
            sigma_min <= settings.linear_solve_sigma_tolerance
        ):
            status = "linear_solve_failed"
            message = "J_q is singular or numerically non-invertible"
            record["event"] = status
            history.append(record)
            break

        try:
            direction = np.linalg.solve(Jq, -q)
        except np.linalg.LinAlgError as exc:
            status, message = "linear_solve_failed", str(exc)
            record["event"] = status
            history.append(record)
            break

        next_z = z + direction
        step_norm = float(np.linalg.norm(direction))
        record["a_rn_json"] = _json_vector(direction)
        record["z_step_norm"] = step_norm
        directions.append(direction.copy())
        steps.append(direction.copy())

        if not _is_finite(direction, next_z, step_norm):
            status, message = "nonfinite", "non-finite RN direction or update"
            record["event"] = status
            history.append(record)
            break
        if step_norm <= settings.step_tolerance_rn:
            status = "stagnated"
            message = "RN z-coordinate step is tiny without reaching the target"
            record["event"] = status
            history.append(record)
            break
        if _escaped(model, next_z, settings.escape_radius):
            status, message = "escaped", "proposed RN iterate exceeds the escape radius"
            record["event"] = status
            history.append(record)
            break

        record["event"] = "step_taken"
        history.append(record)
        if verbose:
            print(
                f"RN   k={k:02d} f={objective:.3e} "
                f"d_g={target_error:.3e} ||q||={q_norm:.3e} "
                f"||dz||={step_norm:.3e}"
            )
        z = next_z
        applied_steps += 1

    _add_quadratic_ratios(history, "common_target_error_z")
    arrays = {
        "z": _stack(z_states, model.manifold_dimension),
        "y": _stack(y_states, model.ambient_dimension),
        "x": _stack(x_states, model.ambient_dimension),
        "q": _stack(q_states, model.manifold_dimension),
        "a_rn": _stack(directions, model.manifold_dimension),
        "z_step": _stack(steps, model.manifold_dimension),
    }
    if verbose:
        print(f"RN   status={status}; steps={applied_steps}; {message}")
    return MethodResult(
        method="rn",
        status=status,
        message=message,
        num_steps=applied_steps,
        z_final=z.copy(),
        y_final=model.y(z),
        x_final=model.x(z),
        history=history,
        arrays=arrays,
    )


def run_irn(
    model: PullbackAffineSubspace,
    problem: QuadraticInverseProblem,
    z0: np.ndarray,
    z_star: np.ndarray,
    settings: SolverSettings,
    *,
    verbose: bool = True,
) -> MethodResult:
    r"""Run projected-gradient IRN using the full scalar iso-Jacobian directly."""

    if model.manifold_dimension != 1:
        raise NotImplementedError("full IRN is currently implemented only for curves (m=1)")

    z = np.asarray(z0, dtype=float).reshape(-1).copy()
    z_star = np.asarray(z_star, dtype=float).reshape(-1)
    history: list[dict[str, Any]] = []
    z_states: list[np.ndarray] = []
    y_states: list[np.ndarray] = []
    x_states: list[np.ndarray] = []
    xi_states: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    z_steps: list[np.ndarray] = []
    x_steps: list[np.ndarray] = []
    applied_steps = 0
    status = "max_iter"
    message = "maximum iteration count reached"

    for k in range(settings.max_iter + 1):
        y = model.y(z)
        x = model.x(z)
        U = model.frame(z)
        objective = problem.objective(x)
        xi = model.projected_l2_coefficients(z, problem)
        field_norm = float(np.linalg.norm(U @ xi))
        target_error = model.target_error_irn(z, z_star)
        S, S_prime = model.speed_statistics_1d(z)
        common_target_error = model.target_error_rn(z, z_star)
        common_field_norm = float(abs(float(model.rn_coefficients(z, problem)[0])) / np.sqrt(S))
        record: dict[str, Any] = {
            "k": k,
            "event": "state",
            "objective": objective,
            "target_error_x": target_error,
            "irn_field_norm_l2": field_norm,
            "common_target_error_z": common_target_error,
            "common_projected_gradient_norm": common_field_norm,
            "xi_json": _json_vector(xi),
            "z_json": _json_vector(z),
            "y_json": _json_vector(y),
            "x_json": _json_vector(x),
            "iso_jacobian": None,
            "iso_jacobian_abs": None,
            "a_irn_json": None,
            "lambda": None,
            "ambient_step_norm": None,
            "speed_sq": S,
            "speed_sq_derivative": S_prime,
        }
        z_states.append(z.copy())
        y_states.append(y.copy())
        x_states.append(x.copy())
        xi_states.append(xi.copy())

        if not _is_finite(z, y, x, objective, xi, field_norm, target_error, S, S_prime, common_target_error, common_field_norm):
            status, message = "nonfinite", "non-finite IRN state encountered"
            record["event"] = status
            history.append(record)
            break
        if common_target_error <= settings.target_tolerance_irn:
            status, message = "reached_target", "IRN target criterion satisfied"
            record["event"] = status
            history.append(record)
            break
        if common_field_norm <= settings.stationarity_tolerance_irn:
            status = "stationary_other"
            message = (
                "shared projected-gradient norm is small, but shared coordinate target criterion is not satisfied"
            )
            record["event"] = status
            history.append(record)
            break
        if k == settings.max_iter:
            record["event"] = status
            history.append(record)
            break

        J_iso = float(model.full_iso_jacobian_1d(z, problem))
        record["iso_jacobian"] = J_iso
        record["iso_jacobian_abs"] = abs(J_iso)
        if not np.isfinite(J_iso) or abs(J_iso) <= settings.linear_solve_sigma_tolerance:
            status = "linear_solve_failed"
            message = "the full scalar iso-Jacobian is singular or numerically non-invertible"
            record["event"] = status
            history.append(record)
            break

        direction = np.array([-float(xi[0]) / J_iso], dtype=float)
        river_update = None
        if supports_river(model):
            try:
                river_update = river_iso_exp(
                    model, z, direction, escape_radius=settings.escape_radius,
                )
                record["river_iso_exp"] = river_update.diagnostics
            except RiverIsoExpError as exc:
                status = (
                    "escaped" if isinstance(exc, RiverPhysicalEscape)
                    else "iso_exp_precision_limited" if isinstance(exc, RiverEndpointResolution)
                    else "iso_exp_failed"
                )
                message = str(exc)
                record["river_iso_exp"] = exc.diagnostics
                record["a_irn_json"] = _json_vector(direction)
                record["event"] = status
                history.append(record)
                directions.append(direction.copy())
                break
        try:
            lam = river_update.lambda_estimate if river_update is not None else model.iso_exp_lambda_1d(
                z,
                float(direction[0]),
                tolerance=settings.iso_exp_tolerance,
                quadrature_order=settings.iso_quadrature_order,
            )
        except RuntimeError as exc:
            status, message = "escaped", str(exc)
            record["a_irn_json"] = _json_vector(direction)
            record["event"] = status
            history.append(record)
            directions.append(direction.copy())
            break

        # A River endpoint is certified after rounding in the latent chart.
        # Lambda is diagnostic only: reconstructing z+lambda*a can cancel.
        next_z = river_update.z_next if river_update is not None else z + lam * direction
        coordinate_step = next_z - z if river_update is not None else lam * direction
        next_x = model.x(next_z)
        ambient_step = next_x - x
        ambient_step_norm = float(np.linalg.norm(ambient_step))
        record["a_irn_json"] = _json_vector(direction)
        record["lambda"] = lam
        record["ambient_step_norm"] = ambient_step_norm
        directions.append(direction.copy())
        z_steps.append(coordinate_step.copy())
        x_steps.append(ambient_step.copy())

        finite_lambda = 1.0 if river_update is not None else lam
        if not _is_finite(direction, finite_lambda, next_z, next_x, ambient_step_norm):
            status, message = "nonfinite", "non-finite IRN direction or update"
            record["event"] = status
            history.append(record)
            break
        if ambient_step_norm <= settings.step_tolerance_irn:
            status = "stagnated"
            message = "IRN ambient step is tiny without reaching the target"
            record["event"] = status
            history.append(record)
            break
        if _escaped(model, next_z, settings.escape_radius):
            status, message = "escaped", "proposed IRN iterate exceeds the escape radius"
            record["event"] = status
            history.append(record)
            break

        record["event"] = "step_taken"
        history.append(record)
        if verbose:
            print(
                f"IRN  k={k:02d} f={objective:.3e} "
                f"d_2={target_error:.3e} ||U xi||_2={field_norm:.3e} "
                f"||dx||={ambient_step_norm:.3e}"
            )
        z = next_z
        applied_steps += 1

    _add_quadratic_ratios(history, "common_target_error_z")
    arrays = {
        "z": _stack(z_states, model.manifold_dimension),
        "y": _stack(y_states, model.ambient_dimension),
        "x": _stack(x_states, model.ambient_dimension),
        "xi": _stack(xi_states, model.manifold_dimension),
        "a_irn": _stack(directions, model.manifold_dimension),
        "z_step": _stack(z_steps, model.manifold_dimension),
        "x_step": _stack(x_steps, model.ambient_dimension),
    }
    if verbose:
        print(f"IRN  status={status}; steps={applied_steps}; {message}")
    return MethodResult(
        method="irn",
        status=status,
        message=message,
        num_steps=applied_steps,
        z_final=z.copy(),
        y_final=model.y(z),
        x_final=model.x(z),
        history=history,
        arrays=arrays,
    )

