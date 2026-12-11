"""High-level construction, validation, execution, plotting, and saving."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any
import uuid

import numpy as np

from .diffeomorphisms import make_diffeomorphism
from .geometry import PullbackAffineSubspace
from .plotting import create_figures
from .problem import QuadraticInverseProblem
from .solvers import MethodResult, SolverSettings, run_irn, run_rn
from .storage import append_run_index, json_safe, method_summary, save_method_result, write_json
from .validation import validate_target


@dataclass
class ExperimentResult:
    run_id: str
    run_directory: Path
    config: dict[str, Any]
    target_validation: dict[str, Any]
    methods: dict[str, MethodResult]
    summary: dict[str, Any]
    figure_paths: dict[str, str]


def _load_config(config_or_path: dict | str | Path) -> dict[str, Any]:
    if isinstance(config_or_path, dict):
        return dict(config_or_path)
    path = Path(config_or_path)
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    config["source_config"] = str(path.resolve())
    return config


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip()).strip("-").lower()
    return cleaned or "case"


def _solver_settings(config: dict[str, Any]) -> SolverSettings:
    solver = config.get("solver", {})
    return SolverSettings(
        max_iter=int(solver.get("max_iter", config.get("max_iter", 30))),
        target_tolerance_rn=float(solver.get("target_tolerance_rn", 1e-8)),
        target_tolerance_irn=float(solver.get("target_tolerance_irn", 1e-8)),
        stationarity_tolerance_rn=float(
            solver.get("stationarity_tolerance_rn", 1e-10)
        ),
        stationarity_tolerance_irn=float(
            solver.get("stationarity_tolerance_irn", 1e-10)
        ),
        step_tolerance_rn=float(solver.get("step_tolerance_rn", 1e-13)),
        step_tolerance_irn=float(solver.get("step_tolerance_irn", 1e-13)),
        linear_solve_sigma_tolerance=float(
            solver.get("linear_solve_sigma_tolerance", 1e-14)
        ),
        escape_radius=float(solver.get("escape_radius", 1e6)),
        iso_exp_tolerance=float(solver.get("iso_exp_tolerance", 1e-11)),
        iso_quadrature_order=int(solver.get("iso_quadrature_order", 32)),
    )


def _build_problem(config: dict[str, Any]) -> tuple[
    PullbackAffineSubspace,
    QuadraticInverseProblem,
    np.ndarray,
    np.ndarray,
]:
    diffeomorphism_name = str(config["diffeomorphism"])
    diffeomorphism = make_diffeomorphism(
        diffeomorphism_name, config.get("diffeo_params", {})
    )
    model = PullbackAffineSubspace(
        diffeomorphism,
        np.asarray(config["y0"], dtype=float),
        np.asarray(config["B"], dtype=float),
    )
    z_star = np.asarray(config["z_star"], dtype=float).reshape(-1)
    z0 = np.asarray(config["z0"], dtype=float).reshape(-1)
    A_value = config.get("A")
    A = np.eye(model.ambient_dimension) if A_value is None else np.asarray(A_value, dtype=float)
    if A.ndim != 2 or A.shape[1] != model.ambient_dimension:
        raise ValueError("A must have one column per ambient coordinate")
    b_value = config.get("b")
    b = A @ model.x(z_star) if b_value is None else np.asarray(b_value, dtype=float)
    problem = QuadraticInverseProblem(A=A, b=b)
    return model, problem, z0, z_star


def _resolved_config(
    config: dict[str, Any],
    problem: QuadraticInverseProblem,
    settings: SolverSettings,
) -> dict[str, Any]:
    resolved = dict(config)
    resolved["A_resolved"] = problem.A.tolist()
    resolved["b_resolved"] = problem.b.tolist()
    resolved["solver_resolved"] = {
        key: value for key, value in settings.__dict__.items()
    }
    resolved["implementation"] = {
        "rn_field": "X_RN = U q",
        "rn_field_norm": "||q||_2",
        "rn_target_error": "||z-z_star||_2",
        "irn_field": "X_IRN = U xi",
        "irn_field_norm": "||U xi||_2",
        "irn_target_error": "||x(z)-x(z_star)||_2",
        "irn_direction": "direct solve with the full scalar iso-Jacobian",
        "ordinary_jxi_split": False,
        "least_squares_fallback": False,
    }
    if (str(config.get("diffeomorphism", "")) == "river"
        and np.array_equal(np.asarray(config.get("B")), np.array([[0.0], [1.0]]))
        and np.array_equal(np.asarray(config.get("y0")), np.zeros(2))):
        # Both River notebook entrypoints use the physical endpoint routine for
        # their archived vertical zero-offset curves. Legacy iso-exp settings
        # remain in the input for compatibility but do not govern this branch.
        from .river_isoexp import (RELATIVE_LENGTH_TOLERANCE,
            INTEGRATION_BUDGET_FRACTION, MAX_ROOT_ITERATIONS, MAX_SIMPSON_PANELS)
        resolved["implementation"]["river_endpoint"] = {
            "route": "physical_arclength_for_vertical_zero_offset_curve",
            "relative_length_tolerance": RELATIVE_LENGTH_TOLERANCE,
            "integration_budget_fraction": INTEGRATION_BUDGET_FRACTION,
            "max_root_iterations": MAX_ROOT_ITERATIONS,
            "max_simpson_panels": MAX_SIMPSON_PANELS,
            "latent_scale_cap": None,
            "legacy_iso_settings_used_on_supported_curve": False,
            "outer_escape_policy_unchanged": True,
        }
    return json_safe(resolved)


def run_experiment(
    config_or_path: dict | str | Path,
    *,
    results_root: str | Path = "results",
    save_figures: bool | None = None,
    show_plots: bool | None = None,
    verbose: bool | None = None,
    save_artifacts: bool = True,
) -> ExperimentResult:
    """Run one validated banana or river problem.

    Set ``save_artifacts=False`` for large parameter sweeps that only need
    their combined summary.  The returned result is complete in memory, but
    its planned run directory is not created or added to the run index.
    """

    config = _load_config(config_or_path)
    experiment = str(config.get("experiment", config.get("diffeomorphism", ""))).lower()
    if experiment not in {"banana", "river"}:
        raise ValueError("experiment must be 'banana' or 'river'")
    methods = list(dict.fromkeys(config.get("methods", ["rn", "irn"])))
    if not methods or any(method not in {"rn", "irn"} for method in methods):
        raise ValueError("methods must be a nonempty selection from ['rn', 'irn']")

    settings = _solver_settings(config)
    model, problem, z0, z_star = _build_problem(config)
    validation_config = config.get("validation", {})
    target_validation = validate_target(
        model,
        problem,
        z_star,
        methods,
        root_tolerance=float(validation_config.get("root_tolerance", 1e-10)),
        jacobian_sigma_tolerance=float(
            validation_config.get("jacobian_sigma_tolerance", 1e-10)
        ),
    )

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    case_name = str(config.get("case_name", f"{experiment}-case"))
    run_id = f"{timestamp}_{_slug(case_name)}_{uuid.uuid4().hex[:8]}"
    experiment_directory = Path(results_root) / experiment
    run_directory = experiment_directory / run_id

    resolved_config = _resolved_config(config, problem, settings)
    if save_artifacts:
        run_directory.mkdir(parents=True, exist_ok=False)
        write_json(run_directory / "config.json", resolved_config)
        write_json(run_directory / "target_validation.json", target_validation)

    method_results: dict[str, MethodResult] = {}
    if target_validation["passed"]:
        run_verbose = bool(config.get("verbose", True) if verbose is None else verbose)
        for method in methods:
            if method == "rn":
                method_results[method] = run_rn(
                    model, problem, z0, z_star, settings, verbose=run_verbose
                )
            else:
                method_results[method] = run_irn(
                    model, problem, z0, z_star, settings, verbose=run_verbose
                )
            if save_artifacts:
                save_method_result(run_directory, method_results[method])

    if not target_validation["passed"]:
        run_status = "target_validation_failed"
    elif any(
        result.status in {"linear_solve_failed", "nonfinite", "iso_exp_failed", "iso_exp_precision_limited"}
        for result in method_results.values()
    ):
        run_status = "completed_with_numerical_failure"
    else:
        run_status = "completed"

    save = save_artifacts and bool(
        config.get("save_figures", True)
        if save_figures is None
        else save_figures
    )
    show = bool(config.get("show_plots", False) if show_plots is None else show_plots)
    if show and not save_artifacts:
        raise ValueError("show_plots=True requires save_artifacts=True")
    figure_paths = (
        create_figures(
            model,
            z0,
            z_star,
            method_results,
            run_directory / "figures",
            show=show,
        )
        if save
        else {}
    )
    relative_figures = {
        name: str(Path(path).relative_to(run_directory))
        for name, path in figure_paths.items()
    }
    summary = {
        "run_id": run_id,
        "created_at": created_at,
        "experiment": experiment,
        "case_name": case_name,
        "run_status": run_status,
        "target_validation_passed": bool(target_validation["passed"]),
        "methods": {
            method: method_summary(result)
            for method, result in method_results.items()
        },
        "figures": relative_figures,
    }
    if save_artifacts:
        write_json(run_directory / "summary.json", summary)
        append_run_index(
            experiment_directory,
            run_id=run_id,
            created_at=created_at,
            case_name=case_name,
            z0=z0.tolist(),
            z_star=z_star.tolist(),
            selected_methods=methods,
            summary=summary,
            run_directory=run_directory,
        )

    return ExperimentResult(
        run_id=run_id,
        run_directory=run_directory,
        config=resolved_config,
        target_validation=target_validation,
        methods=method_results,
        summary=json_safe(summary),
        figure_paths=figure_paths,
    )
