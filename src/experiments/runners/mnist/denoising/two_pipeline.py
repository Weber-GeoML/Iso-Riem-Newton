"""Two MNIST pipelines from common frozen inputs and their own warm starts.

Only Armijo RD -> RN and Armijo IRD -> exact projected-nullspace IRN execute.
Each descent prefix stops at its first strict switch crossing, convergence,
numerical failure, or its full budget.  There are no standalone baselines,
continuations, fixed policies, cross-Newton branches, or split cross-checks.
Numerical kernels and existing workflow defaults are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Callable

import torch

from . import redesign
from .descent import ARMIJO_IRD, ARMIJO_RD, run_descent_policy
from .newton import IRN_EXACT, RN, run_full_newton
from .redesign import CostStage, PartIProgressEvent
from .settings import MethodPairSettings, NewtonSettings, PartISettings
from .twelve_arm import (
    ELIGIBILITY_MILESTONES,
    _classification,
    _cost_stage,
    _history,
    _json,
    _ledger,
    _members,
    _newton_trajectories,
    _newton_vectors,
    _sha256,
    _source_hashes as _shared_source_hashes,
    _stitch,
    _tensor,
    _terminal_history,
    _validate_descent,
)


Tensor = torch.Tensor
ARM_NAMES = ("armijo_rd+rn", "armijo_ird+irn")
ACTIVE_DESCENT_POLICIES = (ARMIJO_RD, ARMIJO_IRD)
SCHEMA_VERSION = 1
STUDY_NAME = "mnist_two_pipeline"
_PIPELINES = ((ARMIJO_RD, RN, RN), (ARMIJO_IRD, "irn", IRN_EXACT))


def default_two_pipeline_settings() -> PartISettings:
    """Return the reduced protocol without changing legacy/default workflows."""

    return PartISettings(
        max_warm_start_steps=100,
        default_pairs=(
            MethodPairSettings(ARMIJO_RD, RN),
            MethodPairSettings(ARMIJO_IRD, "irn"),
        ),
    )


@dataclass(frozen=True)
class TwoPipelineTargetResult:
    target_id: str
    summary: dict[str, Any]
    tensors: dict[str, Tensor]


def _source_hashes() -> dict[str, str]:
    hashes = _shared_source_hashes()
    hashes["two_pipeline.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    hashes["redesign.py"] = hashlib.sha256(
        Path(redesign.__file__).read_bytes()
    ).hexdigest()
    return hashes


def run_two_pipeline_target(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    *,
    target_id: str,
    part_i_settings: PartISettings | None = None,
    newton_settings: NewtonSettings | None = None,
    operator_settings: Any = None,
    iso_exp_settings: Any = None,
    irn_update_map: str = "iso_exp",
    irn_solver_mode: str = "legacy",
    progress_callback: Callable[[PartIProgressEvent], None] | None = None,
    stage_executor: Callable[[str, Callable[[], Any]], Any] | None = None,
    descent_runner: Callable[..., Any] = run_descent_policy,
    newton_runner: Callable[..., Any] = run_full_newton,
) -> TwoPipelineTargetResult:
    """Evaluate exactly two end-to-end pipelines, with optional stage caching.

    ``stage_executor(key, compute)`` returns a validated cached raw kernel
    result or executes and persists ``compute``.  Keys are ``prefix/{policy}``
    and ``newton/{arm_name}``; an unstarted suffix creates no Newton stage.
    Terminal kernel failures are saved outcomes.  Programming/persistence
    exceptions propagate so incomplete targets cannot appear completed.
    """

    if irn_solver_mode not in {"legacy", "consistent64_retry_v1", "consistent64_retry_v2"}:
        raise ValueError("irn_solver_mode must be legacy, consistent64_retry_v1 or consistent64_retry_v2")
    if irn_update_map not in {"iso_exp", "exp"}:
        raise ValueError("irn_update_map must be iso_exp or exp")
    if not isinstance(target_id, str) or not target_id:
        raise ValueError("target_id must be a nonempty string")
    settings = default_two_pipeline_settings() if part_i_settings is None else part_i_settings
    if not isinstance(settings, PartISettings):
        raise TypeError("part_i_settings must be PartISettings")
    if settings.max_warm_start_steps != settings.max_descent_steps:
        raise ValueError("the two-pipeline switch deadline must equal the full descent budget")
    frozen_newton = NewtonSettings(
        max_iter=settings.max_newton_steps,
        common_residual_tolerance=settings.convergence_tolerance,
    ) if newton_settings is None else newton_settings
    if not isinstance(frozen_newton, NewtonSettings):
        raise TypeError("newton_settings must be NewtonSettings")
    if (frozen_newton.max_iter != settings.max_newton_steps or
            frozen_newton.common_residual_tolerance != settings.convergence_tolerance):
        raise ValueError("Newton settings must match the two-pipeline budget and tolerance")
    coordinate = _tensor(z0, name="z0")
    if coordinate.ndim != 1 or not coordinate.is_floating_point():
        raise ValueError("z0 must be a one-dimensional floating-point tensor")
    datum_tensor = _tensor(torch.as_tensor(datum), name="datum")
    kwargs: dict[str, Any] = {}
    if operator_settings is not None:
        kwargs["operator_settings"] = operator_settings
    if iso_exp_settings is not None:
        kwargs["iso_exp_settings"] = iso_exp_settings
    execute = (lambda key, compute: compute()) if stage_executor is None else stage_executor
    arms: list[dict[str, Any]] = []
    warm_starts: list[dict[str, Any]] = []
    physical: list[CostStage] = []
    tensors = {
        "target/z_initial": coordinate.detach().clone(),
        "target/datum": datum_tensor.detach().clone(),
    }

    def progress(stage: str, method: str, result: Any | None = None) -> None:
        if progress_callback is not None:
            progress_callback(PartIProgressEvent(
                target_id=target_id, stage=stage, method=method,
                status=None if result is None else str(result.status),
                num_steps=None if result is None else int(result.num_steps),
                common_residual=None if result is None else float(result.common_residual_final),
            ))

    for policy, public, internal in _PIPELINES:
        name = f"{policy}+{public}"
        progress("descent_prefix_started", policy)
        prefix = execute(f"prefix/{policy}", lambda policy=policy: descent_runner(
            geometry, datum_tensor.detach().clone(), coordinate.detach().clone(), policy,
            switch_residual=settings.switch_residual,
            max_steps=settings.max_warm_start_steps,
            fixed_step_size=settings.fixed_step_size, **kwargs,
        ))
        _validate_descent(prefix, coordinate, settings.max_warm_start_steps)
        prefix_steps = int(prefix.num_steps)
        prefix_status = str(prefix.status)
        residual = float(prefix.common_residual_final)
        valid_switch = (
            prefix_status in {"switch_residual", "residual_tolerance"}
            and math.isfinite(residual) and residual < settings.switch_residual
        )
        if prefix_status == "switch_residual" and not valid_switch:
            prefix_status = "switch_contract_failed"
        if valid_switch:
            for record in getattr(prefix, "history", ()):
                values = _members(record)
                rho = values.get("common_residual")
                if (rho is not None and math.isfinite(float(rho)) and
                        float(rho) < settings.switch_residual and
                        int(values["iteration"]) < prefix_steps):
                    raise ValueError("descent runner did not stop at the first strict switch crossing")
        switch_step = prefix_steps if valid_switch else None
        eligible = {
            str(limit): switch_step is not None and switch_step <= limit
            for limit in ELIGIBILITY_MILESTONES
        }
        checkpoint = _tensor(prefix.z_final, name="z_final")
        ambient_checkpoint = _tensor(prefix.x_final, name="x_final")
        checkpoint_sha = _sha256(checkpoint) if valid_switch else None
        prefix_stage = _cost_stage(f"prefix/{policy}", prefix.costs)
        physical.append(prefix_stage)
        prefix_history = _history(prefix, stage="descent_prefix")
        warm_starts.append(_json({
            "policy": policy, "status": prefix_status, "num_steps": prefix_steps,
            "switch_step": switch_step, "eligible_by": eligible,
            "checkpoint_sha256": checkpoint_sha,
            "objective": float(prefix.objective_final), "common_residual": residual,
            "costs": dict(prefix_stage.values), "history": prefix_history,
        }))
        if valid_switch:
            tensors[f"warm_starts/{policy}/z_checkpoint"] = checkpoint.detach().clone()
            tensors[f"warm_starts/{policy}/x_checkpoint"] = ambient_checkpoint.detach().clone()
        progress("descent_prefix_completed", policy, prefix)

        converged_checkpoint = valid_switch and residual <= settings.convergence_tolerance
        result = prefix
        newton_steps = 0
        newton_started = False
        stages = [prefix_stage]
        z_trajectory = _tensor(prefix.z_trajectory, name="z_trajectory")
        x_trajectory = _tensor(prefix.x_trajectory, name="x_trajectory")
        history = list(prefix_history)
        if not valid_switch:
            status = (
                "warm_start_budget_exhausted"
                if prefix_status in {"max_iter", "iteration_cap_reached"}
                else f"warm_start_{prefix_status}"
            )
            message = "no valid switch checkpoint; the designated Newton suffix was not started"
        elif converged_checkpoint:
            status = "residual_tolerance"
            message = "the descent checkpoint already satisfies convergence; no Newton updates needed"
        else:
            progress("newton_started", name)
            result = execute(f"newton/{name}", lambda internal=internal: newton_runner(
                geometry, datum_tensor.detach().clone(), checkpoint.detach().clone(), internal,
                newton_settings=frozen_newton, prefix_costs=prefix.costs,
                cross_check_split=False, escape_radius=settings.escape_radius,
                **({"irn_update_map": irn_update_map} if internal != RN and irn_update_map != "iso_exp" else {}),
                **({"irn_solver_mode": irn_solver_mode} if internal != RN and irn_solver_mode != "legacy" else {}), **kwargs,
            ))
            newton_steps = int(result.num_steps)
            if not 0 <= newton_steps <= settings.max_newton_steps:
                raise ValueError("Newton kernel reported steps outside its budget")
            if (str(result.status) in {"max_iter", "iteration_cap_reached"}
                    and newton_steps != settings.max_newton_steps):
                raise ValueError("Newton cap status must exhaust its configured budget")
            if _sha256(result.z_start) != checkpoint_sha:
                raise ValueError("Newton kernel did not use its byte-identical descent checkpoint")
            newton_started = True
            newton_stage = _cost_stage(f"newton/{name}", result.suffix_costs)
            physical.append(newton_stage)
            stages.append(newton_stage)
            z_suffix, x_suffix = _newton_trajectories(result, checkpoint, ambient_checkpoint)
            precision_events = tuple(getattr(result, "precision_events", ()))
            if precision_events:
                tensors[f"arms/{name}/precision/native_prefix_z_trajectory"] = z_trajectory.detach().clone()
                tensors[f"arms/{name}/precision/native_prefix_x_trajectory"] = x_trajectory.detach().clone()
            z_trajectory = _stitch(z_trajectory, z_suffix, precision_events=precision_events)
            x_trajectory = _stitch(x_trajectory, x_suffix, precision_events=precision_events, ambient=True)
            history = prefix_history[:-1] + _history(
                result, stage="newton_suffix", offset=prefix_steps,
            )
            status = str(result.status)
            message = str(result.message)
            _newton_vectors(tensors, name, result, checkpoint, ambient_checkpoint)
            progress("newton_completed", name, result)
        total_steps = prefix_steps + newton_steps
        history = _terminal_history(
            history, status=status, steps=total_steps,
            objective=float(result.objective_final),
            residual=float(result.common_residual_final),
            stage="newton_suffix" if newton_started else "descent_prefix",
            local_steps=newton_steps if newton_started else prefix_steps,
        )
        arms.append(_json({
            "name": name, "descent_policy": policy, "suffix": public,
            "status": status, "classification": _classification(status),
            "message": message, "num_steps": total_steps,
            "descent_steps": prefix_steps, "newton_steps": newton_steps,
            "objective_final": float(result.objective_final),
            "common_residual_final": float(result.common_residual_final),
            "costs": _ledger(stages), "switch_step": switch_step,
            "eligible_by": eligible, "newton_eligible": valid_switch,
            "newton_started": newton_started, "checkpoint_sha256": checkpoint_sha,
            "history": history,
            **({"irn_solver_mode": irn_solver_mode, "native_initial_dtype": str(coordinate.dtype).removeprefix("torch."),
                "final_arithmetic_dtype": str(result.z_final.dtype).removeprefix("torch."),
                "precision_events": tuple(getattr(result, "precision_events", ())), "direction_downcast": False}
                if internal != RN and irn_solver_mode != "legacy" else {}),
            "final_consecutive_alpha_one": history[-1].get("consecutive_alpha_one", 0),
            "max_consecutive_alpha_one": max(
                (row.get("consecutive_alpha_one", 0) for row in history), default=0,
            ),
        }))
        for field in ("z_final", "x_final"):
            tensors[f"arms/{name}/{field}"] = _tensor(getattr(result, field), name=field)
        tensors[f"arms/{name}/z_trajectory"] = z_trajectory.detach().clone()
        tensors[f"arms/{name}/x_trajectory"] = x_trajectory.detach().clone()

    configuration = {
        "arm_names": list(ARM_NAMES), "selected_pairs": list(ARM_NAMES),
        "active_descent_policies": list(ACTIVE_DESCENT_POLICIES),
        "comparison_design": "end_to_end_pipelines_from_common_original_inputs",
        "switch_rule": "strict_less_than", "switch_residual": settings.switch_residual,
        "switch_checkpoint": "first_qualifying_state_including_step_zero_and_budget_endpoint",
        "max_warm_start_steps": settings.max_warm_start_steps,
        "eligibility_milestones": list(ELIGIBILITY_MILESTONES),
        "convergence_rule": "less_than_or_equal",
        "convergence_tolerance": settings.convergence_tolerance,
        "max_descent_steps_total": settings.max_descent_steps,
        "max_newton_steps": settings.max_newton_steps,
        "fixed_step_size": settings.fixed_step_size, "escape_radius": settings.escape_radius,
        "exact_irn_solver": "projected_nullspace", "split_irn_role": "diagnostic_cross_check_only",
        "split_cross_check_requested": False, "newton_settings": frozen_newton,
        "operator_settings": operator_settings, "iso_exp_settings": iso_exp_settings,
        "runtime_dtype": str(coordinate.dtype).removeprefix("torch."),
        "runtime_device": str(coordinate.device),
        "initial_coordinate_sha256": _sha256(coordinate), "datum_sha256": _sha256(datum_tensor),
    }
    if irn_update_map != "iso_exp":
        configuration["irn_update_map"] = irn_update_map
    if irn_solver_mode != "legacy":
        configuration["irn_solver_mode"] = irn_solver_mode
    summary = _json({
        "schema_version": SCHEMA_VERSION, "study": STUDY_NAME, "target_id": target_id,
        "status": "completed", "arm_names": list(ARM_NAMES), "arms": arms,
        "warm_starts": warm_starts, "physical_costs": _ledger(physical),
        "runtime_dtype": configuration["runtime_dtype"],
        "runtime_device": configuration["runtime_device"],
        "initial_coordinate_sha256": configuration["initial_coordinate_sha256"],
        "datum_sha256": configuration["datum_sha256"],
        "configuration": configuration, "source_hashes": _source_hashes(),
        "cost_accounting": {
            "arm_costs": "each pipeline's own descent prefix plus its designated Newton suffix",
            "physical_costs": "each persisted prefix and Newton stage counted once; includes earlier resumable work",
        },
    })
    return TwoPipelineTargetResult(target_id, summary, tensors)


__all__ = [
    "ACTIVE_DESCENT_POLICIES", "ARM_NAMES", "TwoPipelineTargetResult",
    "default_two_pipeline_settings", "run_two_pipeline_target",
]
