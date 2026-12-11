"""The twelve-arm MNIST protocol, without changing numerical kernels.

Each of four descent policies is followed to its first strict switch crossing
or the full descent budget.  A successful prefix is continued for the standalone
baseline and independently copied for RN and projected-nullspace exact IRN.
The switch deadline is the full descent budget; 20/50/100 are reporting
milestones, not independent experiments or restart points.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .artifacts import strict_json_safe
from .geometry import IsoExpSettings
from .descent import DESCENT_POLICIES, run_descent_continuation, run_descent_policy
from .newton import IRN_EXACT, RN, classify_newton_terminal_status, run_full_newton
from .redesign import BranchCostLedger, CostStage, PartIProgressEvent
from .settings import MethodPairSettings, NewtonSettings, PartISettings


Tensor = torch.Tensor
ARM_NAMES = tuple(
    name
    for policy in DESCENT_POLICIES
    for name in (policy, f"{policy}+rn", f"{policy}+irn")
)
SCHEMA_VERSION = 1
STUDY_NAME = "mnist_twelve_arm"
ELIGIBILITY_MILESTONES = (20, 50, 100)


def default_twelve_arm_settings() -> PartISettings:
    """Return this protocol's settings without altering legacy Part I defaults."""

    return PartISettings(
        max_warm_start_steps=100,
        default_pairs=tuple(
            MethodPairSettings(policy, method)
            for policy in DESCENT_POLICIES
            for method in (RN, "irn")
        ),
    )


@dataclass(frozen=True)
class TwelveArmTargetResult:
    target_id: str
    summary: dict[str, Any]
    tensors: dict[str, Tensor]


def _sha256(value: Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).removeprefix("torch.").encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _json(value: Any) -> Any:
    """Convert nested diagnostics to strict JSON, retaining numerical failures."""

    if isinstance(value, IsoExpSettings):
        return strict_json_safe(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _json(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"unsupported summary value {type(value).__name__}")


def _members(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: getattr(value, item.name) for item in fields(value)}
    return vars(value)


def _cost_stage(label: str, costs: Any) -> CostStage:
    values = {
        str(key): item
        for key, item in _members(costs).items()
        if isinstance(item, (int, float)) and not isinstance(item, bool)
    }
    if any(not math.isfinite(float(item)) or item < 0 for item in values.values()):
        raise ValueError("kernel work costs must be finite and nonnegative")
    return CostStage(label, tuple(sorted(values.items())))


def _ledger(stages: list[CostStage]) -> dict[str, Any]:
    return BranchCostLedger.from_stages(stages).as_dict()


def _tensor(value: Any, *, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"runner {name} must be a tensor")
    return value.detach().clone()


def _validate_descent(result: Any, start: Tensor, budget: int) -> None:
    steps = int(result.num_steps)
    if steps < 0 or steps > budget:
        raise ValueError("descent kernel reported steps outside its budget")
    if str(result.status) in {"max_iter", "iteration_cap_reached"} and steps != budget:
        raise ValueError("descent cap status must exhaust its configured budget")
    for name in ("z_trajectory", "x_trajectory"):
        trajectory = _tensor(getattr(result, name), name=name)
        if trajectory.ndim != 2 or trajectory.shape[0] != steps + 1:
            raise ValueError("descent trajectory must contain each accepted state once")
        endpoint = _tensor(getattr(result, name[0] + "_final"), name=name[0] + "_final")
        if _sha256(trajectory[-1]) != _sha256(endpoint):
            raise ValueError("descent trajectory endpoint differs from final state")
    if _sha256(result.z_trajectory[0]) != _sha256(start):
        raise ValueError("descent kernel did not start from the supplied checkpoint")


def _history(
    result: Any,
    *,
    stage: str,
    offset: int = 0,
    elapsed_offset: float = 0.0,
    carried_full_steps: int = 0,
) -> list[dict[str, Any]]:
    omitted = {"z", "x", "trial_z", "trial_x", "direction"}
    rows: list[dict[str, Any]] = []
    carry = carried_full_steps
    for record in getattr(result, "history", ()):
        row = {str(key): value for key, value in _members(record).items() if key not in omitted}
        local = int(row.get("iteration", 0))
        row.update(stage=stage, local_iteration=local, iteration=local + offset)
        if "elapsed_seconds" in row:
            row["elapsed_seconds"] = float(row["elapsed_seconds"]) + elapsed_offset
        # Full-step streaks are diagnostic only.  The numerical continuation
        # resets its local counter; restore the uninterrupted baseline counter.
        if row.get("accepted_alpha") is not None and row["accepted_alpha"] != 1.0:
            carry = 0
        if "consecutive_alpha_one" in row:
            row["consecutive_alpha_one"] = int(row["consecutive_alpha_one"]) + carry
        rows.append(_json(row))
    return rows


def _terminal_history(
    rows: list[dict[str, Any]],
    *,
    status: str,
    steps: int,
    objective: float,
    residual: float,
    stage: str,
    local_steps: int,
) -> list[dict[str, Any]]:
    """Expose the final accepted state even when Newton records a trial only."""

    if rows and rows[-1]["iteration"] == steps:
        rows[-1] = dict(rows[-1], event=status)
    else:
        rows.append(_json({
            "iteration": steps,
            "local_iteration": local_steps,
            "stage": stage,
            "event": status,
            "objective": objective,
            "common_residual": residual,
            "terminal_state": True,
        }))
    return rows


def _stitch(prefix: Tensor, suffix: Tensor, *, precision_events: Sequence[Mapping[str, Any]] = (),
            ambient: bool = False) -> Tensor:
    transitions = [event for event in precision_events
        if event.get("kind") == "consistent64_precision_transition" and event.get("committed")]
    if prefix.dtype != suffix.dtype:
        if not transitions or prefix.dtype != torch.float32 or suffix.dtype != torch.float64:
            raise ValueError("trajectory dtype changed without an explicit coherent64 transition")
        # Copy-only promotion; original prefix/checkpoint tensors stay untouched.
        lifted = prefix.to(dtype=torch.float64)
        if not torch.equal(lifted.to(dtype=prefix.dtype), prefix):
            raise ValueError("trajectory promotion changed original coordinate values")
        prefix = lifted
    if _sha256(prefix[-1]) != _sha256(suffix[0]):
        reeval = next((event for event in transitions if event.get("commitment") == "reevaluation_converged"
            and event.get("iteration") == 0), None)
        if not ambient or reeval is None:
            raise ValueError("trajectory segments do not share a byte-identical boundary")
        old = torch.as_tensor(reeval["native_point_values"], dtype=prefix.dtype, device=prefix.device)
        new = torch.as_tensor(reeval["reevaluated_point_values"], dtype=suffix.dtype, device=suffix.device)
        if not torch.equal(prefix[-1], old) or not torch.equal(suffix[0], new):
            raise ValueError("ambient precision reevaluation does not match its recorded event")
        # No optimizer update is invented. The native checkpoint remains saved
        # separately; the derived terminal trajectory exposes its64 reevaluation.
        return torch.cat((prefix[:-1], suffix), dim=0)
    return torch.cat((prefix, suffix[1:]), dim=0)


def _newton_trajectories(result: Any, z_start: Tensor, x_start: Tensor) -> tuple[Tensor, Tensor]:
    """Reconstruct accepted states, retaining every coherent64 value in64."""
    events = tuple(getattr(result, "precision_events", ()))
    transitions = [event for event in events if event.get("kind") == "consistent64_precision_transition"
                   and event.get("committed")]
    dtype = result.z_final.dtype if transitions else z_start.dtype
    if dtype != z_start.dtype and (dtype != torch.float64 or z_start.dtype != torch.float32):
        raise ValueError("unsupported Newton precision transition")
    z_states = [z_start.detach().clone().to(dtype=dtype)]
    x_states = [x_start.detach().clone().to(dtype=dtype)]
    for record in getattr(result, "history", ()):
        values = _members(record)
        if values.get("event") not in {"step_taken", "residual_tolerance"}:
            continue
        if values.get("trial_z") is None:
            continue
        if values.get("trial_x") is None:
            raise ValueError("accepted Newton trial is missing its ambient state")
        z_states.append(torch.as_tensor(values["trial_z"], dtype=dtype, device=z_start.device).reshape(-1))
        x_states.append(torch.as_tensor(values["trial_x"], dtype=dtype, device=x_start.device).reshape(-1))
    reeval = next((event for event in transitions if event.get("commitment") == "reevaluation_converged"), None)
    if reeval is not None:
        if int(reeval["iteration"]) != int(result.num_steps) or not torch.equal(z_states[-1], result.z_final):
            raise ValueError("zero-update precision reevaluation changed coordinates or step count")
        old = torch.as_tensor(reeval["native_point_values"], dtype=dtype, device=x_start.device)
        new = torch.as_tensor(reeval["reevaluated_point_values"], dtype=dtype, device=x_start.device)
        if not torch.equal(x_states[-1], old) or not torch.equal(result.x_final, new):
            raise ValueError("precision reevaluation endpoint does not match recorded values")
        x_states[-1] = result.x_final.detach().clone()
    if len(z_states) != int(result.num_steps) + 1:
        raise ValueError("Newton history does not match its accepted-step count")
    if _sha256(z_states[-1]) != _sha256(result.z_final):
        raise ValueError("Newton accepted trajectory endpoint differs from final state")
    if _sha256(x_states[-1]) != _sha256(result.x_final):
        raise ValueError("Newton ambient trajectory endpoint differs from final state")
    return torch.stack(z_states), torch.stack(x_states)


def _newton_vectors(bundle: dict[str, Tensor], name: str, result: Any, z: Tensor, x: Tensor) -> None:
    history = tuple(getattr(result, "history", ()))
    events = tuple(getattr(result, "precision_events", ()))
    promoted = any(event.get("kind") == "consistent64_precision_transition" and event.get("committed") for event in events)
    storage_dtype = result.z_final.dtype if promoted else z.dtype
    for field, width in (("z", z.numel()), ("x", x.numel()), ("direction", z.numel()),
                         ("trial_z", z.numel()), ("trial_x", x.numel())):
        rows = torch.full((len(history), width), float("nan"), dtype=storage_dtype, device=z.device)
        available = torch.zeros(len(history), dtype=torch.bool, device=z.device)
        for index, record in enumerate(history):
            value = _members(record).get(field)
            if value is not None:
                row = torch.as_tensor(value, dtype=rows.dtype, device=rows.device).reshape(-1)
                if row.numel() != width:
                    raise ValueError("Newton diagnostic vector has inconsistent width")
                rows[index] = row
                available[index] = True
        bundle[f"arms/{name}/newton/{field}_history"] = rows
        bundle[f"arms/{name}/newton/{field}_available"] = available

    for event in events:
        if event.get("kind") != "consistent64_precision_transition":
            continue
        retry_history = event.get("retry_history", ())
        for field, width in (("z", z.numel()), ("x", x.numel()), ("direction", z.numel()),
                             ("trial_z", z.numel()), ("trial_x", x.numel())):
            rows = torch.full((len(retry_history), width), float("nan"), dtype=torch.float64, device=z.device)
            available = torch.zeros(len(retry_history), dtype=torch.bool, device=z.device)
            for index, record in enumerate(retry_history):
                value = record.get(field)
                if value is not None:
                    rows[index] = torch.as_tensor(value, dtype=torch.float64, device=z.device).reshape(-1)
                    available[index] = True
            key = f"arms/{name}/precision_retry64/{field}_history"
            bundle[key] = rows
            bundle[key + "_available"] = available


def _classification(status: str) -> str:
    return classify_newton_terminal_status(status)


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).parent
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("twelve_arm.py", "descent.py", "newton.py", "operators.py", "geometry.py", "settings.py", "robust_irn.py")
    }


def run_twelve_arm_target(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    *,
    target_id: str,
    part_i_settings: PartISettings | None = None,
    newton_settings: NewtonSettings | None = None,
    operator_settings: Any = None,
    iso_exp_settings: Any = None,
    progress_callback: Callable[[PartIProgressEvent], None] | None = None,
    stage_runner: Callable[[str, Callable[[], Any]], Any] | None = None,
    descent_runner: Callable[..., Any] = run_descent_policy,
    continuation_runner: Callable[..., Any] = run_descent_continuation,
    newton_runner: Callable[..., Any] = run_full_newton,
) -> TwelveArmTargetResult:
    """Evaluate twelve arms, optionally caching each completed kernel stage.

    ``stage_runner(key, compute)`` may return a validated cached raw result or
    execute/persist ``compute``.  Its keys are ``prefix/{policy}``,
    ``continuation/{policy}``, and ``newton/{policy}+{rn|irn}``.  Numerical failure
    results are terminal outcomes; exceptions from persistence or programming
    errors propagate so an interrupted run can resume without false completion.
    """

    if not isinstance(target_id, str) or not target_id:
        raise ValueError("target_id must be a nonempty string")
    settings = default_twelve_arm_settings() if part_i_settings is None else part_i_settings
    if not isinstance(settings, PartISettings):
        raise TypeError("part_i_settings must be PartISettings")
    if settings.max_warm_start_steps != settings.max_descent_steps:
        raise ValueError("the twelve-arm switch deadline must equal the full descent budget")
    frozen_newton = NewtonSettings(
        max_iter=settings.max_newton_steps,
        common_residual_tolerance=settings.convergence_tolerance,
    ) if newton_settings is None else newton_settings
    if not isinstance(frozen_newton, NewtonSettings):
        raise TypeError("newton_settings must be NewtonSettings")
    if (frozen_newton.max_iter != settings.max_newton_steps or
            frozen_newton.common_residual_tolerance != settings.convergence_tolerance):
        raise ValueError("Newton settings must match the twelve-arm budget and tolerance")
    coordinate = _tensor(z0, name="z0")
    if coordinate.ndim != 1 or not coordinate.is_floating_point():
        raise ValueError("z0 must be a one-dimensional floating-point tensor")
    datum_tensor = _tensor(torch.as_tensor(datum), name="datum")
    kwargs: dict[str, Any] = {}
    if operator_settings is not None:
        kwargs["operator_settings"] = operator_settings
    if iso_exp_settings is not None:
        kwargs["iso_exp_settings"] = iso_exp_settings
    execute = (lambda key, compute: compute()) if stage_runner is None else stage_runner
    arms: list[dict[str, Any]] = []
    warm_starts: list[dict[str, Any]] = []
    physical: list[CostStage] = []
    tensors = {"target/z_initial": coordinate.detach().clone(), "target/datum": datum_tensor.detach().clone()}

    def progress(stage: str, method: str, result: Any | None = None) -> None:
        if progress_callback is not None:
            progress_callback(PartIProgressEvent(
                target_id=target_id, stage=stage, method=method,
                status=None if result is None else str(result.status),
                num_steps=None if result is None else int(result.num_steps),
                common_residual=None if result is None else float(result.common_residual_final),
            ))

    def save_arm(name: str, policy: str, suffix: str, result: Any, *, status: str,
                 prefix_steps: int, suffix_steps: int, switch_step: int | None,
                 eligible: dict[str, bool], checkpoint_sha: str | None,
                 stages: list[CostStage], history: list[dict[str, Any]],
                 z_trajectory: Tensor, x_trajectory: Tensor, newton_started: bool,
                 message: str | None = None) -> None:
        descent_steps = prefix_steps + (suffix_steps if suffix == "descent" else 0)
        newton_steps = 0 if suffix == "descent" else suffix_steps
        arms.append(_json({
            "name": name, "descent_policy": policy, "suffix": suffix,
            "status": status, "classification": _classification(status),
            "message": str(result.message) if message is None else message,
            "num_steps": descent_steps + newton_steps, "descent_steps": descent_steps,
            "newton_steps": newton_steps, "objective_final": float(result.objective_final),
            "common_residual_final": float(result.common_residual_final),
            "costs": _ledger(stages), "switch_step": switch_step,
            "eligible_by": eligible, "newton_eligible": switch_step is not None,
            "newton_started": newton_started, "checkpoint_sha256": checkpoint_sha,
            "history": history,
            "final_consecutive_alpha_one": history[-1].get("consecutive_alpha_one", 0) if history else 0,
            "max_consecutive_alpha_one": max((row.get("consecutive_alpha_one", 0) for row in history), default=0),
        }))
        for field in ("z_final", "x_final"):
            tensors[f"arms/{name}/{field}"] = _tensor(getattr(result, field), name=field)
        tensors[f"arms/{name}/z_trajectory"] = z_trajectory.detach().clone()
        tensors[f"arms/{name}/x_trajectory"] = x_trajectory.detach().clone()

    for policy in DESCENT_POLICIES:
        progress("descent_prefix_started", policy)
        prefix = execute(f"prefix/{policy}", lambda policy=policy: descent_runner(
            geometry, datum_tensor.detach().clone(), coordinate.detach().clone(), policy,
            switch_residual=settings.switch_residual, max_steps=settings.max_warm_start_steps,
            fixed_step_size=settings.fixed_step_size, **kwargs,
        ))
        _validate_descent(prefix, coordinate, settings.max_warm_start_steps)
        prefix_steps = int(prefix.num_steps)
        prefix_status = str(prefix.status)
        residual = float(prefix.common_residual_final)
        valid_switch = (prefix_status in {"switch_residual", "residual_tolerance"}
                        and math.isfinite(residual) and residual < settings.switch_residual)
        if prefix_status == "switch_residual" and not valid_switch:
            prefix_status = "switch_contract_failed"
        if valid_switch:
            for record in getattr(prefix, "history", ()):
                values = _members(record)
                rho = values.get("common_residual")
                if (rho is not None and math.isfinite(float(rho)) and
                        float(rho) < settings.switch_residual and int(values["iteration"]) < prefix_steps):
                    raise ValueError("descent runner did not stop at the first strict switch crossing")
        switch_step = prefix_steps if valid_switch else None
        eligible = {str(limit): switch_step is not None and switch_step <= limit for limit in ELIGIBILITY_MILESTONES}
        checkpoint = _tensor(prefix.z_final, name="z_final")
        ambient_checkpoint = _tensor(prefix.x_final, name="x_final")
        checkpoint_sha = _sha256(checkpoint) if valid_switch else None
        prefix_stage = _cost_stage(f"prefix/{policy}", prefix.costs)
        physical.append(prefix_stage)
        prefix_history = _history(prefix, stage="descent_prefix")
        warm_starts.append(_json({
            "policy": policy, "status": prefix_status, "num_steps": prefix_steps,
            "switch_step": switch_step, "eligible_by": eligible,
            "checkpoint_sha256": checkpoint_sha, "objective": float(prefix.objective_final),
            "common_residual": residual, "costs": dict(prefix_stage.values),
            "history": prefix_history,
        }))
        if valid_switch:
            tensors[f"warm_starts/{policy}/z_checkpoint"] = checkpoint.detach().clone()
            tensors[f"warm_starts/{policy}/x_checkpoint"] = ambient_checkpoint.detach().clone()
        progress("descent_prefix_completed", policy, prefix)

        # A failure is terminal.  A valid switch at step 100 still launches
        # Newton, but never calls a zero-budget continuation.
        converged_checkpoint = valid_switch and residual <= settings.convergence_tolerance
        remaining = settings.max_descent_steps - prefix_steps
        continuation = None
        baseline_stages = [prefix_stage]
        baseline_history = list(prefix_history)
        z_baseline = _tensor(prefix.z_trajectory, name="z_trajectory")
        x_baseline = _tensor(prefix.x_trajectory, name="x_trajectory")
        baseline_status = "residual_tolerance" if converged_checkpoint else prefix_status
        if valid_switch and not converged_checkpoint and remaining > 0:
            progress("descent_continuation_started", policy)
            continuation = execute(f"continuation/{policy}", lambda policy=policy: continuation_runner(
                geometry, datum_tensor.detach().clone(), checkpoint.detach().clone(), policy,
                residual_tolerance=settings.convergence_tolerance, max_steps=remaining,
                fixed_step_size=settings.fixed_step_size, **kwargs,
            ))
            _validate_descent(continuation, checkpoint, remaining)
            continuation_stage = _cost_stage(f"continuation/{policy}", continuation.costs)
            physical.append(continuation_stage)
            baseline_stages.append(continuation_stage)
            baseline_status = str(continuation.status)
            continued_history = _history(
                continuation, stage="descent_continuation", offset=prefix_steps,
                elapsed_offset=float(dict(prefix_stage.values).get("wall_time_seconds", 0.0)),
                carried_full_steps=int(getattr(prefix, "final_consecutive_alpha_one", 0)),
            )
            baseline_history = prefix_history[:-1] + continued_history
            z_baseline = _stitch(z_baseline, continuation.z_trajectory)
            x_baseline = _stitch(x_baseline, continuation.x_trajectory)
            progress("descent_continuation_completed", policy, continuation)
        elif valid_switch and not converged_checkpoint and remaining == 0:
            baseline_status = "max_iter"
        baseline_result = prefix if continuation is None else continuation
        baseline_suffix_steps = 0 if continuation is None else int(continuation.num_steps)
        baseline_history = _terminal_history(
            baseline_history, status=baseline_status, steps=prefix_steps + baseline_suffix_steps,
            objective=float(baseline_result.objective_final), residual=float(baseline_result.common_residual_final),
            stage="descent_prefix" if continuation is None else "descent_continuation",
            local_steps=prefix_steps if continuation is None else baseline_suffix_steps,
        )
        save_arm(policy, policy, "descent", baseline_result, status=baseline_status,
                 prefix_steps=prefix_steps, suffix_steps=baseline_suffix_steps,
                 switch_step=switch_step, eligible=eligible, checkpoint_sha=checkpoint_sha,
                 stages=baseline_stages, history=baseline_history, z_trajectory=z_baseline,
                 x_trajectory=x_baseline, newton_started=False)

        for public, internal in ((RN, RN), ("irn", IRN_EXACT)):
            name = f"{policy}+{public}"
            if not valid_switch or converged_checkpoint:
                status = "residual_tolerance" if converged_checkpoint else (
                    "warm_start_budget_exhausted" if prefix_status in {"max_iter", "iteration_cap_reached"}
                    else f"warm_start_{prefix_status}"
                )
                history = _terminal_history(
                    list(prefix_history), status=status, steps=prefix_steps,
                    objective=float(prefix.objective_final), residual=residual,
                    stage="descent_prefix", local_steps=prefix_steps,
                )
                save_arm(name, policy, public, prefix, status=status, prefix_steps=prefix_steps,
                         suffix_steps=0, switch_step=switch_step, eligible=eligible,
                         checkpoint_sha=checkpoint_sha, stages=[prefix_stage], history=history,
                         z_trajectory=prefix.z_trajectory, x_trajectory=prefix.x_trajectory,
                         newton_started=False, message=(
                             "the switch checkpoint already satisfies convergence; no Newton updates needed"
                             if converged_checkpoint else "no valid switch checkpoint; Newton was not started"
                         ))
                continue
            progress("newton_started", name)
            newton = execute(f"newton/{name}", lambda internal=internal: newton_runner(
                geometry, datum_tensor.detach().clone(), checkpoint.detach().clone(), internal,
                newton_settings=frozen_newton, prefix_costs=prefix.costs,
                cross_check_split=False, escape_radius=settings.escape_radius, **kwargs,
            ))
            if not 0 <= int(newton.num_steps) <= settings.max_newton_steps:
                raise ValueError("Newton kernel reported steps outside its budget")
            if (str(newton.status) in {"max_iter", "iteration_cap_reached"}
                    and int(newton.num_steps) != settings.max_newton_steps):
                raise ValueError("Newton cap status must exhaust its configured budget")
            if _sha256(newton.z_start) != checkpoint_sha:
                raise ValueError("Newton kernel did not use the byte-identical switch checkpoint")
            newton_stage = _cost_stage(f"newton/{name}", newton.suffix_costs)
            physical.append(newton_stage)
            z_suffix, x_suffix = _newton_trajectories(newton, checkpoint, ambient_checkpoint)
            history = prefix_history[:-1] + _history(newton, stage="newton_suffix", offset=prefix_steps)
            history = _terminal_history(
                history, status=str(newton.status), steps=prefix_steps + int(newton.num_steps),
                objective=float(newton.objective_final), residual=float(newton.common_residual_final),
                stage="newton_suffix", local_steps=int(newton.num_steps),
            )
            save_arm(name, policy, public, newton, status=str(newton.status), prefix_steps=prefix_steps,
                     suffix_steps=int(newton.num_steps), switch_step=switch_step, eligible=eligible,
                     checkpoint_sha=checkpoint_sha, stages=[prefix_stage, newton_stage], history=history,
                     z_trajectory=_stitch(prefix.z_trajectory, z_suffix),
                     x_trajectory=_stitch(prefix.x_trajectory, x_suffix), newton_started=True)
            _newton_vectors(tensors, name, newton, checkpoint, ambient_checkpoint)
            progress("newton_completed", name, newton)

    summary = _json({
        "schema_version": SCHEMA_VERSION, "study": STUDY_NAME, "target_id": target_id,
        "status": "completed", "arm_names": list(ARM_NAMES), "arms": arms,
        "warm_starts": warm_starts, "physical_costs": _ledger(physical),
        "runtime_dtype": str(coordinate.dtype).removeprefix("torch."),
        "runtime_device": str(coordinate.device),
        "initial_coordinate_sha256": _sha256(coordinate), "datum_sha256": _sha256(datum_tensor),
        "configuration": {
            "arm_names": list(ARM_NAMES),
            "selected_pairs": [name for name in ARM_NAMES if "+" in name],
            "switch_rule": "strict_less_than", "switch_residual": settings.switch_residual,
            "switch_checkpoint": "first_qualifying_state_including_step_zero_and_budget_endpoint",
            "max_warm_start_steps": settings.max_warm_start_steps,
            "eligibility_milestones": list(ELIGIBILITY_MILESTONES),
            "convergence_rule": "less_than_or_equal", "convergence_tolerance": settings.convergence_tolerance,
            "max_descent_steps_total": settings.max_descent_steps,
            "max_newton_steps": settings.max_newton_steps, "fixed_step_size": settings.fixed_step_size,
            "escape_radius": settings.escape_radius, "exact_irn_solver": "projected_nullspace",
            "split_irn_role": "diagnostic_cross_check_only", "split_cross_check_requested": False,
            "newton_settings": frozen_newton, "operator_settings": operator_settings,
            "iso_exp_settings": iso_exp_settings,
            "runtime_dtype": str(coordinate.dtype).removeprefix("torch."),
            "runtime_device": str(coordinate.device),
            "initial_coordinate_sha256": _sha256(coordinate), "datum_sha256": _sha256(datum_tensor),
        },
        "source_hashes": _source_hashes(),
        "cost_accounting": {
            "arm_costs": "prefix plus its own suffix, including shared prefix in every arm",
            "physical_costs": "each persisted prefix, continuation, and Newton stage counted once; includes earlier resumable work",
        },
    })
    return TwelveArmTargetResult(target_id, summary, tensors)
