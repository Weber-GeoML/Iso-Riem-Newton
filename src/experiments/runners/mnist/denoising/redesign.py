"""Selected descent/Newton orchestration for the redesigned MNIST Part I.

One run selects any subset of the four approved descent policies crossed with
RN or projected-nullspace exact IRN.  A descent prefix is evaluated exactly
once per target and policy, stopped at the first strict crossing ``rho < 0.3``
or after 20 accepted steps, and reused by every selected Newton suffix for that
policy.  Prefix-budget exhaustion is an empirical warm-start failure.  After a
successful switch, the matching first-order control continues the same descent
policy to ``rho <= 0.002`` without exceeding the unchanged shared 100-step
total descent budget.

This module is orchestration only.  It neither changes the numerical kernels
nor performs a scientific run at import time.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .artifacts import ArtifactPersistenceResult, persist_numerical_artifacts
from .descent import (
    DESCENT_POLICIES,
    run_descent_continuation,
    run_descent_policy,
)
from .newton import (
    IRN_EXACT,
    RN,
    classify_newton_terminal_status,
    run_full_newton,
)
from .settings import MethodPairSettings, NewtonSettings, PartISettings


Tensor = torch.Tensor
Numeric = int | float
Runner = Callable[..., Any]
ProgressCallback = Callable[["PartIProgressEvent"], None]
PartIPlotter = Callable[
    ["RedesignedPartIResult", Path], Mapping[str, str | Path] | None
]

PUBLIC_IRN = "irn"
PUBLIC_NEWTON_METHODS = (RN, PUBLIC_IRN)
INTERNAL_NEWTON_METHODS = {RN: RN, PUBLIC_IRN: IRN_EXACT}
ALL_METHOD_PAIRS = tuple(
    (descent, newton)
    for descent in DESCENT_POLICIES
    for newton in PUBLIC_NEWTON_METHODS
)

SCHEMA_VERSION = 3
STUDY_NAME = "part_i_selected_descent_newton_pairs"
WARM_START_BUDGET_EXHAUSTED = "warm_start_budget_exhausted"


@dataclass(frozen=True)
class PartIMethodPair:
    """One public scientific pair and its internal Newton implementation."""

    descent_policy: str
    newton_method: str
    internal_newton_method: str

    @property
    def name(self) -> str:
        return f"{self.descent_policy}+{self.newton_method}"


@dataclass(frozen=True)
class PartIProgressEvent:
    """One flushed, non-numerical progress boundary within a target run."""

    target_id: str
    stage: str
    method: str
    status: str | None = None
    num_steps: int | None = None
    common_residual: float | None = None

    def format(self) -> str:
        fields = [f"[{self.target_id}]", self.stage, self.method]
        if self.status is not None:
            fields.append(f"status={self.status}")
        if self.num_steps is not None:
            fields.append(f"steps={self.num_steps}")
        if self.common_residual is not None:
            fields.append(f"rho={self.common_residual:.6g}")
        return " | ".join(fields)


@dataclass(frozen=True)
class CostStage:
    label: str
    values: tuple[tuple[str, Numeric], ...]

    def as_dict(self) -> dict[str, Numeric]:
        return dict(self.values)


@dataclass(frozen=True)
class BranchCostLedger:
    """Additive prefix-plus-suffix ledger for one reported branch."""

    stages: tuple[CostStage, ...]
    total: tuple[tuple[str, Numeric], ...]

    @classmethod
    def from_stages(cls, stages: Sequence[CostStage]) -> "BranchCostLedger":
        total: dict[str, Numeric] = {}
        frozen = tuple(stages)
        for stage in frozen:
            for key, value in stage.values:
                total[key] = total.get(key, 0) + value
        return cls(frozen, tuple(sorted(total.items())))

    def stage(self, label: str) -> dict[str, Numeric]:
        for stage in self.stages:
            if stage.label == label:
                return stage.as_dict()
        raise KeyError(label)

    def as_dict(self) -> dict[str, Any]:
        return {
            "stages": [
                {"label": stage.label, "values": stage.as_dict()}
                for stage in self.stages
            ],
            "total": dict(self.total),
        }


@dataclass(frozen=True)
class DescentPrefixRun:
    policy: str
    status: str
    runner_status: str
    message: str
    classification: str
    reached_strict_switch: bool
    num_steps: int
    objective_final: float
    common_residual_final: float
    best_common_residual: float
    best_common_residual_step: int
    checkpoint_sha256: str
    z_checkpoint: tuple[float, ...]
    x_checkpoint: tuple[float, ...]
    dtype: str
    device: str
    costs: CostStage
    result: Any = field(repr=False, compare=False)

    def coordinate_tensor(self) -> Tensor:
        """Materialize an independent copy of the immutable checkpoint."""

        return torch.tensor(
            self.z_checkpoint,
            dtype=_dtype_from_name(self.dtype),
            device=self.device,
        )

    def ambient_tensor(self) -> Tensor:
        return torch.tensor(
            self.x_checkpoint,
            dtype=_dtype_from_name(self.dtype),
            device=self.device,
        )


@dataclass(frozen=True)
class PartIBranchRun:
    name: str
    method: str
    status: str
    message: str
    terminal_classification: str
    num_steps: int
    z_start: Tensor
    z_final: Tensor
    x_final: Tensor
    start_sha256: str
    objective_final: float
    common_residual_final: float
    costs: BranchCostLedger
    result: Any = field(repr=False, compare=False)


@dataclass(frozen=True)
class PartIPairRun:
    pair: PartIMethodPair
    status: str
    message: str
    prefix: DescentPrefixRun
    descent_control: PartIBranchRun | None
    newton: PartIBranchRun | None
    newton_started: bool
    byte_identical_starts: bool | None


@dataclass(frozen=True)
class RedesignedPartIResult:
    schema_version: int
    study: str
    target_id: str
    status: str
    message: str
    switch_residual: float
    convergence_tolerance: float
    max_warm_start_steps: int
    max_descent_steps: int
    max_newton_steps: int
    fixed_step_size: float
    runtime_dtype: str
    runtime_device: str
    initial_coordinate_sha256: str
    datum_sha256: str
    selected_pairs: tuple[PartIMethodPair, ...]
    prefixes: tuple[DescentPrefixRun, ...]
    descent_continuations: tuple[PartIBranchRun, ...]
    pairs: tuple[PartIPairRun, ...]
    z_initial: Tensor = field(repr=False, compare=False)
    datum: Tensor = field(repr=False, compare=False)


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _dtype_from_name(name: str) -> torch.dtype:
    value = getattr(torch, name, None)
    if not isinstance(value, torch.dtype):
        raise ValueError(f"unrecognized torch dtype {name!r}")
    return value


def _coordinate(value: Tensor) -> Tensor:
    result = torch.as_tensor(value)
    if result.ndim != 1 or not result.is_floating_point():
        raise ValueError("z0 must be a one-dimensional floating-point tensor")
    return result.detach().clone()


def _tensor(value: Any, *, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"runner result {name} must be a tensor")
    return value.detach().clone()


def _tensor_sha256(value: Tensor) -> str:
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(_dtype_name(tensor.dtype).encode("ascii"))
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _tensor_tuple(value: Tensor) -> tuple[float, ...]:
    return tuple(float(item) for item in value.detach().cpu().reshape(-1))


def _cost_values(costs: Any) -> dict[str, Numeric]:
    if costs is None:
        return {}
    if isinstance(costs, Mapping):
        source = costs.items()
    elif is_dataclass(costs) and not isinstance(costs, type):
        source = ((item.name, getattr(costs, item.name)) for item in fields(costs))
    else:
        source = vars(costs).items()
    result: dict[str, Numeric] = {}
    for key, value in source:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        result[str(key)] = value
    return result


def _cost_stage(label: str, costs: Any) -> CostStage:
    return CostStage(label, tuple(sorted(_cost_values(costs).items())))


def _normalise_pair(value: Any) -> PartIMethodPair:
    if isinstance(value, PartIMethodPair):
        descent = value.descent_policy
        newton = value.newton_method
    elif isinstance(value, MethodPairSettings):
        descent = value.descent
        newton = value.newton
    elif (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
    ):
        descent = str(value[0])
        newton = str(value[1])
    else:
        raise TypeError(
            "selected pairs must be PartIMethodPair, MethodPairSettings, "
            "or two-item (descent, newton) sequences"
        )

    if descent not in DESCENT_POLICIES:
        raise ValueError(f"unrecognized descent policy {descent!r}")
    if newton == IRN_EXACT:
        newton = PUBLIC_IRN
    if newton not in PUBLIC_NEWTON_METHODS:
        raise ValueError(
            f"Newton method must be one of {PUBLIC_NEWTON_METHODS}; "
            "split IRN is diagnostic-only"
        )
    return PartIMethodPair(descent, newton, INTERNAL_NEWTON_METHODS[newton])


def _normalise_pairs(
    selected_pairs: Sequence[Any] | None,
    settings: PartISettings,
) -> tuple[PartIMethodPair, ...]:
    source: Sequence[Any] = (
        settings.default_pairs if selected_pairs is None else selected_pairs
    )
    pairs = tuple(_normalise_pair(value) for value in source)
    if not pairs:
        raise ValueError("at least one Part I method pair must be selected")
    names = tuple(pair.name for pair in pairs)
    if len(set(names)) != len(names):
        raise ValueError("selected Part I method pairs must be unique")
    return pairs


def _validate_settings(settings: PartISettings) -> None:
    if not isinstance(settings, PartISettings):
        raise TypeError("part_i_settings must be a PartISettings instance")
    if not 0.0 < settings.convergence_tolerance < settings.switch_residual:
        raise ValueError("convergence tolerance must be below the switch residual")
    if (
        settings.max_warm_start_steps <= 0
        or settings.max_descent_steps <= 0
        or settings.max_newton_steps <= 0
    ):
        raise ValueError("Part I budgets must be positive")
    if settings.max_warm_start_steps > settings.max_descent_steps:
        raise ValueError("warm-start budget cannot exceed total descent budget")
    if not math.isfinite(settings.fixed_step_size) or settings.fixed_step_size <= 0:
        raise ValueError("fixed step size must be finite and positive")


def _newton_settings(
    settings: PartISettings,
    supplied: NewtonSettings | None,
) -> NewtonSettings:
    if supplied is None:
        return NewtonSettings(
            max_iter=settings.max_newton_steps,
            common_residual_tolerance=settings.convergence_tolerance,
        )
    if not isinstance(supplied, NewtonSettings):
        raise TypeError("newton_settings must be a NewtonSettings instance")
    if supplied.max_iter != settings.max_newton_steps:
        raise ValueError("NewtonSettings.max_iter must match the Part I budget")
    if supplied.common_residual_tolerance != settings.convergence_tolerance:
        raise ValueError(
            "NewtonSettings common tolerance must match the Part I tolerance"
        )
    return supplied


def _runner_kwargs(
    *,
    operator_settings: Any,
    iso_exp_settings: Any,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if operator_settings is not None:
        result["operator_settings"] = operator_settings
    if iso_exp_settings is not None:
        result["iso_exp_settings"] = iso_exp_settings
    return result


def _prefix_classification(status: str) -> str:
    if status == "switch_residual":
        return "ready"
    return "failed"


def _descent_terminal_classification(status: str) -> str:
    if status == "residual_tolerance":
        return "converged"
    if status in {"max_iter", "iteration_cap_reached"}:
        return "inconclusive"
    return "failed"


def _prefix_record(
    policy: str,
    result: Any,
    *,
    switch_residual: float,
    max_steps: int,
) -> DescentPrefixRun:
    raw_status = str(result.status)
    num_steps = int(result.num_steps)
    residual = float(result.common_residual_final)
    strict_crossing = (
        raw_status == "switch_residual"
        and math.isfinite(residual)
        and residual < switch_residual
    )
    if raw_status == "switch_residual" and not strict_crossing:
        status = "switch_contract_failed"
        message = (
            f"descent runner reported switch_residual at rho={residual}, "
            f"which does not satisfy strict rho < {switch_residual}"
        )
        classification = "failed"
    elif raw_status in {"max_iter", "iteration_cap_reached"}:
        if num_steps == max_steps:
            status = WARM_START_BUDGET_EXHAUSTED
            message = (
                "warm-start construction failed to reach strict rho < "
                f"{switch_residual} within {max_steps} accepted descent steps"
            )
        else:
            status = "warm_start_budget_contract_failed"
            message = (
                f"descent runner reported {raw_status!r} after {num_steps} steps; "
                f"the configured warm-start budget is {max_steps}"
            )
        classification = "failed"
    else:
        status = raw_status
        message = str(result.message)
        classification = _prefix_classification(raw_status)

    residual_candidates: list[tuple[float, int]] = []
    for record in getattr(result, "history", ()):
        record_residual = float(getattr(record, "common_residual", float("nan")))
        record_step = int(getattr(record, "iteration", -1))
        if math.isfinite(record_residual) and record_step >= 0:
            residual_candidates.append((record_residual, record_step))
    if math.isfinite(residual):
        residual_candidates.append((residual, num_steps))
    if residual_candidates:
        best_residual, best_residual_step = min(
            residual_candidates,
            key=lambda item: (item[0], item[1]),
        )
    else:
        best_residual, best_residual_step = float("nan"), -1

    z_checkpoint = _tensor(result.z_final, name="z_final")
    x_checkpoint = _tensor(result.x_final, name="x_final")
    return DescentPrefixRun(
        policy=policy,
        status=status,
        runner_status=raw_status,
        message=message,
        classification=classification,
        reached_strict_switch=strict_crossing,
        num_steps=num_steps,
        objective_final=float(result.objective_final),
        common_residual_final=residual,
        best_common_residual=best_residual,
        best_common_residual_step=best_residual_step,
        checkpoint_sha256=_tensor_sha256(z_checkpoint),
        z_checkpoint=_tensor_tuple(z_checkpoint),
        x_checkpoint=_tensor_tuple(x_checkpoint),
        dtype=_dtype_name(z_checkpoint.dtype),
        device=str(z_checkpoint.device),
        costs=_cost_stage("descent_prefix", result.costs),
        result=result,
    )


def _descent_branch(
    policy: str,
    result: Any,
    prefix: DescentPrefixRun,
) -> PartIBranchRun:
    trajectory = _tensor(result.z_trajectory, name="z_trajectory")
    if trajectory.ndim != 2 or trajectory.shape[0] == 0:
        raise ValueError(
            "descent continuation must retain its initial trajectory state"
        )
    start = trajectory[0].detach().clone()
    return PartIBranchRun(
        name=f"{policy}_continuation",
        method=policy,
        status=str(result.status),
        message=str(result.message),
        terminal_classification=_descent_terminal_classification(str(result.status)),
        num_steps=int(result.num_steps),
        z_start=start,
        z_final=_tensor(result.z_final, name="z_final"),
        x_final=_tensor(result.x_final, name="x_final"),
        start_sha256=_tensor_sha256(start),
        objective_final=float(result.objective_final),
        common_residual_final=float(result.common_residual_final),
        costs=BranchCostLedger.from_stages(
            (
                prefix.costs,
                _cost_stage("descent_suffix", result.costs),
            )
        ),
        result=result,
    )


def _newton_branch(
    pair: PartIMethodPair,
    result: Any,
    prefix: DescentPrefixRun,
) -> PartIBranchRun:
    start = _tensor(result.z_start, name="z_start")
    return PartIBranchRun(
        name=f"{pair.name}_newton",
        method=pair.newton_method,
        status=str(result.status),
        message=str(result.message),
        terminal_classification=classify_newton_terminal_status(str(result.status)),
        num_steps=int(result.num_steps),
        z_start=start,
        z_final=_tensor(result.z_final, name="z_final"),
        x_final=_tensor(result.x_final, name="x_final"),
        start_sha256=_tensor_sha256(start),
        objective_final=float(result.objective_final),
        common_residual_final=float(result.common_residual_final),
        costs=BranchCostLedger.from_stages(
            (
                prefix.costs,
                _cost_stage("newton_suffix", result.suffix_costs),
            )
        ),
        result=result,
    )


def run_redesigned_part_i(
    geometry: Any,
    datum: Tensor,
    z0: Tensor,
    *,
    target_id: str = "target",
    selected_pairs: Sequence[Any] | None = None,
    part_i_settings: PartISettings | None = None,
    newton_settings: NewtonSettings | None = None,
    operator_settings: Any = None,
    iso_exp_settings: Any = None,
    cross_check_split: bool = False,
    descent_runner: Runner = run_descent_policy,
    continuation_runner: Runner = run_descent_continuation,
    newton_runner: Runner = run_full_newton,
    progress_callback: ProgressCallback | None = None,
) -> RedesignedPartIResult:
    """Run selected Part I pairs without duplicating physical warm starts.

    The function performs no online method selection.  Each selected pair is a
    separate scientific arm, while pairs sharing a descent policy reuse one
    deeply copied checkpoint and one matching first-order continuation.
    """

    settings = PartISettings() if part_i_settings is None else part_i_settings
    _validate_settings(settings)
    if not isinstance(target_id, str) or not target_id:
        raise ValueError("target_id must be a nonempty string")
    coordinate = _coordinate(z0)
    datum_tensor = torch.as_tensor(datum).detach().clone()
    pairs = _normalise_pairs(selected_pairs, settings)
    frozen_newton_settings = _newton_settings(settings, newton_settings)
    common_kwargs = _runner_kwargs(
        operator_settings=operator_settings,
        iso_exp_settings=iso_exp_settings,
    )

    unique_policies = tuple(dict.fromkeys(pair.descent_policy for pair in pairs))
    prefix_by_policy: dict[str, DescentPrefixRun] = {}
    continuation_by_policy: dict[str, PartIBranchRun] = {}

    for policy in unique_policies:
        if progress_callback is not None:
            progress_callback(
                PartIProgressEvent(
                    target_id=target_id,
                    stage="descent_prefix_started",
                    method=policy,
                )
            )
        prefix_result = descent_runner(
            geometry,
            datum_tensor,
            coordinate.detach().clone(),
            policy,
            switch_residual=settings.switch_residual,
            max_steps=settings.max_warm_start_steps,
            fixed_step_size=settings.fixed_step_size,
            **common_kwargs,
        )
        reported_prefix_steps = int(prefix_result.num_steps)
        if (
            reported_prefix_steps < 0
            or reported_prefix_steps > settings.max_warm_start_steps
        ):
            raise ValueError(
                "descent prefix reported steps outside the warm-start budget"
            )
        prefix = _prefix_record(
            policy,
            prefix_result,
            switch_residual=settings.switch_residual,
            max_steps=settings.max_warm_start_steps,
        )
        prefix_by_policy[policy] = prefix
        if progress_callback is not None:
            progress_callback(
                PartIProgressEvent(
                    target_id=target_id,
                    stage="descent_prefix_completed",
                    method=policy,
                    status=prefix.status,
                    num_steps=prefix.num_steps,
                    common_residual=prefix.common_residual_final,
                )
            )
        if not prefix.reached_strict_switch:
            continue

        remaining = settings.max_descent_steps - prefix.num_steps
        if progress_callback is not None:
            progress_callback(
                PartIProgressEvent(
                    target_id=target_id,
                    stage="descent_continuation_started",
                    method=policy,
                )
            )
        continuation_result = continuation_runner(
            geometry,
            datum_tensor,
            prefix.coordinate_tensor(),
            policy,
            residual_tolerance=settings.convergence_tolerance,
            max_steps=remaining,
            fixed_step_size=settings.fixed_step_size,
            **common_kwargs,
        )
        continuation = _descent_branch(policy, continuation_result, prefix)
        if continuation.num_steps < 0 or prefix.num_steps + continuation.num_steps > (
            settings.max_descent_steps
        ):
            raise ValueError(
                "descent continuation exceeded the shared total descent budget"
            )
        continuation_by_policy[policy] = continuation
        if progress_callback is not None:
            progress_callback(
                PartIProgressEvent(
                    target_id=target_id,
                    stage="descent_continuation_completed",
                    method=policy,
                    status=continuation.status,
                    num_steps=continuation.num_steps,
                    common_residual=continuation.common_residual_final,
                )
            )

    pair_runs: list[PartIPairRun] = []
    any_start_mismatch = False
    for pair in pairs:
        prefix = prefix_by_policy[pair.descent_policy]
        if not prefix.reached_strict_switch:
            pair_status = (
                prefix.status
                if prefix.status.startswith("warm_start_")
                else f"warm_start_{prefix.status}"
            )
            pair_runs.append(
                PartIPairRun(
                    pair=pair,
                    status=pair_status,
                    message=(
                        "warm-start construction did not reach strict rho < "
                        f"{settings.switch_residual}; no Newton suffix was run: "
                        f"{prefix.message}"
                    ),
                    prefix=prefix,
                    descent_control=None,
                    newton=None,
                    newton_started=False,
                    byte_identical_starts=None,
                )
            )
            continue

        control = continuation_by_policy[pair.descent_policy]
        newton_kwargs = dict(common_kwargs)
        newton_kwargs.update(
            {
                "newton_settings": frozen_newton_settings,
                "prefix_costs": prefix.result.costs,
                "cross_check_split": (
                    bool(cross_check_split) and pair.internal_newton_method == IRN_EXACT
                ),
                "escape_radius": settings.escape_radius,
            }
        )
        if progress_callback is not None:
            progress_callback(
                PartIProgressEvent(
                    target_id=target_id,
                    stage="newton_started",
                    method=pair.name,
                )
            )
        newton_result = newton_runner(
            geometry,
            datum_tensor,
            prefix.coordinate_tensor(),
            pair.internal_newton_method,
            **newton_kwargs,
        )
        newton = _newton_branch(pair, newton_result, prefix)
        if progress_callback is not None:
            progress_callback(
                PartIProgressEvent(
                    target_id=target_id,
                    stage="newton_completed",
                    method=pair.name,
                    status=newton.status,
                    num_steps=newton.num_steps,
                    common_residual=newton.common_residual_final,
                )
            )
        if newton.num_steps < 0 or newton.num_steps > settings.max_newton_steps:
            raise ValueError("Newton suffix reported steps outside its 20-step budget")
        starts_identical = (
            len(
                {
                    prefix.checkpoint_sha256,
                    control.start_sha256,
                    newton.start_sha256,
                }
            )
            == 1
        )
        if starts_identical:
            status = "completed"
            message = (
                "the byte-identical descent-control and Newton suffixes completed; "
                "their precise terminal statuses are recorded separately"
            )
        else:
            status = "branch_start_mismatch"
            message = (
                "the continuation and Newton runners did not report the shared "
                "byte-identical checkpoint"
            )
            any_start_mismatch = True
        pair_runs.append(
            PartIPairRun(
                pair=pair,
                status=status,
                message=message,
                prefix=prefix,
                descent_control=control,
                newton=newton,
                newton_started=True,
                byte_identical_starts=starts_identical,
            )
        )

    ready_count = sum(item.reached_strict_switch for item in prefix_by_policy.values())
    if any_start_mismatch:
        status = "branch_start_mismatch"
        message = "at least one selected pair did not preserve its checkpoint bytes"
    elif ready_count == 0:
        status = "no_warm_starts"
        message = "no selected descent policy reached the strict switch threshold"
    elif ready_count < len(prefix_by_policy):
        status = "completed_with_warm_start_failures"
        message = (
            "ready policies completed their branches; at least one other policy "
            "failed warm-start construction and launched no Newton suffix"
        )
    else:
        status = "completed"
        message = "all selected Part I pairs were evaluated from shared checkpoints"

    return RedesignedPartIResult(
        schema_version=SCHEMA_VERSION,
        study=STUDY_NAME,
        target_id=target_id,
        status=status,
        message=message,
        switch_residual=float(settings.switch_residual),
        convergence_tolerance=float(settings.convergence_tolerance),
        max_warm_start_steps=int(settings.max_warm_start_steps),
        max_descent_steps=int(settings.max_descent_steps),
        max_newton_steps=int(settings.max_newton_steps),
        fixed_step_size=float(settings.fixed_step_size),
        runtime_dtype=_dtype_name(coordinate.dtype),
        runtime_device=str(coordinate.device),
        initial_coordinate_sha256=_tensor_sha256(coordinate),
        datum_sha256=_tensor_sha256(datum_tensor),
        selected_pairs=pairs,
        prefixes=tuple(prefix_by_policy[policy] for policy in unique_policies),
        descent_continuations=tuple(
            continuation_by_policy[policy]
            for policy in unique_policies
            if policy in continuation_by_policy
        ),
        pairs=tuple(pair_runs),
        z_initial=coordinate,
        datum=datum_tensor,
    )


def _history_record_summary(record: Any) -> dict[str, Any]:
    """Retain scalar/nested diagnostics while vectors live in the tensor bundle."""

    omitted = {"z", "x", "trial_z", "trial_x", "direction"}
    if is_dataclass(record) and not isinstance(record, type):
        source = ((item.name, getattr(record, item.name)) for item in fields(record))
    else:
        source = vars(record).items()
    return {str(name): value for name, value in source if str(name) not in omitted}


def _prefix_summary(prefix: DescentPrefixRun) -> dict[str, Any]:
    return {
        "policy": prefix.policy,
        "status": prefix.status,
        "runner_status": prefix.runner_status,
        "message": prefix.message,
        "classification": prefix.classification,
        "reached_strict_switch": prefix.reached_strict_switch,
        "num_steps": prefix.num_steps,
        "objective_final": prefix.objective_final,
        "common_residual_final": prefix.common_residual_final,
        "best_common_residual": prefix.best_common_residual,
        "best_common_residual_step": prefix.best_common_residual_step,
        "checkpoint_sha256": prefix.checkpoint_sha256,
        "costs": prefix.costs.as_dict(),
        "history": [
            _history_record_summary(record)
            for record in getattr(prefix.result, "history", ())
        ],
    }


def _branch_summary(branch: PartIBranchRun) -> dict[str, Any]:
    return {
        "name": branch.name,
        "method": branch.method,
        "status": branch.status,
        "message": branch.message,
        "terminal_classification": branch.terminal_classification,
        "num_steps": branch.num_steps,
        "start_sha256": branch.start_sha256,
        "objective_final": branch.objective_final,
        "common_residual_final": branch.common_residual_final,
        "costs": branch.costs.as_dict(),
        "history": [
            _history_record_summary(record)
            for record in getattr(branch.result, "history", ())
        ],
    }


def redesigned_part_i_summary(result: RedesignedPartIResult) -> dict[str, Any]:
    """Build the strict-JSON-ready summary without dropping diagnostics."""

    if not isinstance(result, RedesignedPartIResult):
        raise TypeError("result must be a RedesignedPartIResult")
    continuation_summaries = {
        branch.method: _branch_summary(branch)
        for branch in result.descent_continuations
    }
    return {
        "schema_version": result.schema_version,
        "study": result.study,
        "target_id": result.target_id,
        "status": result.status,
        "message": result.message,
        "configuration": {
            "switch_rule": "strict_less_than",
            "switch_residual": result.switch_residual,
            "convergence_rule": "less_than_or_equal",
            "convergence_tolerance": result.convergence_tolerance,
            "max_warm_start_steps": result.max_warm_start_steps,
            "max_descent_steps_total": result.max_descent_steps,
            "max_newton_steps": result.max_newton_steps,
            "fixed_step_size": result.fixed_step_size,
            "runtime_dtype": result.runtime_dtype,
            "runtime_device": result.runtime_device,
            "initial_coordinate_sha256": result.initial_coordinate_sha256,
            "datum_sha256": result.datum_sha256,
            "exact_irn_solver": "projected_nullspace_exact",
            "split_irn_role": "diagnostic_cross_check_only",
        },
        "selected_pairs": [pair.name for pair in result.selected_pairs],
        "prefixes": [_prefix_summary(prefix) for prefix in result.prefixes],
        "descent_continuations": continuation_summaries,
        "pairs": [
            {
                "name": item.pair.name,
                "descent_policy": item.pair.descent_policy,
                "newton_method": item.pair.newton_method,
                "internal_newton_method": item.pair.internal_newton_method,
                "status": item.status,
                "message": item.message,
                "newton_started": item.newton_started,
                "byte_identical_starts": item.byte_identical_starts,
                "prefix_policy": item.prefix.policy,
                "prefix_status": item.prefix.status,
                "descent_control": (
                    None
                    if item.descent_control is None
                    else continuation_summaries[item.descent_control.method]
                ),
                "newton": (
                    None if item.newton is None else _branch_summary(item.newton)
                ),
            }
            for item in result.pairs
        ],
    }


def _add_newton_history_tensors(
    bundle: dict[str, Tensor],
    prefix: str,
    branch: PartIBranchRun,
) -> None:
    history = tuple(getattr(branch.result, "history", ()))
    if not history:
        return
    z_reference = branch.z_start.detach()
    x_reference = branch.x_final.detach()
    vector_fields = {
        "z": int(z_reference.numel()),
        "x": int(x_reference.numel()),
        "direction": int(z_reference.numel()),
        "trial_z": int(z_reference.numel()),
        "trial_x": int(x_reference.numel()),
    }
    for name, width in vector_fields.items():
        rows = torch.full((len(history), width), float("nan"), dtype=z_reference.dtype)
        available = torch.zeros(len(history), dtype=torch.bool)
        for index, record in enumerate(history):
            value = getattr(record, name, None)
            if value is None:
                continue
            tensor = torch.as_tensor(value, dtype=rows.dtype).reshape(-1)
            if tensor.numel() != width:
                raise ValueError(
                    f"Newton history field {name!r} has inconsistent width"
                )
            rows[index] = tensor.cpu()
            available[index] = True
        bundle[f"{prefix}/{name}_history"] = rows
        bundle[f"{prefix}/{name}_available"] = available

    scalar_fields = (
        "objective",
        "common_residual",
        "q_norm",
        "xi_norm",
        "direction_norm",
        "direction_relative_backward_residual",
        "trial_objective",
        "trial_common_residual",
        "quadratic_ratio",
        "observed_order",
        "iso_scale",
    )
    for name in scalar_fields:
        values = torch.full((len(history),), float("nan"), dtype=torch.float64)
        for index, record in enumerate(history):
            value = getattr(record, name, None)
            if value is not None:
                values[index] = float(value)
        bundle[f"{prefix}/{name}_history"] = values
    bundle[f"{prefix}/iteration"] = torch.tensor(
        [int(getattr(record, "iteration")) for record in history],
        dtype=torch.int64,
    )


def redesigned_part_i_tensor_bundle(
    result: RedesignedPartIResult,
) -> dict[str, Tensor]:
    """Collect every reusable state/trajectory and Newton vector history."""

    if not isinstance(result, RedesignedPartIResult):
        raise TypeError("result must be a RedesignedPartIResult")
    bundle: dict[str, Tensor] = {
        "target/datum": result.datum,
        "target/z_initial": result.z_initial,
    }
    for prefix in result.prefixes:
        key = f"prefix/{prefix.policy}"
        bundle[f"{key}/z_checkpoint"] = prefix.coordinate_tensor()
        bundle[f"{key}/x_checkpoint"] = prefix.ambient_tensor()
        if hasattr(prefix.result, "z_trajectory"):
            bundle[f"{key}/z_trajectory"] = prefix.result.z_trajectory
        if hasattr(prefix.result, "x_trajectory"):
            bundle[f"{key}/x_trajectory"] = prefix.result.x_trajectory
    for branch in result.descent_continuations:
        key = f"continuation/{branch.method}"
        bundle[f"{key}/z_start"] = branch.z_start
        bundle[f"{key}/z_final"] = branch.z_final
        bundle[f"{key}/x_final"] = branch.x_final
        if hasattr(branch.result, "z_trajectory"):
            bundle[f"{key}/z_trajectory"] = branch.result.z_trajectory
        if hasattr(branch.result, "x_trajectory"):
            bundle[f"{key}/x_trajectory"] = branch.result.x_trajectory
    for item in result.pairs:
        if item.newton is None:
            continue
        key = f"pairs/{item.pair.name}/newton"
        bundle[f"{key}/z_start"] = item.newton.z_start
        bundle[f"{key}/z_final"] = item.newton.z_final
        bundle[f"{key}/x_final"] = item.newton.x_final
        _add_newton_history_tensors(bundle, key, item.newton)
    return bundle


def persist_redesigned_part_i_artifacts(
    result: RedesignedPartIResult,
    run_directory: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
    plotter: PartIPlotter | None = None,
) -> ArtifactPersistenceResult:
    """Atomically persist all redesigned Part I diagnostics and tensors."""

    summary = redesigned_part_i_summary(result)
    if metadata is not None:
        summary["metadata"] = dict(metadata)
    if plotter is None:
        adapted_plotter = None
    else:

        def adapted_plotter(directory: Path) -> Mapping[str, str | Path] | None:
            return plotter(result, directory)

    return persist_numerical_artifacts(
        run_directory,
        summary=summary,
        tensors=redesigned_part_i_tensor_bundle(result),
        plotter=adapted_plotter,
    )


__all__ = [
    "ALL_METHOD_PAIRS",
    "BranchCostLedger",
    "CostStage",
    "DescentPrefixRun",
    "PartIBranchRun",
    "PartIMethodPair",
    "PartIProgressEvent",
    "PartIPairRun",
    "PUBLIC_IRN",
    "PUBLIC_NEWTON_METHODS",
    "RedesignedPartIResult",
    "WARM_START_BUDGET_EXHAUSTED",
    "persist_redesigned_part_i_artifacts",
    "redesigned_part_i_summary",
    "redesigned_part_i_tensor_bundle",
    "run_redesigned_part_i",
]
