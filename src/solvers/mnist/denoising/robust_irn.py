"""Versioned coherent64 IRN retry support; no tolerance relaxation or downcast.

Only the solver orchestration decides when a retry is eligible. These helpers
lift an independent chart before derivative evaluation and retain the original
floating-point guard policy. They never change the shared native chart.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import math
from typing import Any

import torch

from .geometry import IsoExpSettings, MNISTPullbackAffineSubspace
from .operators import OperatorFailure, OperatorSettings, iso_correction

LEGACY_IRN_SOLVER = "legacy"
CONSISTENT64_RETRY_V1 = "consistent64_retry_v1"
CONSISTENT64_RETRY_V2 = "consistent64_retry_v2"
IRN_SOLVER_MODES = (LEGACY_IRN_SOLVER, CONSISTENT64_RETRY_V1, CONSISTENT64_RETRY_V2)
ORIENTATION_FAILURE = "the null direction is not numerically longitudinal to xi"


def precision_limited_iso_failure(message: str) -> bool:
    """Retry only the measured scalar-stagnation failure, never caps/nonfinite."""
    return message.startswith("the iso-exp length accuracy is unattainable at scalar precision; best residual=")


def fresh_endpoint_certificate(geometry, z, direction, update, settings):
    """Fresh coherent64 L50/target/endpoint check along the retained ray.

    This certifies an endpoint, not a new float64 Newton equation. The original
    successful native direction is never recomputed or downcast here.
    """
    values = (geometry.y0, geometry.B, z, direction, update.z_next, update.x_next)
    if any(value.dtype != torch.float64 for value in values):
        raise ValueError("coherent64 endpoint certificate received mixed precision")
    model = geometry.diffeomorphism
    if not isinstance(model, torch.nn.Module):
        raise TypeError("coherent64 endpoint certificate requires a lifted model")
    model_values = list(model.parameters()) + list(model.buffers())
    model_values += [v for m in model.modules() for v in vars(m).values() if isinstance(v, torch.Tensor)]
    if any(v.is_floating_point() and v.dtype != torch.float64 for v in model_values):
        raise ValueError("coherent64 endpoint certificate received mixed model precision")
    with torch.enable_grad():
        frame = geometry.frame(z, create_graph=False).detach()
    tangent = frame @ direction
    target_tensor = torch.linalg.vector_norm(tangent)
    with torch.no_grad():
        length_tensor = geometry.discrete_ray_length(z, direction, update.lambda_estimate,
            num_intervals=settings.num_intervals)
        z_next = z + update.lambda_estimate * direction
        x_next = geometry.x(z_next)
    if any(v.dtype != torch.float64 for v in (frame, tangent, target_tensor, length_tensor, x_next)):
        raise ValueError("coherent64 endpoint measurement changed dtype")
    target, length = float(target_tensor), float(length_tensor)
    tolerance = settings.relative_length_tolerance
    residual = abs(length-target)/target if target > 0 else float("inf")
    finite = all(bool(torch.isfinite(v).all()) for v in (*values, frame, tangent, target_tensor, length_tensor, x_next))
    passed = (finite and math.isfinite(residual) and residual <= tolerance
        and target == update.iso_length_target and length == update.iso_length_achieved
        and torch.equal(z_next, update.z_next) and torch.equal(x_next, update.x_next))
    if not passed:
        raise ValueError("the coherent64 fresh endpoint certificate failed")
    return {"kind": "coherent64_endpoint_certificate", "passed": True,
        "arithmetic_dtype": "float64", "target_policy": "fresh_coherent64_frame_tangent_norm",
        "target_length": target, "fresh_length": length, "signed_length_residual": length-target,
        "relative_residual": residual, "relative_length_tolerance": tolerance,
        "num_intervals": settings.num_intervals, "lambda_estimate": update.lambda_estimate,
        "num_doublings": update.num_doublings, "num_bisections": update.num_bisections,
        "bracket_width": update.bracket_width, "stop_cause": "residual_tolerance",
        "direction_identity": tensor_identity(direction), "direction_recomputed": False,
        "z_next_identity": tensor_identity(z_next), "x_next_identity": tensor_identity(x_next),
        "additional_length_evaluations": 1, "additional_frame_evaluations": 1,
        "scope": "L50 endpoint certificate; not continuous arclength or a new Newton-direction certificate"}


def tensor_identity(value: torch.Tensor) -> dict[str, Any]:
    work = value.detach().cpu().contiguous()
    return {"dtype": str(work.dtype).removeprefix("torch."), "shape": list(work.shape),
            "sha256": hashlib.sha256(work.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}


def frozen_operator_settings(settings: OperatorSettings, source_dtype: torch.dtype) -> OperatorSettings:
    """Evaluate in64 while retaining every source-dtype eps-based threshold."""
    source_eps = torch.finfo(source_dtype).eps
    changes = {"rank_tolerance_multiplier": settings.rank_tolerance_multiplier * source_eps / torch.finfo(torch.float64).eps}
    for key in ("linear_solve_relative_tolerance", "transverse_relative_tolerance",
                "longitudinal_relative_tolerance", "direction_relative_tolerance"):
        changes[key] = max(getattr(settings, key), 100.0 * source_eps)
    return replace(settings, **changes)


def frozen_iso_settings(settings: IsoExpSettings | None, source_dtype: torch.dtype) -> IsoExpSettings:
    original = IsoExpSettings() if settings is None else settings
    return replace(original, relative_length_tolerance=max(
        original.relative_length_tolerance, 100.0 * torch.finfo(source_dtype).eps))


def lift_chart_to64(geometry: MNISTPullbackAffineSubspace) -> tuple[MNISTPullbackAffineSubspace, dict[str, Any]]:
    """Exactly lift stored values, then compute the model/map/derivatives in64."""
    if not isinstance(geometry, MNISTPullbackAffineSubspace) or geometry.dtype != torch.float32:
        raise ValueError("consistent64_retry_v1 requires a native float32 MNIST chart")
    if geometry.device.type != "cpu":
        raise ValueError("consistent64_retry_v1 is validated for CPU charts only")
    if not isinstance(geometry.diffeomorphism, torch.nn.Module):
        raise TypeError("consistent64_retry_v1 requires a torch module diffeomorphism")
    original = geometry.diffeomorphism
    before = {name: tensor_identity(value) for name, value in original.state_dict().items()}
    model = copy.deepcopy(original).to(device=geometry.device, dtype=torch.float64)
    # Released parity masks are unregistered tensors; lift them exactly too.
    # No stored projected fields/Jacobians/directions are reused or promoted.
    unregistered = []
    for name, module in model.named_modules():
        for key, value in list(vars(module).items()):
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                setattr(module, key, value.to(device=geometry.device, dtype=torch.float64))
                unregistered.append(f"{name}.{key}")
    for name, old in original.state_dict().items():
        new = model.state_dict()[name]
        if old.is_floating_point():
            if new.dtype != torch.float64 or not torch.equal(new.to(dtype=old.dtype), old):
                raise ValueError("model state was not exactly lifted: " + name)
        elif not torch.equal(new, old):
            raise ValueError("nonfloating model state changed: " + name)
    if {name: tensor_identity(value) for name, value in original.state_dict().items()} != before:
        raise ValueError("shared native model changed during precision lift")
    lifted = MNISTPullbackAffineSubspace(
        model, geometry.y0.to(dtype=torch.float64), geometry.B.to(dtype=torch.float64),
        ambient_shape=geometry.ambient_shape,
        orthogonality_tolerance=geometry.basis_orthogonality_tolerance,
    )
    if not torch.equal(lifted.B.to(dtype=geometry.dtype), geometry.B) or not torch.equal(lifted.y0.to(dtype=geometry.dtype), geometry.y0):
        raise ValueError("chart values changed during precision lift")
    metadata = {"policy": CONSISTENT64_RETRY_V1, "source_dtype": "float32", "work_dtype": "float64",
        "source_model_unchanged": True, "registered_model_values_exactly_lifted": True,
        "unregistered_floating_tensor_attributes_lifted": unregistered,
        "basis_orthogonality_tolerance": geometry.basis_orthogonality_tolerance,
        "source_basis": tensor_identity(geometry.B), "lifted_basis": tensor_identity(lifted.B),
        "source_y0": tensor_identity(geometry.y0), "lifted_y0": tensor_identity(lifted.y0),
        "direction_downcast": False,
        "precision_scope": "model and chart64 before x,U,G,q,xi,Jxi,c(a) and update map; discarded inverse log-det temporaries do not affect decoded values"}
    return lifted, metadata


def fresh_direction_certificate(geometry: MNISTPullbackAffineSubspace, z: torch.Tensor,
                                projected: Any, exact: Any,
                                settings: OperatorSettings, source_dtype: torch.dtype) -> dict[str, Any]:
    """Reevaluate c(a); retain source tiny floors and frozen relative guards."""
    a = exact.direction
    if exact.status != "success" or a is None:
        raise ValueError("a successful exact direction is required for fresh certification")
    values = (z, projected.x, projected.U, projected.G, projected.q, projected.xi, exact.jacobian, a)
    if any(value.dtype != torch.float64 for value in values):
        raise ValueError("coherent64 certificate received mixed-precision fields")
    d = exact.diagnostics
    correction = iso_correction(geometry, z, a)
    linear = exact.jacobian @ a
    fresh_term = correction * projected.xi
    source_term = float(d.correction_direction) * projected.xi
    fresh_vector = linear + fresh_term + projected.xi
    source_vector = linear + source_term + projected.xi
    norm = lambda value: float(torch.linalg.vector_norm(value))
    tiny = torch.finfo(source_dtype).tiny
    fresh_scale = max(norm(linear) + norm(fresh_term) + norm(projected.xi), tiny)
    source_scale = max(norm(linear) + norm(source_term) + norm(projected.xi), tiny)
    u = d.null_vector
    ju = exact.jacobian @ u
    transverse_scale = max(norm(ju) + abs(float(d.beta)) * norm(projected.xi), tiny)
    transverse = norm(ju - float(d.beta) * projected.xi) / transverse_scale
    cancellation = abs(float(d.longitudinal_denominator)) / max(abs(float(d.beta)) + abs(float(d.correction_null_vector)), tiny)
    full_tolerance = settings.direction_relative_tolerance
    finite = all(bool(torch.isfinite(value).all()) for value in (*values, correction, fresh_vector, source_vector))
    fresh_relative = norm(fresh_vector) / fresh_scale
    source_relative = norm(source_vector) / source_scale
    passed = (finite and math.isfinite(fresh_relative) and math.isfinite(source_relative)
        and transverse <= settings.transverse_relative_tolerance
        and abs(float(d.longitudinal_denominator)) > settings.longitudinal_absolute_tolerance
        and cancellation > settings.longitudinal_relative_tolerance
        and norm(a) <= settings.maximum_direction_norm
        and source_relative <= full_tolerance and fresh_relative <= full_tolerance)
    return {"kind": "coherent64_direction_certificate", "passed": passed,
        "arithmetic_dtype": "float64", "guard_origin_dtype": str(source_dtype).removeprefix("torch."),
        "source_tiny_floor": tiny, "transverse_relative": transverse,
        "transverse_tolerance": settings.transverse_relative_tolerance,
        "relative_denominator_cancellation": cancellation,
        "longitudinal_tolerance": settings.longitudinal_relative_tolerance,
        "source_full_absolute": norm(source_vector), "source_full_normalization": source_scale,
        "source_full_relative": source_relative, "fresh_full_absolute": norm(fresh_vector),
        "fresh_full_normalization": fresh_scale, "fresh_full_relative": fresh_relative,
        "full_tolerance": full_tolerance, "direction_norm": norm(a),
        "fresh_correction": float(correction), "source_correction": float(d.correction_direction),
        "finite": finite, "direction_downcast": False}


def load_robust_v1_configuration(path: str | Any) -> dict[str, Any]:
    """Load explicitly enabled repaired settings; never reinterpret old configs."""
    import json
    from pathlib import Path
    from .settings import MethodPairSettings, NewtonSettings, PartISettings
    config = json.loads(Path(path).read_text())
    if config.get("repair_configuration_version") != "mnist_consistent64_residual_v1":
        raise ValueError("a versioned mnist_consistent64_residual_v1 configuration is required")
    if config.get("dtype_reproduction") != "float32" or config.get("device") != "cpu":
        raise ValueError("robust_v1 starts from the preserved CPU float32 cohort")
    pipeline = config["two_pipeline"]
    if pipeline.get("irn_solver_mode") != CONSISTENT64_RETRY_V1:
        raise ValueError("robust_v1 must explicitly enable consistent64_retry_v1")
    update_map = pipeline.get("irn_update_map")
    if update_map not in {"iso_exp", "exp"}:
        raise ValueError("robust_v1 requires an explicit iso_exp or exp update map")
    iso = IsoExpSettings(**config["iso_exp_settings"])
    if iso.scalar_search_mode != "residual" or iso.num_intervals != 50 or iso.relative_length_tolerance != 1e-4:
        raise ValueError("robust_v1 requires residual search with the unchanged50-chord1e-4 oracle")
    part = dict(config["part_i"])
    part["default_pairs"] = tuple(MethodPairSettings(**pair) for pair in part["default_pairs"])
    return {"part_i_settings": PartISettings(**part), "newton_settings": NewtonSettings(**config["newton"]),
        "operator_settings": OperatorSettings(**config["operator_settings"]), "iso_exp_settings": iso,
        "irn_solver_mode": CONSISTENT64_RETRY_V1, "irn_update_map": update_map}


def load_robust_v2_configuration(path: str | Any) -> dict[str, Any]:
    """Load explicitly enabled repaired settings; never reinterpret old configs."""
    import json
    from pathlib import Path
    from .settings import MethodPairSettings, NewtonSettings, PartISettings
    config = json.loads(Path(path).read_text())
    if config.get("repair_configuration_version") != "mnist_consistent64_endpoint_v2":
        raise ValueError("a versioned mnist_consistent64_endpoint_v2 configuration is required")
    if config.get("dtype_reproduction") != "float32" or config.get("device") != "cpu":
        raise ValueError("robust_v2 starts from the preserved CPU float32 cohort")
    pipeline = config["two_pipeline"]
    if pipeline.get("irn_solver_mode") != CONSISTENT64_RETRY_V2:
        raise ValueError("robust_v2 must explicitly enable consistent64_retry_v2")
    update_map = pipeline.get("irn_update_map")
    if update_map not in {"iso_exp", "exp"}:
        raise ValueError("robust_v2 requires an explicit iso_exp or exp update map")
    iso = IsoExpSettings(**config["iso_exp_settings"])
    if iso.scalar_search_mode != "residual" or iso.num_intervals != 50 or iso.relative_length_tolerance != 1e-4:
        raise ValueError("robust_v2 requires residual search with the unchanged50-chord1e-4 oracle")
    part = dict(config["part_i"])
    part["default_pairs"] = tuple(MethodPairSettings(**pair) for pair in part["default_pairs"])
    return {"part_i_settings": PartISettings(**part), "newton_settings": NewtonSettings(**config["newton"]),
        "operator_settings": OperatorSettings(**config["operator_settings"]), "iso_exp_settings": iso,
        "irn_solver_mode": CONSISTENT64_RETRY_V2, "irn_update_map": update_map}
