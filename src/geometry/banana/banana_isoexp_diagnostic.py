"""Isolated analytic-arclength iso-exp search for a vertical Banana curve.

This diagnostic helper does not modify the scalar Newton direction solver.
``tolerance`` means relative travelled-length error here, whereas the legacy
routine used the same argument name for lambda-bracket width.  The retained
``quadrature_order`` argument is ignored: no quadrature or chord sum is used.
Success certifies the actual rounded float64 endpoint, without an absolute
rounding allowance.  Unattainable certificates are explicit failures.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

CALL_RECORDS: list[dict[str, Any]] = []


class DiagnosticIsoExpError(RuntimeError):
    """Failure compatible with the unchanged outer solver's RuntimeError guard."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(reason + (": " + detail if detail else ""))


def stable_signed_arc(z0: float, z1: float, curvature: float = 0.5) -> float:
    """Return the signed arc integral of sqrt(1 + (2*a*z)**2).

    ``curvature`` is the Banana bending parameter a, not geometric curvature.
    The primitive is evaluated as a stable difference.  The product difference
    is rationalized, and same-sign asinh differences use log1p.  The final
    formula is delta times a positive mean-speed factor, including for tiny
    steps.  Finite-input arithmetic overflow is reported rather than clipped.
    """
    z0, z1, curvature = float(z0), float(z1), float(curvature)
    if not all(math.isfinite(v) for v in (z0, z1, curvature)):
        raise ValueError("arc inputs must be finite")
    delta = z1 - z0
    if not math.isfinite(delta):
        raise OverflowError("arc endpoint difference overflowed")
    if delta == 0.0 or curvature == 0.0:
        return delta
    scale = 2.0 * abs(curvature)
    q0, q1 = scale * z0, scale * z1
    if not all(math.isfinite(v) for v in (scale, q0, q1)):
        raise OverflowError("scaled arc coordinates overflowed")
    v0, v1 = math.hypot(1.0, q0), math.hypot(1.0, q1)
    mean_v = 0.5 * v0 + 0.5 * v1
    mean_q = 0.5 * q0 + 0.5 * q1
    product_ratio = mean_v + mean_q * (mean_q / mean_v)

    if (z0 <= 0.0 <= z1) or (z1 <= 0.0 <= z0):
        # No subtraction cancellation across zero.  Dividing before multiplying
        # keeps the expression useful even for subnormal coordinate increments.
        r0 = math.asinh(q0) / q0 if q0 != 0.0 else 1.0
        r1 = math.asinh(q1) / q1 if q1 != 0.0 else 1.0
        asinh_ratio = (z1 / delta) * r1 - (z0 / delta) * r0
    else:
        qlo, qhi = sorted((abs(q0), abs(q1)))
        vlo, vhi = math.hypot(1.0, qlo), math.hypot(1.0, qhi)
        mean_abs_q = 0.5 * qlo + 0.5 * qhi
        mean_abs_v = 0.5 * vlo + 0.5 * vhi
        # A=(1+(qhi+qlo)/(vhi+vlo))/(qlo+vlo), with safe half-sums.
        factor = (0.5 * (1.0 + mean_abs_q / mean_abs_v)) / (
            0.5 * qlo + 0.5 * vlo
        )
        argument = (scale * abs(delta)) * factor
        if not math.isfinite(argument) or argument < 0.0:
            raise OverflowError("asinh difference is outside the finite range")
        log_ratio = math.log1p(argument) / argument if argument != 0.0 else 1.0
        asinh_ratio = factor * log_ratio

    # R(z1)-R(z0) = delta/2 * (product_ratio + asinh_ratio).
    # Multiply only after adding the two nonnegative mean-speed contributions.
    arc = delta * (0.5 * product_ratio + 0.5 * asinh_ratio)
    if not math.isfinite(arc):
        raise OverflowError("analytic arc length overflowed")
    if arc == 0.0 or math.copysign(1.0, arc) != math.copysign(1.0, delta):
        raise ArithmeticError("analytic arc lost its positive-speed property")
    return arc


def solve_scale(
    model: Any,
    z: Any,
    direction: Any,
    *,
    tolerance: float = 1e-11,
    quadrature_order: int = 32,
    max_bisections: int = 80,
    max_lambda: float = 1e6,
    max_doublings: int = 64,
) -> float:
    """Solve the length equation, certifying the rounded returned endpoint.

    Exactly one diagnostic record is appended to CALL_RECORDS per invocation,
    including rejected calls.  No records are written to disk by this module.
    The relative tolerance has the explicit floor 100*eps64; there is no
    endpoint-rounding allowance.  Legacy argument ``quadrature_order`` is
    accepted for API compatibility and is ignored.
    """
    started = time.perf_counter()
    record: dict[str, Any] = {
        "method": "analytic_banana_relative_length_bisection",
        "z": None, "direction": None, "curvature": None,
        "target": None, "target_length": None, "oriented_target_length": None,
        "initial_speed": None,
        "defect_convention": "signed_defect=travelled_length-target; oriented_signed_defect=signed_arc-sign(direction)*target",
        "requested_relative_tolerance": None,
        "effective_relative_tolerance": None,
        "quadrature_order_ignored": repr(quadrature_order),
        "doublings": 0, "bisections": 0, "evaluations": 0,
        "bracket_lo": None, "bracket_hi": None, "bracket_width": None,
        "best_lambda": None, "best_length": None,
        "best_signed_defect": None, "best_relative_residual": None,
        "best_endpoint": None,
        "lambda": None, "length": None, "signed_defect": None,
        "relative_residual": None, "endpoint": None,
        "signed_arc": None, "oriented_signed_defect": None,
        "success": False, "stop_reason": "uninitialized",
    }
    best: dict[str, float] | None = None
    lower: dict[str, float] | None = None
    upper: dict[str, float] | None = None

    def fail(reason: str, detail: str = "") -> None:
        record["stop_reason"] = reason
        raise DiagnosticIsoExpError(reason, detail)

    try:
        zz = np.asarray(z, dtype=np.float64).reshape(-1)
        dd = np.asarray(direction, dtype=np.float64).reshape(-1)
        if zz.size != 1 or dd.size != 1:
            fail("unsupported_geometry", "only one-dimensional coordinates are supported")
        z0, d0 = float(zz[0]), float(dd[0])
        record["z"], record["direction"] = z0, d0
        if not math.isfinite(z0) or not math.isfinite(d0):
            fail("nonfinite_input")
        B = np.asarray(getattr(model, "B", None), dtype=np.float64)
        y0 = np.asarray(getattr(model, "y0", None), dtype=np.float64).reshape(-1)
        diffeo = getattr(model, "diffeomorphism", None)
        if (
            getattr(diffeo, "name", None) != "banana"
            or getattr(model, "manifold_dimension", None) != 1
            or getattr(model, "ambient_dimension", None) != 2
            or B.shape != (2, 1)
            or not (np.array_equal(B, np.array([[0.0], [1.0]], dtype=np.float64))
                    or np.array_equal(B, np.array([[0.4472135954999579], [0.8944271909999159]], dtype=np.float64)))
            or y0.size != 2 or not np.all(np.isfinite(y0)) or y0[1] != 0.0
        ):
            fail("unsupported_geometry", "requires an archived vertical or reviewed slanted Banana direction and y0[1]=0")
        vertical_oracle = np.array_equal(B, np.array([[0.0], [1.0]], dtype=np.float64))
        record["arc_oracle"] = "frozen_vertical_pilot" if vertical_oracle else "verified_slanted_analytic"
        curvature = float(getattr(diffeo, "a"))
        record["curvature"] = curvature
        if not math.isfinite(curvature):
            fail("nonfinite_curvature")
        rtol = float(tolerance)
        record["requested_relative_tolerance"] = rtol
        if not math.isfinite(rtol) or rtol <= 0.0:
            fail("invalid_tolerance")
        effective_rtol = max(rtol, 100.0 * float(np.finfo(np.float64).eps))
        record["effective_relative_tolerance"] = effective_rtol
        cap = float(max_lambda)
        if not math.isfinite(cap) or cap <= 0.0:
            fail("invalid_lambda_cap")
        bisect_limit, doubling_limit = int(max_bisections), int(max_doublings)
        if (
            bisect_limit < 0 or doubling_limit < 0
            or bisect_limit != max_bisections or doubling_limit != max_doublings
        ):
            fail("invalid_iteration_limit")
        frame = np.asarray(model.frame(zz), dtype=np.float64)
        if frame.shape != (2, 1) or not np.all(np.isfinite(frame)):
            fail("nonfinite_or_invalid_frame")
        initial_speed = math.hypot(float(frame[0, 0]), float(frame[1, 0]))
        target = initial_speed * abs(d0)
        record["initial_speed"], record["target"] = initial_speed, target
        record["target_length"] = target
        record["oriented_target_length"] = math.copysign(target, d0)
        if not math.isfinite(initial_speed) or initial_speed <= 0.0:
            fail("invalid_initial_speed")
        if not math.isfinite(target):
            fail("nonfinite_target")

        def remember(candidate: dict[str, float]) -> None:
            nonlocal best
            if best is None or candidate["relative_residual"] < best["relative_residual"]:
                best = candidate.copy()

        def evaluate(lam: float) -> dict[str, float]:
            record["evaluations"] += 1
            if not math.isfinite(lam) or lam < 0.0 or lam > cap:
                fail("invalid_trial_lambda")
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                endpoint = float(np.float64(z0) + np.float64(lam) * np.float64(d0))
            if not math.isfinite(endpoint):
                fail("nonfinite_endpoint")
            try:
                if vertical_oracle:
                    signed_length = stable_signed_arc(z0, endpoint, curvature)
                else:
                    from .slanted_banana_arc import stable_general_banana_arc
                    signed_length = stable_general_banana_arc(
                        z0, endpoint, float(B[0, 0]), float(B[1, 0]), curvature, float(y0[1])
                    )
            except (ArithmeticError, ValueError, OverflowError) as exc:
                fail("analytic_length_evaluation_failed", str(exc))
            length = abs(signed_length)
            if not math.isfinite(length):
                fail("nonfinite_length")
            defect = length - target
            residual = abs(defect) / target
            if not math.isfinite(residual):
                fail("nonfinite_relative_residual")
            candidate = {
                "lambda": lam, "endpoint": endpoint, "length": length,
                "signed_defect": defect, "relative_residual": residual,
                "signed_arc": signed_length,
                "oriented_signed_defect": signed_length - math.copysign(target, d0),
            }
            remember(candidate)
            return candidate

        def accept_if_valid(candidate: dict[str, float]) -> float | None:
            if candidate["relative_residual"] > effective_rtol:
                return None
            # Recompute the returned endpoint and length, not a stale trial value.
            checked = evaluate(candidate["lambda"])
            if checked["relative_residual"] > effective_rtol:
                fail("fresh_length_check_failed")
            record.update(checked)
            record["success"] = True
            record["stop_reason"] = "length_tolerance_met"
            return checked["lambda"]

        if d0 == 0.0:
            best = {"lambda": 0.0, "endpoint": z0, "length": 0.0,
                    "signed_defect": 0.0, "relative_residual": 0.0,
                    "signed_arc": 0.0, "oriented_signed_defect": 0.0}
            record.update(best)
            record["success"] = True
            record["stop_reason"] = "zero_direction"
            return 0.0
        if target <= 0.0:
            fail("target_underflow")

        lower = evaluate(0.0)
        upper = evaluate(min(1.0, cap))
        answer = accept_if_valid(upper)
        if answer is not None:
            return answer
        while upper["length"] < target:
            lower = upper
            if upper["lambda"] >= cap:
                fail("bracket_cap_reached")
            if record["doublings"] >= doubling_limit:
                fail("max_doublings")
            next_hi = min(2.0 * upper["lambda"], cap)
            if not math.isfinite(next_hi) or next_hi <= upper["lambda"]:
                fail("bracket_growth_stagnation")
            upper = evaluate(next_hi)
            record["doublings"] += 1
            answer = accept_if_valid(upper)
            if answer is not None:
                return answer

        def check_resolution() -> None:
            assert lower is not None and upper is not None
            e0, e1 = sorted((lower["endpoint"], upper["endpoint"]))
            if e0 == e1 or math.nextafter(e0, e1) == e1:
                record["resolution_cause"] = "adjacent_rounded_endpoints"
                fail("endpoint_resolution_limited")

        for _ in range(bisect_limit):
            check_resolution()
            lo, hi = lower["lambda"], upper["lambda"]
            mid = lo + 0.5 * (hi - lo)
            if mid == lo or mid == hi or not math.isfinite(mid):
                record["resolution_cause"] = "lambda_midpoint_stagnation"
                fail("endpoint_resolution_limited")
            trial = evaluate(mid)
            record["bisections"] += 1
            answer = accept_if_valid(trial)
            if answer is not None:
                return answer
            if trial["length"] < target:
                lower = trial
            else:
                upper = trial
        check_resolution()
        fail("max_bisections")
    except DiagnosticIsoExpError:
        raise
    except Exception as exc:
        record["stop_reason"] = "unexpected_evaluation_error"
        record["error_type"] = type(exc).__name__
        raise DiagnosticIsoExpError("unexpected_evaluation_error", str(exc)) from exc
    finally:
        if lower is not None:
            record["bracket_lo"] = lower["lambda"]
            record["bracket_endpoint_lo"] = lower["endpoint"]
            record["bracket_length_lo"] = lower["length"]
        if upper is not None:
            record["bracket_hi"] = upper["lambda"]
            record["bracket_endpoint_hi"] = upper["endpoint"]
            record["bracket_length_hi"] = upper["length"]
        if lower is not None and upper is not None:
            record["bracket_width"] = upper["lambda"] - lower["lambda"]
        if best is not None:
            for key, value in best.items():
                record["best_" + key] = value
            if not record["success"]:
                record["length"] = best["length"]
                record["signed_defect"] = best["signed_defect"]
                record["relative_residual"] = best["relative_residual"]
                record["endpoint"] = best["endpoint"]
                record["signed_arc"] = best["signed_arc"]
                record["oriented_signed_defect"] = best["oriented_signed_defect"]
        record["elapsed_seconds"] = time.perf_counter() - started
        CALL_RECORDS.append(record)
