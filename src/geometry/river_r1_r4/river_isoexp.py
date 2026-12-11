"""Error-controlled physical-arclength endpoints for vertical River curves.

This changes only the numerical realization of iso-exp, not its requested
signed length or the scalar iso-Newton direction. No SciPy dependency is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

RELATIVE_LENGTH_TOLERANCE = 1e-8
INTEGRATION_BUDGET_FRACTION = 0.01
MAX_ROOT_ITERATIONS = 100
MAX_SIMPSON_PANELS = 262144
EPS = float(np.finfo(float).eps)


class RiverIsoExpError(RuntimeError):
    def __init__(self, reason: str, diagnostics: dict[str, Any]):
        self.reason = reason
        self.diagnostics = dict(diagnostics, stop_reason=reason, success=False)
        super().__init__(reason)


class RiverPhysicalEscape(RiverIsoExpError):
    """The endpoint is provably beyond an unchanged outer escape bound."""


class RiverEndpointResolution(RiverIsoExpError):
    """No suitable endpoint can be certified at the available precision."""


@dataclass
class RiverIsoExpResult:
    z_next: np.ndarray
    lambda_estimate: float | None
    diagnostics: dict[str, Any]


def supports_river(model: Any) -> bool:
    """Only the archived vertical, zero-offset River geometry is selected."""
    return (
        getattr(model.diffeomorphism, "name", None) == "river"
        and model.manifold_dimension == 1
        and model.ambient_dimension == 2
        and np.array_equal(model.B, np.array([[0.0], [1.0]]))
        and np.array_equal(model.y0, np.zeros(2))
    )


def _arc_length(t0: float, delta: float, beta: float, budget: float) -> tuple[float, float, int]:
    """Direct interval Simpson rule with a fourth-derivative truncation bound.

    For h=1+beta^2 cos^2(t), h>=1 and the chain rule give
    |(sqrt(h))''''| <= 4b^2+7b^4+4.5b^6+15b^8/16.
    The Simpson bound is M4*width^5/(180*n^4), n even. A separate
    conservative floating-arithmetic allowance is added (not an interval-
    arithmetic proof of the platform's trigonometric library).
    """
    width = abs(delta)
    if width == 0.0:
        return 0.0, 0.0, 0
    vmax = math.hypot(1.0, beta)
    if beta == 0.0:
        return width, 0.0, 0
    b2 = beta * beta
    fourth = 4*b2 + 7*b2*b2 + 4.5*b2**3 + 0.9375*b2**4
    rounding = 128*EPS*width*(1 + abs(t0) + width)*(vmax + b2)
    if not all(math.isfinite(v) for v in (fourth, rounding, budget)) or budget <= 0:
        raise ArithmeticError("nonfinite integration budget or derivative bound")
    # Resolution adapts to interval size and requested integration budget.
    truncation_budget = max(budget * 0.5, rounding)
    log_n = (math.log(fourth/180) + 5*math.log(width) - math.log(truncation_budget))/4
    if log_n > math.log(MAX_SIMPSON_PANELS):
        raise ArithmeticError("integration panel budget exceeded")
    n = max(2, int(math.ceil(math.exp(log_n))))
    n += n % 2
    u = np.linspace(0.0, 1.0, n+1)
    values = np.hypot(1.0, beta*np.cos(t0 + delta*u))
    weighted = float(values[0] + values[-1] + 4*np.sum(values[1:-1:2]) + 2*np.sum(values[2:-1:2]))
    length = width * (weighted / (3*n))
    truncation = (fourth/180)*width*(width/n)**4
    return length, truncation + rounding, n


def _asinh_difference(z0: float, z1: float) -> float:
    """Stable signed asinh(z1)-asinh(z0), including tiny latent steps."""
    if z0 == z1:
        return 0.0
    if z0 <= 0 <= z1 or z1 <= 0 <= z0:
        return math.asinh(z1)-math.asinh(z0)
    low, high = sorted((abs(z0),abs(z1)))
    vlo, vhi = math.hypot(1,low),math.hypot(1,high)
    mean_z, mean_v = .5*low+.5*high,.5*vlo+.5*vhi
    factor = (.5*(1+mean_z/mean_v))/(.5*low+.5*vlo)
    return math.copysign(math.log1p(abs(z1-z0)*factor),z1-z0)


def river_iso_exp(
    model: Any,
    z: Any,
    direction: Any,
    *,
    relative_tolerance: float = RELATIVE_LENGTH_TOLERANCE,
    escape_radius: float | None = None,
) -> RiverIsoExpResult:
    """Invert monotone signed physical arclength, certifying rounded z_next.

    No latent lambda cap is imposed. The unchanged outer solver still checks
    its coordinate/ambient radius; a rigorous speed bound can also prove that
    every possible endpoint is beyond that same radius before sinh overflows.
    """
    rec: dict[str, Any] = {
        "method": "river_physical_arclength", "relative_tolerance": relative_tolerance,
        "integration_budget_fraction": INTEGRATION_BUDGET_FRACTION,
        "max_root_iterations": MAX_ROOT_ITERATIONS, "max_simpson_panels": MAX_SIMPSON_PANELS,
        "latent_scale_cap": None, "success": False, "roundoff_fallback": False,
        "iterations": 0, "evaluations": 0, "integration_panels_total": 0,
        "legacy_width_and_quadrature_settings_used": False,
    }
    def fail(reason: str, cls: type[RiverIsoExpError] = RiverIsoExpError) -> None:
        raise cls(reason, rec)
    if not supports_river(model):
        fail("unsupported_river_geometry")
    zz = np.asarray(z, dtype=float).reshape(-1)
    aa = np.asarray(direction, dtype=float).reshape(-1)
    if zz.size != 1 or aa.size != 1:
        fail("expected_scalar_coordinate_and_direction")
    z0, a = float(zz[0]), float(aa[0])
    beta, eta = float(model.diffeomorphism.beta), float(model.diffeomorphism.eta)
    if not all(math.isfinite(v) for v in (z0, a, beta, eta, relative_tolerance)) or eta == 0 or relative_tolerance <= 0:
        fail("nonfinite_or_invalid_input")
    t0 = float(np.arcsinh(z0))/eta
    rec.update(z=z0, direction=a, beta=beta, eta=eta, t0=t0)
    if a == 0.0:
        rec.update(success=True, stop_reason="zero_direction", target_length=0.0,
                   achieved_length=0.0, absolute_length_defect=0.0, relative_length_defect=0.0,
                   t_next=t0, z_next=z0, integration_error_bound=0.0)
        return RiverIsoExpResult(np.array([z0]), 0.0, rec)
    frame = model.frame(np.array([z0]))[:, 0]
    speed_z = float(np.linalg.norm(frame))
    target = abs(a)*speed_z
    if not math.isfinite(target) or target <= 0:
        fail("nonfinite_or_underflowed_target_length")
    sign = math.copysign(1.0, a)*math.copysign(1.0, eta)
    vmax = math.hypot(1.0, beta)
    tolerance = relative_tolerance*target
    integration_budget = INTEGRATION_BUDGET_FRACTION*tolerance
    rec.update(target_length=target, physical_direction=sign, initial_speed_z=speed_z,
               absolute_length_tolerance=tolerance, integration_budget=integration_budget)
    # Every physical displacement lies in [target/vmax,target]. This bound
    # removes latent-scale bracketing and proves some genuine outer escapes.
    if escape_radius is not None and math.isfinite(escape_radius) and escape_radius > 0:
        boundary = min(math.asinh(escape_radius)/abs(eta), escape_radius)
        closest_t = t0 + sign*(target/vmax)
        if sign*closest_t > boundary + 64*EPS*(1+boundary+abs(closest_t)):
            rec.update(escape_radius=escape_radius, endpoint_physical_lower_bound=closest_t,
                       physical_escape_bound=boundary)
            fail("endpoint_provably_beyond_outer_escape_radius", RiverPhysicalEscape)

    best: dict[str, float] | None = None
    def measure(d: float) -> dict[str, float]:
        nonlocal best
        signed_d = sign*d
        ed = eta*signed_d
        try:
            if d == 0:
                zn = z0
            elif abs(ed) < 0.25:
                # Stable sinh addition near the original chart point.
                increment = z0*(2*math.sinh(ed/2)**2) + math.hypot(1.0,z0)*math.sinh(ed)
                zn = z0 + increment
            else:
                zn = math.sinh(eta*(t0+signed_d))
            tn = float(np.arcsinh(zn))/eta
        except (OverflowError, ValueError):
            fail("latent_endpoint_transform_overflow")
        if not math.isfinite(zn) or not math.isfinite(tn):
            fail("nonfinite_latent_endpoint")
        # Subtracting two decoded physical coordinates loses tiny travelled
        # lengths. Evaluate their asinh difference with log1p instead.
        delta = _asinh_difference(z0,zn)/eta
        if sign*delta < 0:
            fail("rounded_endpoint_has_wrong_orientation")
        try:
            length, error, panels = _arc_length(t0, delta, beta, integration_budget)
        except (ArithmeticError, OverflowError, ValueError) as exc:
            rec["integration_failure_detail"] = str(exc)
            fail("arclength_integration_failed")
        rec["evaluations"] += 1
        rec["integration_panels_total"] += panels
        c = {"d": d, "z": zn, "t": tn, "length": length, "error": error,
             "residual": length-target, "defect_bound": abs(length-target)+error}
        if best is None or c["defect_bound"] < best["defect_bound"]:
            best = c
        return c

    def finish(c: dict[str, float], fallback: bool = False) -> RiverIsoExpResult:
        # Repeat certification for the exact float64 endpoint returned.
        checked = measure(c["d"])
        if checked["z"] != c["z"]:
            fail("endpoint_not_reproducible")
        if not fallback and checked["defect_bound"] > tolerance:
            fail("fresh_endpoint_length_check_failed")
        scale = (checked["z"]-z0)/a
        rec.update(success=True, stop_reason="representational_roundoff_fallback" if fallback else "relative_length_certified",
                   roundoff_fallback=fallback, nominal_tolerance_met=checked["defect_bound"]<=tolerance,
                   z_next=checked["z"], t_next=checked["t"], achieved_length=checked["length"],
                   absolute_length_defect=abs(checked["residual"]),
                   relative_length_defect=abs(checked["residual"])/target,
                   certified_relative_defect_bound=checked["defect_bound"]/target,
                   integration_error_bound=checked["error"],
                   lambda_estimate=scale if math.isfinite(scale) else None)
        return RiverIsoExpResult(np.array([checked["z"]]), rec["lambda_estimate"], rec)

    lo = measure(0.0)
    hi_d = max(target, 2*math.ulp(t0))
    hi = measure(hi_d)
    for _ in range(8):
        if hi["defect_bound"] <= tolerance:
            return finish(hi)
        if hi["residual"]-hi["error"] > 0:
            break
        hi_d *= 2
        hi = measure(hi_d)
    else:
        fail("physical_endpoint_bracket_not_certified")
    d = min(hi["d"], max(lo["d"], target/math.hypot(1,beta*math.cos(t0))))
    for iteration in range(MAX_ROOT_ITERATIONS):
        rec["iterations"] = iteration+1
        c = measure(d)
        if c["defect_bound"] <= tolerance:
            return finish(c)
        if c["residual"]+c["error"] < 0:
            lo = c
        elif c["residual"]-c["error"] > 0:
            hi = c
        else:
            # Integration uncertainty is accounted for in acceptance, never
            # used to discard an uncertified bracket half.
            rec["uncertain_integral"] = dict(c)
            fail("integration_roundoff_exceeds_endpoint_tolerance", RiverEndpointResolution)
        rec.update(bracket_z=[lo["z"],hi["z"]], bracket_t=[lo["t"],hi["t"]],
                   best_relative_defect_bound=best["defect_bound"]/target)
        zmin, zmax = sorted((lo["z"],hi["z"]))
        if zmin != zmax and math.nextafter(zmin,zmax) == zmax:
            # A certified root between adjacent latent floats has no exactly
            # representable endpoint. Permit only a logged one-cell defect
            # with a small absolute (physical roundoff) allowance.
            chosen = min((lo,hi),key=lambda q:q["defect_bound"])
            cell = abs(hi["length"]-lo["length"])
            allowance = 8*EPS*(1+math.hypot(beta*math.sin(t0),t0))
            if chosen["defect_bound"] <= 0.5*cell+lo["error"]+hi["error"] and chosen["defect_bound"] <= allowance:
                rec.update(roundoff_evidence={"adjacent_latent_floats":[zmin,zmax],
                           "physical_length_cell":cell,"absolute_roundoff_allowance":allowance,
                           "bracket_certified":True})
                return finish(chosen, True)
            fail("endpoint_precision_limit", RiverEndpointResolution)
        candidate = d-c["residual"]/math.hypot(1,beta*math.cos(c["t"]))
        width = hi["d"]-lo["d"]
        if not lo["d"] < candidate < hi["d"] or min(candidate-lo["d"],hi["d"]-candidate) < 0.01*width:
            candidate = lo["d"]+0.5*width
        if candidate in (lo["d"],hi["d"],d):
            fail("physical_bracket_stagnation", RiverEndpointResolution)
        d = candidate
    fail("physical_endpoint_iteration_limit")
