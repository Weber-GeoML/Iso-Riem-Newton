"""Stable analytic arclength for a one-dimensional affine Banana chart.

No package, NumPy, mpmath, solver or file operations are used here.  This module
only supplies a length oracle; the caller keeps its Newton equation, endpoint
search, numerical tolerance and failure policy unchanged.
"""
from __future__ import annotations

import math


def stable_general_banana_arc(
    z0: float,
    z1: float,
    b1: float,
    b2: float,
    curvature: float = 0.5,
    y02: float = 0.0,
) -> float:
    """Signed ambient arclength on x(z)=psi(y0+(b1,b2)*z).

    ``curvature`` denotes the Banana bending parameter a.  The speed is
    hypot(c0+c1*z,b2), where c0=b1+2*a*b2*y02 and c1=2*a*b2**2.
    A closed-form divided difference avoids subtracting primitive values.
    The transformed increment is obtained from the original z1-z0, even when
    separately rounded transformed endpoints coincide.  No segment quadrature
    or adjustable integration accuracy is introduced.
    """
    z0, z1, b1, b2, curvature, y02 = map(
        float, (z0, z1, b1, b2, curvature, y02)
    )
    if not all(math.isfinite(v) for v in (z0, z1, b1, b2, curvature, y02)):
        raise ValueError("Banana arclength inputs must be finite")
    if b1 == 0.0 and b2 == 0.0:
        raise ValueError("zero affine direction is not an immersed curve")
    delta = z1 - z0
    if not math.isfinite(delta):
        raise OverflowError("coordinate difference overflowed")
    if delta == 0.0:
        return delta
    twice_a_b2 = (2.0 * curvature) * b2
    c1 = twice_a_b2 * b2
    fma = getattr(math, "fma", None)
    c0 = fma(twice_a_b2, y02, b1) if fma is not None else b1 + twice_a_b2 * y02
    if not all(math.isfinite(v) for v in (twice_a_b2, c0, c1)):
        raise OverflowError("affine speed coefficients overflowed")
    b = abs(b2)
    if c1 == 0.0:
        speed = math.hypot(c0, b)
        arc = delta * speed
        if speed <= 0.0 or not math.isfinite(arc):
            raise ArithmeticError("constant-speed arclength is not finite and immersed")
        if arc == 0.0:
            raise ArithmeticError("constant-speed arclength underflowed")
        return arc
    # With this Banana formula, b=0 implies c1=0 and was handled above.
    if b == 0.0:
        raise ArithmeticError("inconsistent affine speed coefficients")
    u0 = fma(c1, z0, c0) if fma is not None else c0 + c1 * z0
    u1 = fma(c1, z1, c0) if fma is not None else c0 + c1 * z1
    if not all(math.isfinite(v) for v in (u0, u1)):
        raise OverflowError("transformed speed coordinates overflowed")
    h0, h1 = math.hypot(u0, b), math.hypot(u1, b)
    mean_h = 0.5 * h0 + 0.5 * h1
    mean_u = 0.5 * u0 + 0.5 * u1
    if mean_h <= 0.0 or not math.isfinite(mean_h):
        raise ArithmeticError("invalid mean speed")
    # Half the divided difference of u*hypot(u,b).  Forming the half
    # contributions directly avoids an avoidable factor-of-two overflow.
    half_product_ratio = 0.5 * mean_h + (0.5 * mean_u) * (mean_u / mean_h)

    if (u0 <= 0.0 <= u1) or (u1 <= 0.0 <= u0):
        # Across zero, normalize the endpoint magnitudes.  Do not divide them
        # by a separately rounded affine difference: near its zero such a
        # subtraction could distort the weights substantially.
        largest = max(abs(u0), abs(u1))
        if largest == 0.0:
            mean_phi = 1.0
        else:
            w0, w1 = abs(u0) / largest, abs(u1) / largest
            weight_sum = w0 + w1
            q0, q1 = abs(u0) / b, abs(u1) / b
            if not math.isfinite(q0) or not math.isfinite(q1):
                raise OverflowError("scaled asinh arguments overflowed")
            phi0 = math.asinh(q0) / q0 if q0 != 0.0 else 1.0
            phi1 = math.asinh(q1) / q1 if q1 != 0.0 else 1.0
            mean_phi = (w0 * phi0 + w1 * phi1) / weight_sum
        # b**2 * divided_asinh = b * mean_phi.
        half_asinh_ratio = (0.5 * b) * mean_phi
    else:
        ulo, uhi = sorted((abs(u0), abs(u1)))
        hlo, hhi = math.hypot(ulo, b), math.hypot(uhi, b)
        mean_abs_u = 0.5 * ulo + 0.5 * uhi
        mean_abs_h = 0.5 * hlo + 0.5 * hhi
        factor = (0.5 * (1.0 + mean_abs_u / mean_abs_h)) / (
            0.5 * ulo + 0.5 * hlo
        )
        # Retain c1*(z1-z0), not u1-u0.  The latter can round to zero.
        transformed_increment = abs(c1) * abs(delta)
        argument = transformed_increment * factor
        if not math.isfinite(factor) or not math.isfinite(argument) or argument < 0.0:
            raise OverflowError("stable asinh difference is outside the finite range")
        log_ratio = math.log1p(argument) / argument if argument != 0.0 else 1.0
        half_asinh_ratio = (0.5 * b) * ((b * factor) * log_ratio)

    mean_speed = half_product_ratio + half_asinh_ratio
    arc = delta * mean_speed
    if not math.isfinite(mean_speed) or mean_speed <= 0.0 or not math.isfinite(arc):
        raise ArithmeticError("analytic arclength is not finite and positive-speed")
    if arc == 0.0 or math.copysign(1.0, arc) != math.copysign(1.0, delta):
        raise ArithmeticError("analytic arclength underflowed or changed orientation")
    return arc
