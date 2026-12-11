"""Target-root and local-nonsingularity checks."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .geometry import PullbackAffineSubspace
from .problem import QuadraticInverseProblem


def _matrix_diagnostics(matrix: np.ndarray) -> tuple[float, float]:
    singular_values = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)
    sigma_min = float(singular_values[-1])
    sigma_max = float(singular_values[0])
    condition = float(np.inf if sigma_min == 0.0 else sigma_max / sigma_min)
    return sigma_min, condition


def validate_target(
    model: PullbackAffineSubspace,
    problem: QuadraticInverseProblem,
    z_star: np.ndarray,
    methods: Iterable[str],
    *,
    root_tolerance: float,
    jacobian_sigma_tolerance: float,
) -> dict:
    r"""Check the selected vector fields and Newton operators at \(z_\star\)."""

    z_star = np.asarray(z_star, dtype=float).reshape(-1)
    selected = list(dict.fromkeys(methods))
    report: dict = {
        "passed": True,
        "root_tolerance": float(root_tolerance),
        "jacobian_sigma_tolerance": float(jacobian_sigma_tolerance),
        "z_star": z_star.tolist(),
        "x_star": model.x(z_star).tolist(),
        "methods": {},
    }

    if "rn" in selected:
        q = model.rn_coefficients(z_star, problem)
        Jq = model.rn_jacobian(z_star, problem)
        sigma_min, condition = _matrix_diagnostics(Jq)
        residual = float(np.linalg.norm(q))
        method_report = {
            "field": "X_RN = U q",
            "root_residual_name": "||q(z_star)||_2",
            "root_residual": residual,
            "root_passed": bool(residual <= root_tolerance),
            "jacobian": "J_q(z_star) = Dq(z_star)",
            "jacobian_matrix": Jq.tolist(),
            "jacobian_sigma_min": sigma_min,
            "jacobian_condition": condition,
            "nonsingular": bool(sigma_min > jacobian_sigma_tolerance),
        }
        method_report["passed"] = bool(
            method_report["root_passed"] and method_report["nonsingular"]
        )
        report["methods"]["rn"] = method_report

    if "irn" in selected:
        if model.manifold_dimension != 1:
            method_report = {
                "field": "X_IRN = U xi",
                "root_passed": False,
                "nonsingular": False,
                "passed": False,
                "error": "exact full iso-Jacobian is implemented only for m=1",
            }
        else:
            xi = model.projected_l2_coefficients(z_star, problem)
            field_residual = float(np.linalg.norm(model.frame(z_star) @ xi))
            J_iso = float(model.full_iso_jacobian_1d(z_star, problem))
            method_report = {
                "field": "X_IRN = U xi",
                "root_residual_name": "||U(z_star) xi(z_star)||_2",
                "root_residual": field_residual,
                "root_passed": bool(field_residual <= root_tolerance),
                "jacobian": "full scalar iso-Jacobian T_z_star",
                "jacobian_matrix": [[J_iso]],
                "jacobian_sigma_min": abs(J_iso),
                "jacobian_condition": 1.0 if J_iso != 0.0 else float("inf"),
                "nonsingular": bool(abs(J_iso) > jacobian_sigma_tolerance),
                "note": (
                    "This is J_xi + (S'/(2S)) xi evaluated directly; "
                    "the ordinary-Jacobian split is not used."
                ),
            }
            method_report["passed"] = bool(
                method_report["root_passed"] and method_report["nonsingular"]
            )
        report["methods"]["irn"] = method_report

    unknown = [method for method in selected if method not in {"rn", "irn"}]
    if unknown:
        raise ValueError(f"unknown methods: {unknown}; choose 'rn' and/or 'irn'")

    report["passed"] = bool(
        report["methods"]
        and all(item["passed"] for item in report["methods"].values())
    )
    return report

