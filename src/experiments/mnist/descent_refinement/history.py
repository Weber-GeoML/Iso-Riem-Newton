"""History plotting settings from the archived October shared3 report."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = (
    ("rd_rn", "RD-RN", "iso", "armijo_rd+rn", "#2764aa", "-"),
    ("irn_iso", "IRD-IRN iso-exp", "iso", "armijo_ird+irn", "#bc443e", "--"),
    ("irn_exp", "IRD-IRN ordinary Exp", "exp", "armijo_ird+irn", "#238060", "-"),
)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _points(arm: Mapping, *, suffix=False) -> list[tuple[float, float]]:
    points = {}
    for row in arm.get("history", []):
        if suffix and row.get("stage") != "newton_suffix":
            continue
        step = _number(row.get("local_iteration" if suffix else "iteration"))
        rho = _number(row.get("common_residual"))
        if step is not None and rho is not None and rho >= 0:
            points[step] = rho
    if not suffix or arm.get("newton_started", False):
        step = _number(arm.get("newton_steps" if suffix else "num_steps"))
        rho = _number(arm.get("common_residual_final"))
        if step is not None and rho is not None and rho >= 0:
            points[step] = rho
    return sorted(points.items())


def draw_residuals(arms: list[dict], path: Path, tolerance: float, switch: float) -> dict:
    figure, axes = plt.subplots(1, 2, figsize=(11.3, 3.0))
    nonpositive, curve_counts = {}, {"full": {}, "suffix": {}}
    for axis, suffix in zip(axes, (False, True)):
        axis.set_yscale("log")
        axis.axhline(tolerance, color="#444444", ls=":", lw=1, zorder=1)
        if not suffix:
            axis.axhline(switch, color="#aaaaaa", ls="--", lw=.8, zorder=1)
        for method, arm in zip(METHODS, arms):
            key, label, _, _, color, style = method
            points = _points(arm, suffix=suffix)
            curve_counts["suffix" if suffix else "full"][key] = len(points)
            zeros = sum(rho == 0 for _, rho in points)
            if zeros:
                nonpositive[f"{key}/{'suffix' if suffix else 'full'}"] = zeros
            if points:
                # A zero endpoint is displayed at a disclosed positive plotting
                # floor; raw numeric values remain unchanged in table/JSON.
                floor = min(tolerance * .01, min((r for _, r in points if r > 0), default=tolerance) * .1)
                axis.semilogy([p[0] for p in points], [max(p[1], floor) for p in points],
                              label=label, color=color, ls=style, lw=1.6,
                              marker=".", ms=3, zorder=3)
                axis.plot(points[-1][0], max(points[-1][1], floor), marker="o" if arm["classification"] == "converged" else "x",
                          ms=5, color=color, zorder=4)
            else:
                # Empty data still gets its own legend entry and explicit note.
                axis.plot([], [], label=label + " (not started)" if suffix else label + " (no finite history)", color=color, ls=style)
            if not suffix and _number(arm.get("switch_step")) is not None:
                axis.axvline(float(arm["switch_step"]), color=color, ls=":", lw=.65, alpha=.5)
        axis.set_title("Newton suffix" if suffix else "Full trajectory", fontsize=10)
        axis.set_xlabel("Accepted Newton updates" if suffix else "Accepted total updates", fontsize=8)
        axis.set_ylabel("Common residual rho" if not suffix else "", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(True, alpha=.18, which="both")
        axis.legend(fontsize=6.8, loc="best", framealpha=.94)
    if not any(_points(a, suffix=True) for a in arms):
        axes[1].set_ylim(tolerance * .1, max(switch, tolerance * 10))
        axes[1].text(.5, .72, "Newton not started for any method", ha="center", transform=axes[1].transAxes, fontsize=9)
    figure.tight_layout(pad=.6, w_pad=2)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
    return {"curve_points": curve_counts, "zero_residual_plot_floor_count": nonpositive}
