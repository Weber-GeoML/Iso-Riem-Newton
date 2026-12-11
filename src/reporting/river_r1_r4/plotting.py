"""Plots containing only the quantities relevant to RN or IRN."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .geometry import PullbackAffineSubspace
from .solvers import MethodResult


def _positive(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return np.maximum(array, np.finfo(float).tiny)


def _finish_figure(
    fig: plt.Figure, path: Path, *, show: bool
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return str(path)


def create_figures(
    model: PullbackAffineSubspace,
    z0: np.ndarray,
    z_star: np.ndarray,
    results: dict[str, MethodResult],
    figure_directory: Path,
    *,
    show: bool = False,
) -> dict[str, str]:
    """Create the five agreed diagnostic figures."""

    figure_directory = Path(figure_directory)
    paths: dict[str, str] = {}
    if not results:
        return paths

    # 1. Theorem-specific target error.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    rn = results.get("rn")
    if rn is not None:
        ax.semilogy(
            [row["k"] for row in rn.history],
            _positive([row["target_error_z"] for row in rn.history]),
            marker="o",
            label=r"RN: $\|z_k-z_\star\|_2$",
        )
    irn = results.get("irn")
    if irn is not None:
        ax.semilogy(
            [row["k"] for row in irn.history],
            _positive([row["target_error_x"] for row in irn.history]),
            marker="s",
            label=r"IRN: $\|x(z_k)-x(z_\star)\|_2$",
        )
    ax.set(title="Theorem-specific target error", xlabel="iteration", ylabel="error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    paths["target_error"] = _finish_figure(
        fig, figure_directory / "target_error.png", show=show
    )

    # 2. Method-specific field norms are separated to avoid suggesting equality.
    methods = list(results)
    fig, axes = plt.subplots(
        1, len(methods), figsize=(6.0 * len(methods), 4.5), squeeze=False
    )
    for ax, method in zip(axes.ravel(), methods):
        result = results[method]
        if method == "rn":
            values = [row["q_norm"] for row in result.history]
            ylabel = r"$\|q_k\|_2=\|X_{\mathrm{RN}}\|_g$"
            title = "RN field norm"
        else:
            values = [row["irn_field_norm_l2"] for row in result.history]
            ylabel = r"$\|U_k\xi_k\|_2=\|X_{\mathrm{IRN}}\|_2$"
            title = "IRN field norm"
        ax.semilogy(
            [row["k"] for row in result.history],
            _positive(values),
            marker="o",
        )
        ax.set(title=title, xlabel="iteration", ylabel=ylabel)
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    paths["field_norm"] = _finish_figure(
        fig, figure_directory / "field_norm.png", show=show
    )

    # 3. Shared objective values.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for method, result in results.items():
        ax.semilogy(
            [row["k"] for row in result.history],
            _positive([row["objective"] for row in result.history]),
            marker="o",
            label=method.upper(),
        )
    ax.set(
        title="Quadratic inverse-problem objective",
        xlabel="iteration",
        ylabel=r"$\frac{1}{2}\|Ax_k-b\|_2^2$",
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    paths["objective"] = _finish_figure(
        fig, figure_directory / "objective.png", show=show
    )

    # 4. Ambient trajectory on the pullback curve.
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    all_z = [np.asarray(z0, dtype=float), np.asarray(z_star, dtype=float)]
    for result in results.values():
        all_z.extend(np.asarray(result.arrays["z"], dtype=float))
    z_values = np.vstack(all_z)[:, 0]
    margin = max(0.5, 0.1 * float(np.ptp(z_values)))
    curve_z = np.linspace(float(z_values.min() - margin), float(z_values.max() + margin), 500)
    curve_x = np.array([model.x(np.array([value])) for value in curve_z])
    ax.plot(curve_x[:, 0], curve_x[:, 1], color="0.65", linewidth=2, label="pullback curve")
    markers = {"rn": "o", "irn": "s"}
    for method, result in results.items():
        trajectory = result.arrays["x"]
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            marker=markers[method],
            linewidth=1.6,
            label=method.upper(),
        )
        for k, point in enumerate(trajectory):
            ax.annotate(str(k), point, fontsize=8)
    x0 = model.x(z0)
    x_star = model.x(z_star)
    ax.scatter(*x0, s=75, color="tab:red", label="start", zorder=5)
    ax.scatter(*x_star, s=150, marker="*", color="gold", edgecolor="black", label="target", zorder=6)
    ax.set(
        title="Ambient trajectories",
        xlabel=r"$x_1$",
        ylabel=r"$x_2$",
        aspect="equal",
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    paths["trajectory"] = _finish_figure(
        fig, figure_directory / "trajectory.png", show=show
    )

    # 5. Local quadratic-convergence ratios, with each method's target error.
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    plotted = False
    for method, result in results.items():
        points = [
            (row["k"], row["quadratic_ratio"])
            for row in result.history
            if row.get("quadratic_ratio") is not None
            and np.isfinite(row["quadratic_ratio"])
        ]
        if not points:
            continue
        ks, ratios = zip(*points)
        label = (
            r"RN, $e_k=\|z_k-z_\star\|_2$"
            if method == "rn"
            else r"IRN, $e_k=\|x_k-x_\star\|_2$"
        )
        ax.semilogy(ks, _positive(list(ratios)), marker="o", label=label)
        plotted = True
    ax.set(
        title="Observed quadratic ratio",
        xlabel="iteration k",
        ylabel=r"$e_{k+1}/e_k^2$",
    )
    ax.grid(True, which="both", alpha=0.3)
    if plotted:
        ax.legend()
    fig.tight_layout()
    paths["quadratic_ratio"] = _finish_figure(
        fig, figure_directory / "quadratic_ratio.png", show=show
    )

    return paths


def create_river_publication_figures(results_root, figure_directory=None):
    """Generate the four River paper figures from computed RN and IRN runs."""
    from .river_publication import generate_river_publication_figures

    return generate_river_publication_figures(results_root, figure_directory)
