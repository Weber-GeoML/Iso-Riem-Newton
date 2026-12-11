"""Publication figures for River experiments computed by both RN and IRN.

Run provenance belongs in JSON metadata.  Visible plot labels describe only
the methods, mathematical coordinates, and outcomes.  This module never loads
historical comparators or executes an optimizer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np

METHODS = ("rn", "irn")
STAGES = ("R5a", "R5b")
ETA_VALUES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
TARGET_T = 2.0 * math.asinh(1.0)
PALETTE = {"target": "#1b9e77", "stationary": "#e6ab02", "failure": "#b2182b"}
FORBIDDEN_VISIBLE_WORDS = (
    "saved", "comparator", "fresh", "reused", "reuse", "old", "new",
    "draft", "provisional", "review", "legacy", "archive", "archived", "rerun",
)
_FORBIDDEN = re.compile(r"\b(?:" + "|".join(FORBIDDEN_VISIBLE_WORDS) + r")\b", re.I)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _truth(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("True", "true", 1):
        return True
    if value in ("False", "false", 0):
        return False
    raise ValueError(f"Expected an explicit success flag, received {value!r}")


def audit_visible_labels(fig: plt.Figure) -> dict[str, Any]:
    """Inspect every visible text artist after layout, before writing an image."""
    fig.canvas.draw()
    labels = sorted({artist.get_text() for artist in fig.findobj(Text)
                     if artist.get_visible() and artist.get_text().strip()})
    forbidden = [label for label in labels if _FORBIDDEN.search(label)]
    if forbidden:
        raise ValueError(f"Non-publication text in figure: {forbidden}")
    titles = [ax.get_title() for ax in fig.axes]
    if titles != ["RN", "IRN"]:
        raise ValueError(f"Unexpected method titles: {titles}")
    legend_texts = [[text.get_text() for text in ax.get_legend().get_texts()]
                    for ax in fig.axes if ax.get_legend() is not None]
    return {
        "passed": True, "visible_text": labels, "method_titles": titles,
        "legend_text": legend_texts, "forbidden_visible_words": list(FORBIDDEN_VISIBLE_WORDS),
        "axes": [{"title": ax.get_title(), "xlabel": ax.get_xlabel(),
                  "ylabel": ax.get_ylabel(), "xlim": list(ax.get_xlim()),
                  "ylim": list(ax.get_ylim()), "line_count": len(ax.lines),
                  "collection_count": len(ax.collections)} for ax in fig.axes],
        "footnotes": [text.get_text() for text in fig.texts if text.get_visible()],
    }


def _normalize_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    seen = set()
    for source in records:
        row = dict(source)
        if row["stage"] not in STAGES or row["method"] not in METHODS:
            raise ValueError("Publication records must be R5a/R5b and RN/IRN")
        row["eta"], row["t0"] = float(row["eta"]), float(row["t0"])
        if not all(math.isfinite(row[key]) for key in ("eta", "t0")) or row["eta"] <= 0:
            raise ValueError("Physical coordinates and eta must be finite; eta must be positive")
        row["reached_target"] = _truth(row["reached_target"])
        row["stationary_converged"] = _truth(row["stationary_converged"])
        if row["reached_target"] and not row["stationary_converged"]:
            raise ValueError("Any-stationary counts must include target recoveries")
        key = (row["stage"], row["eta"], row["t0"], row["method"])
        if key in seen:
            raise ValueError(f"Duplicate publication start: {key}")
        seen.add(key)
        normalized.append(row)
    if not normalized:
        raise ValueError("No River records supplied")
    for stage in STAGES:
        for method in METHODS:
            if not any(r["stage"] == stage and r["method"] == method for r in normalized):
                raise ValueError(f"Missing {stage}/{method} data")
        sets = [{(r["eta"], r["t0"], r["cohort"]) for r in normalized
                 if r["stage"] == stage and r["method"] == method} for method in METHODS]
        if sets[0] != sets[1]:
            raise ValueError(f"RN and IRN must use the same computed start set in {stage}")
    return normalized


def _central_intervals(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    intervals = []
    for stage in STAGES:
        etas = sorted({r["eta"] for r in records if r["stage"] == stage})
        for eta in etas:
            for method in METHODS:
                points = sorted((r for r in records if r["stage"] == stage
                                 and r["eta"] == eta and r["method"] == method),
                                key=lambda r: r["t0"])
                center = min(range(len(points)), key=lambda i: abs(points[i]["t0"] - TARGET_T))
                result = {"stage": stage, "eta": eta, "method": method,
                          "sample_count": len(points), "target_t": TARGET_T}
                for outcome, flag in (("target", "reached_target"),
                                      ("stationary", "stationary_converged")):
                    if not points[center][flag]:
                        raise ValueError(f"The sampled point nearest the target does not pass {outcome}")
                    lo = hi = center
                    while lo > 0 and points[lo - 1][flag]:
                        lo -= 1
                    while hi + 1 < len(points) and points[hi + 1][flag]:
                        hi += 1
                    result[outcome + "_lower"] = points[lo]["t0"]
                    result[outcome + "_upper"] = points[hi]["t0"]
                    result[outcome + "_lower_at_grid_edge"] = lo == 0
                    result[outcome + "_upper_at_grid_edge"] = hi == len(points) - 1
                    result[outcome + "_lower_bracket_width"] = (
                        None if lo == 0 else points[lo]["t0"] - points[lo - 1]["t0"])
                    result[outcome + "_upper_bracket_width"] = (
                        None if hi == len(points) - 1 else points[hi + 1]["t0"] - points[hi]["t0"])
                intervals.append(result)
    return intervals


def create_river_publication_figures(
    records: Iterable[dict[str, Any]],
    output_directory: str | Path,
    *,
    provenance: dict[str, Any] | None = None,
    dpi: int = 300,
) -> dict[str, Any]:
    """Write four figures from computed, method-specific physical outcomes.

    Outcome maps use only main-grid starts. Central sampled components use
    every available computed start, separately for each method. Boundary
    bracket widths are recorded, not silently promoted to a finer resolution.
    Existing image files are never overwritten.
    """
    data = _normalize_records(records)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    names = [f"{stage.lower()}_{kind}.png" for stage in STAGES
             for kind in ("outcome_map", "central_intervals")]
    for name in names + ["PUBLICATION_LABEL_AUDIT.json", "PUBLICATION_FIGURES.json",
                         "central_intervals.csv", "main_counts.csv"]:
        if (output / name).exists():
            raise FileExistsError(f"Refusing to overwrite {output / name}")
    intervals = _central_intervals(data)
    # The full stationary component can extend left of the target component.
    # Shared limits must contain both asymmetric endpoints for both methods.
    lower = min(float(r[key]) for r in intervals for key in ("target_lower", "stationary_lower"))
    upper = max(float(r[key]) for r in intervals for key in ("target_upper", "stationary_upper"))
    interval_xlim = (min(-2.2, lower - 0.15), max(5.15, upper + 0.15))
    counts = []
    for stage in STAGES:
        for method in METHODS:
            group = [r for r in data if r["stage"] == stage and r["method"] == method
                     and r["cohort"] == "main"]
            if not group:
                raise ValueError(f"No main-grid outcomes for {stage}/{method}")
            counts.append({"stage": stage, "method": method, "n": len(group),
                           "target": sum(r["reached_target"] for r in group),
                           "any_stationary": sum(r["stationary_converged"] for r in group)})
    audits, paths = {}, {}
    style = {"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 15,
             "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
             "legend.fontsize": 11, "pdf.fonttype": 42, "ps.fonttype": 42}
    with plt.rc_context(style):
        for stage in STAGES:
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                     layout="constrained")
            for ax, method in zip(axes, METHODS):
                group = [r for r in data if r["stage"] == stage and r["method"] == method
                         and r["cohort"] == "main"]
                for category, label in (("target", "Target"),
                                        ("stationary", "Other stationary"),
                                        ("failure", "Failure")):
                    chosen = [r for r in group if (
                        "target" if r["reached_target"] else
                        "stationary" if r["stationary_converged"] else "failure") == category]
                    ax.scatter([r["t0"] for r in chosen], [r["eta"] for r in chosen],
                               s=12, marker="s", color=PALETTE[category], label=label)
                ax.axvline(TARGET_T, color="black", linestyle="--", linewidth=1)
                ax.set(title=method.upper(), ylabel=r"$\eta$", xlim=(-4.55, 7.55),
                       ylim=(0.1625, 2.0875))
                ax.set_yticks(sorted({r["eta"] for r in group}))
            axes[-1].set_xlabel(r"physical initialization $t_0$")
            axes[0].legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.38))
            path = output / f"{stage.lower()}_outcome_map.png"
            audits[path.name] = audit_visible_labels(fig)
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
            paths[path.name] = str(path)

            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True,
                                     sharey=True, layout="constrained")
            for ax, method in zip(axes, METHODS):
                group = sorted((r for r in intervals if r["stage"] == stage
                                and r["method"] == method), key=lambda r: r["eta"])
                yy = [r["eta"] for r in group]
                ax.fill_betweenx(yy, [r["stationary_lower"] for r in group],
                                 [r["stationary_upper"] for r in group],
                                 color="#7570b3", alpha=0.22, label="Any stationary point")
                ax.fill_betweenx(yy, [r["target_lower"] for r in group],
                                 [r["target_upper"] for r in group],
                                 color=PALETTE["target"], alpha=0.45, label="Target")
                ax.axvline(TARGET_T, color="black", linestyle="--", linewidth=1)
                ax.set(title=method.upper(), xlabel=r"physical initialization $t_0$",
                       xlim=interval_xlim, ylim=(0.1625, 2.0875))
                ax.set_yticks(yy)
            axes[0].set_ylabel(r"$\eta$")
            axes[0].legend(loc="lower center", fontsize=10)
            path = output / f"{stage.lower()}_central_intervals.png"
            audits[path.name] = audit_visible_labels(fig)
            # Only one target-reference line per panel; no historical overlays.
            if any(len(ax.lines) != 1 for ax in axes):
                raise ValueError("Unexpected line overlay in an interval panel")
            fig.savefig(path, dpi=dpi)
            plt.close(fig)
            paths[path.name] = str(path)
    for name, rows in (("central_intervals.csv", intervals), ("main_counts.csv", counts)):
        with (output / name).open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    metadata = {
        "figure_files": paths, "figure_sha256": {name: _sha(Path(p)) for name, p in paths.items()},
        "record_count": len(data), "main_counts": counts, "central_intervals": intervals,
        "mathematical_target_t": TARGET_T, "dpi": dpi,
        "common_interval_xlim": list(interval_xlim),
        "main_grid_only_for_outcomes": True, "intervals_use_computed_available_starts": True,
        "historical_results_loaded_for_publication_figures": False,
        "archived_boundary_overlays": False, "provenance": provenance or {},
    }
    (output / "PUBLICATION_LABEL_AUDIT.json").write_text(json.dumps(audits, indent=2) + "\n")
    (output / "PUBLICATION_FIGURES.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def load_river_records(
    results_root: str | Path, *, require_complete_paper: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read only the specified dataset's actually computed method summaries."""
    root = Path(results_root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    cases = manifest["cases"]
    if require_complete_paper and len(cases) != 7288:
        raise ValueError(f"Expected the approved 7288 configurations, got {len(cases)}")
    records, inputs = [], []
    solver_calls = {method: 0 for method in METHODS}
    for case in cases:
        path = root / "runs" / case["case_id"] / "summary.json"
        summary = json.loads(path.read_text())
        if set(summary.get("executed_methods", [])) != set(METHODS):
            raise ValueError(f"Both methods were not computed in {path}")
        for method in METHODS:
            if summary.get("method_solver_calls", {}).get(method) != 1:
                raise ValueError(f"Expected one actual {method} solve in {path}")
            solver_calls[method] += 1
        trial = case["config"].get("r5_trial")
        if trial is None:
            continue
        stage = trial["subcase"]
        is_main = any(ref.get("stage") == stage and ref.get("cohort") == "main"
                      for ref in case.get("references", []))
        for method in METHODS:
            branch = summary["methods"][method]
            records.append({"stage": stage, "method": method,
                            "eta": float(trial["eta"]), "t0": float(trial["t0"]),
                            "cohort": "main" if is_main else "boundary",
                            "reached_target": branch["reached_target"],
                            "stationary_converged": branch["stationary_converged"],
                            "case_id": case["case_id"]})
        inputs.append({"case_id": case["case_id"], "summary": str(path), "sha256": _sha(path)})
    data = _normalize_records(records)
    if require_complete_paper:
        for stage in STAGES:
            for method in METHODS:
                main = [r for r in data if r["stage"] == stage and r["method"] == method
                        and r["cohort"] == "main"]
                if len(main) != 3087 or set(r["eta"] for r in main) != set(ETA_VALUES):
                    raise ValueError(f"Incomplete main grid for {stage}/{method}")
                if any(sum(r["eta"] == eta for r in main) != 441 for eta in ETA_VALUES):
                    raise ValueError(f"Expected 441 main starts per eta for {stage}/{method}")
    return data, {"results_root": str(root), "manifest_sha256": _sha(manifest_path),
                  "configuration_count": len(cases), "actual_solver_calls": solver_calls,
                  "input_summaries": inputs}


def generate_river_publication_figures(
    results_root: str | Path, output_directory: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(results_root)
    records, provenance = load_river_records(root)
    return create_river_publication_figures(
        records, root / "analysis" if output_directory is None else output_directory,
        provenance=provenance,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate River publication figures")
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    result = generate_river_publication_figures(args.results_root, args.output_directory)
    print(json.dumps({"figures": result["figure_files"], "visible_label_audit": "passed"}, indent=2))
