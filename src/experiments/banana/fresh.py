"""Run and plot the eight published Banana cases from fresh solver output."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

# Direct script invocation uses isolated Python.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.banana import banana
from irn_sources import load, source_file

# The published rows of tab:banana-saved-outcomes are comparison targets.
EXPECTED_OUTCOMES = {
    "positive_10": (9, 3, "reached_target"),
    "positive_100": (15, 4, "reached_target"),
    "positive_1000": (21, 4, "reached_target"),
    "positive_10000": (26, 4, "reached_target"),
    "negative_m1p0101010101010104": (1, 3, "escaped"),
    "negative_1p8181818181818166": (1, 5, "reached_target"),
    "negative_2p2222222222222214": (1, 5, "escaped"),
    "negative_20": (1, 3, "linear_solve_failed"),
}
EXPECTED_STOPPING = {
    "target_tolerance": 1e-8,
    "stationarity_tolerance": 1e-10,
    "step_tolerance": 1e-13,
}


def run_cases(manifest, output):
    import numpy as np

    for filename, expected in manifest["frozen_source_sha256"].items():
        if banana.digest(source_file("banana", filename)) != expected:
            raise ValueError(f"Frozen numerical source changed: {filename}")
    load("banana")
    from irn_banana import banana_isoexp_diagnostic as iso
    from irn_banana import experiment, solvers
    from irn_banana.storage import json_safe

    fallback_file = Path(__file__).with_name("roundoff.py")
    if banana.digest(fallback_file) != manifest["release_fallback_sha256"]:
        raise ValueError("Release fallback differs from the packaged source")
    from experiments.banana import roundoff

    modules = (iso, experiment, solvers)
    origins = {module.__name__: Path(module.__file__).resolve() for module in modules}
    for name, origin in origins.items():
        if origin != source_file("banana", f"irn_experiments/{origin.name}"):
            raise RuntimeError(f"External numerical code was imported: {name}")
    if Path(roundoff.__file__).resolve() != fallback_file:
        raise RuntimeError("External roundoff helper was imported")
    origins[roundoff.__name__] = fallback_file

    original_scale = iso.solve_scale
    iso.solve_scale = roundoff.scale_with_roundoff_fallback
    cases = []
    try:
        for case in manifest["cases"]:
            config = case["config"]
            roundoff.active_target = np.asarray(config["z_star"], dtype=float)
            roundoff.active_target_tolerance = config["solver"]["target_tolerance_irn"]
            iso.CALL_RECORDS.clear()
            # Keep the full steps, endpoint policy, and shared stops in app:banana-experiment-settings.
            run = experiment.run_experiment(
                config, results_root=output, save_artifacts=False,
                save_figures=False, show_plots=False, verbose=False,
            )
            if not run.target_validation["passed"] or set(run.methods) != set(banana.METHODS):
                raise ValueError(f"Target validation failed for {case['case_id']}")
            for method, result in run.methods.items():
                if len(result.arrays["z"]) != result.num_steps + 1:
                    raise ValueError(f"Incomplete {method} trajectory for {case['case_id']}")
            cases.append({
                "case_id": case["case_id"],
                "paper_id": case["paper_id"],
                "methods": {
                    method: {
                        "status": result.status, "num_steps": result.num_steps,
                        "z": result.arrays["z"][:, 0].tolist(),
                        "history": json_safe(result.history),
                    }
                    for method, result in run.methods.items()
                },
                "iso_exp_calls": json_safe(iso.CALL_RECORDS),
            })
    finally:
        iso.solve_scale = original_scale
    return cases, {name: str(path) for name, path in origins.items()}


def render_fresh(manifest, bundle, output):
    import numpy as np

    trajectories = {}
    for case in bundle["cases"]:
        trajectories[case["case_id"]] = {
            name: (
                {"status": method["status"], "num_steps": method["num_steps"]},
                np.asarray(method["z"], dtype=np.float64),
            )
            for name, method in case["methods"].items()
        }
    banana.render_outputs(manifest, trajectories, output)


def compare_to_paper(manifest, bundle, output):
    config_by_case = {case["case_id"]: case["config"] for case in manifest["cases"]}
    outcome_comparison = {}
    checked_lengths = 0
    maximum_defect = 0.0
    length_checks_passed = True
    thresholds_match = True
    for case in bundle["cases"]:
        rn, irn = (case["methods"][method] for method in banana.METHODS)
        expected_rn, expected_irn, expected_irn_status = EXPECTED_OUTCOMES[case["paper_id"]]
        outcome_comparison[case["paper_id"]] = {
            "case_id": case["case_id"],
            "rn": {"status": rn["status"], "num_steps": rn["num_steps"]},
            "irn": {"status": irn["status"], "num_steps": irn["num_steps"]},
            "matches_paper": (rn["status"] == "reached_target"
                              and rn["num_steps"] == expected_rn
                              and irn["status"] == expected_irn_status
                              and irn["num_steps"] == expected_irn),
        }
        settings = config_by_case[case["case_id"]]["solver"]
        for method in banana.METHODS:
            thresholds_match &= all(settings[f"{key}_{method}"] == expected
                                    for key, expected in EXPECTED_STOPPING.items())
        for call in case["iso_exp_calls"]:
            defect = call.get("relative_residual")
            checked_lengths += 1
            if isinstance(defect, (float, int)):
                maximum_defect = max(maximum_defect, defect)
            length_checks_passed &= (
                call["success"] and not call["roundoff_fallback"]
                and isinstance(defect, (float, int))
                and defect <= settings["iso_exp_tolerance"]
            )
    panels = banana.compare_figures(manifest, output)
    return {
        "trajectory_input": "fresh-trajectories.json",
        "paper_outcomes": outcome_comparison,
        "all_paper_outcomes_match": all(row["matches_paper"] for row in outcome_comparison.values()),
        "stopping_table_values_match": thresholds_match,
        "iso_exp_length_calls": checked_lengths,
        "maximum_relative_length_defect": maximum_defect,
        "all_iso_exp_checks_pass": length_checks_passed,
        "panels": panels,
        "panels_byte_identical": sum(row["matches_bytes"] for row in panels),
        "panels_pixel_identical": sum(row["matches_pixels"] for row in panels),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="A new output directory")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    banana.prepare_environment(output / ".cache")

    manifest = banana.read_json(banana.ROOT / "manifest.json")
    paper_ids = [case["paper_id"] for case in manifest["cases"]]
    if len(set(paper_ids)) != len(paper_ids) or set(paper_ids) != set(EXPECTED_OUTCOMES):
        raise ValueError("The manifest must contain all eight paper cases")

    # Keep this worker on the fresh path. It never calls banana.archive().
    cases, origins = run_cases(manifest, output)
    fresh_path = output / "fresh-trajectories.json"
    banana.write_json(fresh_path, {
        "origin": "fresh_frozen_solver",
        "started_from": "adopted case configurations",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases),
        "branches": sum(len(case["methods"]) for case in cases),
        "environment": banana.environment(),
        "resolved_modules": origins,
        "cases": cases,
    })
    bundle = json.loads(fresh_path.read_text(encoding="utf-8"))
    render_fresh(manifest, bundle, output)
    comparison = compare_to_paper(manifest, bundle, output)
    banana.write_json(output / "paper-comparison.json", comparison)
    print(f"{bundle['case_count']} fresh cases, {bundle['branches']} solver branches")
    print(f"{comparison['panels_byte_identical']}/{len(comparison['panels'])} panels match by SHA-256")
    return 0 if (comparison["all_paper_outcomes_match"]
                 and comparison["stopping_table_values_match"]
                 and comparison["all_iso_exp_checks_pass"]) else 1


if __name__ == "__main__":
    sys.exit(main())
