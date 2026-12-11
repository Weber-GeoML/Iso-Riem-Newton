"""Run the exact River paper configurations with fresh RN and IRN calls."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = HERE / "inputs"
METHODS = ("rn", "irn")
EXPECTED_CASES = {"r1-r4": 655, "r5": 6633}
SNAPSHOT = {"r1-r4": "river_r1_r4", "r5": "river_r5"}


def json_file(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def number(value):
    return float(value) if math.isfinite(value) else None


def load_inputs(protocol):
    manifest = json_file(INPUTS / "manifest.json")["protocols"][protocol]
    path = INPUTS / manifest["file"]
    if sha256(path) != manifest["sha256"]:
        raise ValueError(f"River case inputs changed: {path.name}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        cases = json.load(stream)
    ids = {case["case_id"] for case in cases}
    if len(ids) != EXPECTED_CASES[protocol] or len(cases) != len(ids):
        raise ValueError(f"Missing or duplicate cases in {path.name}")
    if any(set(case) != {"case_id", "config", "references"} for case in cases):
        raise ValueError("Unexpected fields in the River configurations")
    return cases, manifest["sha256"]


def verify_source(protocol):
    from irn_sources import source_file

    variant = SNAPSHOT[protocol]
    source_hashes = json_file(HERE / "reference" / "provenance.json")["source_sha256"][protocol]
    for relative_name, expected in source_hashes.items():
        if sha256(source_file(variant, relative_name)) != expected:
            raise ValueError(f"River source changed: {relative_name}")
    return source_hashes


def open_output(path):
    output = Path(path).expanduser().resolve()
    if any(output.is_relative_to(ROOT / folder) for folder in ("src", "paper_figures")):
        raise ValueError("Choose an output directory outside src and paper_figures.")
    output.mkdir(parents=True)
    return output


def write_case(stream, case, rn, irn):
    row = {**case, "methods": {"rn": summarize_method(case, rn), "irn": summarize_method(case, irn)}}
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    return row


def run_case(case, protocol, output, experiment, validate_target):
    config = case["config"]
    if protocol == "r1-r4":
        result = experiment.run_experiment(
            config, results_root=output, save_artifacts=False, save_figures=False,
            show_plots=False, verbose=False,
        )
        if not result.target_validation["passed"] or set(result.methods) != set(METHODS):
            raise RuntimeError(f"River target validation failed: {case['case_id']}")
        return result.methods
    model, problem, z0, z_target = experiment._build_problem(config)
    settings = experiment._solver_settings(config)
    river_isoexp = importlib.import_module(f"{experiment.__package__}.river_isoexp")
    if not river_isoexp.supports_river(model):
        raise ValueError(f"Expected the River physical endpoint branch: {case['case_id']}")
    validation = validate_target(model, problem, z_target, METHODS, **config["validation"])
    if not validation["passed"]:
        raise RuntimeError(f"River target validation failed: {case['case_id']}")
    return {
        "rn": experiment.run_rn(model, problem, z0, z_target, settings, verbose=False),
        "irn": experiment.run_irn(model, problem, z0, z_target, settings, verbose=False),
    }


def summarize_method(case, result):
    import numpy as np

    config = case["config"]
    history = result.history
    if len(history) != result.num_steps + 1 or history[-1]["event"] != result.status:
        raise RuntimeError(f"Inconsistent accepted trajectory for {case['case_id']}")
    final_z = float(result.z_final[0])
    reached_target = result.status == "reached_target"
    stationary_converged = reached_target or result.status == "stationary_other"
    trial = config.get("r5_trial")
    output = {
        "status": result.status,
        "num_steps": result.num_steps,
        "final_z": number(final_z),
        "final_objective": number(history[-1]["objective"]),
        "accepted_z": [number(row["z_json"][0]) for row in history],
        "solver_calls": 1,
        "freshly_computed": True,
    }
    if trial is None:
        output["common_projected_gradient_norm"] = number(history[-1]["common_projected_gradient_norm"])
        output["projected_gradient_history"] = [
            number(row["common_projected_gradient_norm"]) for row in history
        ]
    else:
        final_t = float(np.arcsinh(final_z) / trial["eta"])
        target_t = trial["t_star"]
        weight = trial["lambda"]
        beta = config["diffeo_params"]["beta"]
        field = final_t - target_t + weight * beta**2 * (math.sin(final_t) - math.sin(target_t)) * math.cos(final_t)
        physical_residual = abs(field / (1 + weight))
        physical_outcome = result.status
        if abs(final_t - target_t) <= 1e-8:
            physical_outcome = "reached_target"
        elif physical_residual <= 1e-10:
            physical_outcome = "stationary_other"
        reached_target = physical_outcome == "reached_target"
        stationary_converged = physical_outcome in ("reached_target", "stationary_other")
        output.update(
            final_t=number(final_t), physical_outcome=physical_outcome,
            physical_stationarity_residual=number(physical_residual),
        )
    output.update(reached_target=reached_target, stationary_converged=stationary_converged)
    return output


def case_table(rows):
    for row in rows:
        config = row["config"]
        trial = config.get("r5_trial")
        for method, result in row["methods"].items():
            yield {
                "case_id": row["case_id"], "stage": "/".join(ref["stage"] for ref in row["references"]),
                "cohort": "/".join(ref["cohort"] for ref in row["references"]),
                "z0": config["z0"][0], "eta": config["diffeo_params"]["eta"],
                "t0": None if trial is None else trial["t0"], "method": method,
                "native_status": result["status"],
                "physical_outcome": result.get("physical_outcome"),
                "num_steps": result["num_steps"], "final_z": result["final_z"],
                "final_objective": result["final_objective"],
                "reached_target": result["reached_target"],
                "stationary_converged": result["stationary_converged"],
            }


def write_csv(path, rows):
    rows = list(rows)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def r5_figure_records(rows):
    for row in rows:
        trial = row["config"]["r5_trial"]
        subcase = trial["subcase"]
        is_main = any(ref["stage"] == subcase and ref["cohort"] == "main" for ref in row["references"])
        for method, result in row["methods"].items():
            yield {
                "case_id": row["case_id"], "method": method, "stage": subcase,
                "eta": trial["eta"], "t0": trial["t0"], "cohort": "main" if is_main else "boundary",
                "reached_target": result["reached_target"],
                "stationary_converged": result["stationary_converged"],
            }


def full_outputs(output, rows, protocol, input_hash, *, publication=None):
    """Build the paper tables and figures from this run's accepted endpoints."""
    from experiments.river import run as report
    # The table functions take paired method records through this schema.
    table_rows = [{**row, "saved_methods": row["methods"]} for row in rows]
    if protocol == "r1-r4":
        tables = report.local_tables(table_rows)
    else:
        tables = report.r5_tables(report.r5_sets(table_rows))
    for name, values in tables.items():
        write_csv(output / name, values)
    if protocol == "r1-r4":
        return tuple(tables)
    if publication is None:
        raise ValueError("The R5 paper outputs require the R5 publication module.")
    publication.create_river_publication_figures(r5_figure_records(rows), output, provenance={
        "fresh_cases": len(rows), "input_sha256": input_hash, "source": "fresh accepted endpoints",
    })
    return (*tables, "r5a_outcome_map.png", "r5b_outcome_map.png",
            "r5a_central_intervals.png", "r5b_central_intervals.png",
            "main_counts.csv", "central_intervals.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, choices=tuple(SNAPSHOT))
    parser.add_argument("--output", required=True, type=Path, help="a new output directory")
    args = parser.parse_args()
    cases, input_hash = load_inputs(args.protocol)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    from irn_sources import load

    source_hashes = verify_source(args.protocol)
    output = open_output(args.output)
    os.environ["MPLBACKEND"] = "Agg"
    for setting, name in (("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "cache"), ("TMPDIR", "temp")):
        directory = output / name
        directory.mkdir()
        os.environ[setting] = str(directory)
    kernel = load(SNAPSHOT[args.protocol])
    experiment = importlib.import_module(f"{kernel.__name__}.experiment")
    validation = importlib.import_module(f"{kernel.__name__}.validation")
    print(f"{args.protocol}: {len(cases)} fresh cases, {2 * len(cases)} solver calls", flush=True)
    start_time = perf_counter()
    rows = []
    with (output / "fresh_cases.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        for index, case in enumerate(cases, start=1):
            methods = run_case(case, args.protocol, output, experiment, validation.validate_target)
            rows.append(write_case(stream, case, methods["rn"], methods["irn"]))
            if index % 250 == 0 or index == len(cases):
                print(f"Completed {index}/{len(cases)} cases", flush=True)
    write_csv(output / "case_summary.csv", case_table(rows))
    publication = importlib.import_module(f"{kernel.__name__}.river_publication") if args.protocol == "r5" else None
    artifacts = full_outputs(output, rows, args.protocol, input_hash, publication=publication)
    write_json(output / "verification.json", {
        "protocol": args.protocol, "mode": "paper", "paired_cases": len(cases),
        "solver_calls": {method: len(cases) for method in METHODS},
        "input_sha256": input_hash, "source_sha256": source_hashes,
        "elapsed_seconds": perf_counter() - start_time, "artifacts": list(artifacts),
    })
    print(f"Fresh River results in {output}", flush=True)


if __name__ == "__main__":
    main()
