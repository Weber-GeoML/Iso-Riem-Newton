"""Reproduce the River tables and R5 plots from frozen scientific records."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from importlib import import_module
import math
import os
from pathlib import Path
import statistics
import sys

BASE = Path(__file__).resolve().parent
SOURCE_ROOT = BASE.parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))
from irn_sources import load, source_file

PAPER_FIGURES = (BASE.parents[2] / "paper_figures" / "river_r5").resolve()
REFERENCE = BASE / "reference"
METHODS = ("rn", "irn")
ETAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
R3_WEIGHTS = (0.0, 0.5068052371, 0.7454248975, 0.8, 1.0, 1.5)
R4_WEIGHTS = (0.0, 0.5068052371, 0.7454248975, 1.0)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_cases(protocol, provenance):
    path = BASE / "records" / f"{protocol}.json.gz"
    if sha256(path) != provenance["record_bundle_sha256"][protocol]:
        raise ValueError(f"Frozen case bundle checksum mismatch: {protocol}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        cases = json.load(stream)
    ids = {case["case_id"] for case in cases}
    if len(ids) != len(cases) or len(cases) != provenance["paired_cases"][protocol]:
        raise ValueError(f"Incomplete or duplicated saved cases: {protocol}")
    for case in cases:
        if set(case["saved_methods"]) != set(METHODS):
            raise ValueError(f"Missing paired results: {case['case_id']}")
        for result in case["saved_methods"].values():
            if result["solver_calls"] != 1 or not result["freshly_computed"]:
                raise ValueError(f"Expected one fresh recorded method result: {case['case_id']}")
    return cases


def select(cases, stage, cohort=None, *, weight=None, target=None):
    def included(case):
        return any(ref["stage"] == stage and (cohort is None or ref["cohort"] == cohort)
                   for ref in case["references"])

    selected = [case for case in cases if included(case)]
    if weight is not None:
        selected = [case for case in selected if observation_weight(case["config"]) == weight]
    if target is not None:
        selected = [case for case in selected
                    if math.isclose(case["config"]["z_star"][0], target, abs_tol=1e-12)]
    return selected


def observation_weight(config):
    matrix = config["A"]
    return round((matrix[0][0] / matrix[1][1]) ** 2, 10)


def local_row(label, cases):
    if len(cases) != 8:
        raise ValueError(f"Expected eight near-target starts: {label}")
    config = cases[0]["config"]
    z = config["z_star"][0]
    beta, eta = (config["diffeo_params"][key] for key in ("beta", "eta"))
    expected_starts = sorted(round(z + sign * delta, 12)
                             for delta in (0.1, 0.05, 0.02, 0.01) for sign in (-1, 1))
    starts = sorted(round(case["config"]["z0"][0], 12) for case in cases)
    if starts != expected_starts:
        raise ValueError(f"Unexpected local grid: {label}")
    matrix = config["A"]
    weight = (matrix[0][0] / matrix[1][1]) ** 2
    t = math.asinh(z) / eta
    speed = 1.0 / (eta * math.hypot(1.0, z))
    numerator = -beta**2 * math.sin(2.0 * t)
    cosine_sq = math.cos(t) ** 2
    weighted = weight * numerator / (1.0 + weight * beta**2 * cosine_sq)
    full = numerator / (1.0 + beta**2 * cosine_sq)
    c_rn = 0.75 * (-2.0 * z / (1.0 + z**2) + speed * weighted)
    c_irn = 0.75 * speed * (weighted - full)
    means = []
    for method in METHODS:
        rows = [case["saved_methods"][method] for case in cases]
        if not all(row["reached_target"] for row in rows):
            raise ValueError(f"Unexpected non-target result in local table: {label}/{method}")
        means.append(statistics.mean(row["num_steps"] for row in rows))
    return {
        "case": label, "C_RN": round(c_rn, 6) or 0.0, "C_IRN": round(c_irn, 6) or 0.0,
        "mean_RN": means[0], "mean_IRN": means[1],
    }


def recovery_row(label, cases, n):
    if len(cases) != n:
        raise ValueError(f"Expected {n} paired results for {label}, got {len(cases)}")
    pairs = [(case["saved_methods"]["rn"], case["saved_methods"]["irn"]) for case in cases]
    rn_hits = sum(rn["reached_target"] for rn, _ in pairs)
    irn_hits = sum(irn["reached_target"] for _, irn in pairs)
    both = sum(rn["reached_target"] and irn["reached_target"] for rn, irn in pairs)
    return {
        "case": label, "starts": n, "target_RN": rn_hits, "target_IRN": irn_hits,
        "stationary_RN": sum(rn["stationary_converged"] for rn, _ in pairs),
        "stationary_IRN": sum(irn["stationary_converged"] for _, irn in pairs),
        "both": both, "RN_only": rn_hits - both, "IRN_only": irn_hits - both,
        "neither": n - rn_hits - irn_hits + both,
    }


def is_r5_main(case):
    stage = case["config"]["r5_trial"]["subcase"]
    return any(ref["stage"] == stage and ref["cohort"] == "main" for ref in case["references"])


def r5_sets(cases):
    keyed = {}
    for case in cases:
        trial = case["config"]["r5_trial"]
        key = (trial["subcase"], trial["eta"], trial["t0"])
        if key in keyed:
            raise ValueError(f"Duplicate R5 start: {key}")
        keyed[key] = case
    main = {stage: [] for stage in ("R5a", "R5b")}
    boundary = Counter()
    for (stage, eta, _), case in keyed.items():
        if stage not in main or eta not in ETAS:
            raise ValueError(f"Unexpected R5 stage or parametrization: {stage}, {eta}")
        if is_r5_main(case):
            main[stage].append(case)
        else:
            boundary[stage] += 1
    grid = {round(-4.0 + i * 0.025, 10) for i in range(441)}
    for stage, cohort in main.items():
        for eta in ETAS:
            starts = [case["config"]["r5_trial"]["t0"] for case in cohort
                      if case["config"]["r5_trial"]["eta"] == eta]
            if len(starts) != 441 or {round(start, 10) for start in starts} != grid:
                raise ValueError(f"R5 {stage} eta={eta} grid does not match the paper")
    if dict(boundary) != {"R5a": 207, "R5b": 252}:
        raise ValueError(f"Incomplete saved R5 boundary cohort: {boundary}")
    return main


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def local_tables(r14):
    memberships = Counter(ref["stage"] for case in r14 for ref in case["references"])
    if memberships != {"R1": 17, "R2": 16, "R3": 102, "R4": 560}:
        raise ValueError(f"Unexpected R1–R4 stage memberships: {dict(memberships)}")
    full = [
        local_row("R1/full-observation", select(r14, "R1", "near")),
        local_row("R2/first-target", select(r14, "R2", "near", target=math.sinh(math.pi / 4))),
        local_row("R2/second-target", select(r14, "R2", "near", target=0.5)),
    ]
    full.extend(local_row(f"R3/{weight:g}", select(r14, "R3", "near", weight=weight))
                for weight in R3_WEIGHTS if weight != 1.5)
    main = [{**row, "C_RN": abs(round(row["C_RN"], 3)), "C_IRN": abs(round(row["C_IRN"], 3))}
            for row in (full[0], full[1], full[2], full[4])]
    recovery = [
        recovery_row("R1/distant", select(r14, "R1", "distant"), 9),
        recovery_row("R2/near", select(r14, "R2", "near"), 16),
        recovery_row("R3/distant/all", select(r14, "R3", "distant"), 54),
    ]
    recovery.extend(recovery_row(f"R3/distant/{weight:g}",
                                 select(r14, "R3", "distant", weight=weight), 9)
                    for weight in R3_WEIGHTS)
    recovery.append(recovery_row("R4/all", select(r14, "R4"), 560))
    for weight in R4_WEIGHTS:
        subset = select(r14, "R4", weight=weight)
        actual = sorted(round(case["config"]["z0"][0], 10) for case in subset)
        expected = [round(-2.0 + i * 0.05, 10) for i in range(141) if i != 60]
        if actual != expected:
            raise ValueError(f"Unexpected R4 grid for lambda={weight}")
        recovery.append(recovery_row(f"R4/{weight:g}", subset, 140))
    return {
        "river_main_local_coefficients.csv": main,
        "river_local_coefficients_full.csv": full,
        "river_supplementary_recovery.csv": recovery,
    }


def r5_tables(r5):
    recovery = [recovery_row(stage + "/main", cohort, 3087) for stage, cohort in r5.items()]
    pooled = []
    for row in recovery:
        stage = row["case"].split("/")[0]
        flags = ("target",) if stage == "R5a" else ("target", "stationary")
        for flag in flags:
            rn, irn, n = row[f"{flag}_RN"], row[f"{flag}_IRN"], row["starts"]
            pooled.append({
                "case": stage, "outcome": "target/stationary" if stage == "R5a" else flag,
                "starts": n, "RN": rn, "IRN": irn, "percent_RN": round(100 * rn / n, 1),
                "percent_IRN": round(100 * irn / n, 1),
            })
    return {"river_supplementary_recovery.csv": recovery, "river_r5_summary.csv": pooled}


def tables(output, provenance, protocol=None):
    files = {}
    if protocol != "r5":
        files.update(local_tables(load_cases("r1-r4", provenance)))
    if protocol != "r1-r4":
        for name, rows in r5_tables(r5_sets(load_cases("r5", provenance))).items():
            files.setdefault(name, []).extend(rows)
    published = read_json(REFERENCE / "paper_tables.json")
    for name, rows in files.items():
        expected = published[name]
        if protocol is not None and name == "river_supplementary_recovery.csv":
            expected = [row for row in expected
                        if row["case"].startswith(("R5a/", "R5b/")) == (protocol == "r5")]
        if rows != expected:
            raise ValueError(f"Generated table differs from the recorded manuscript cells: {name}")
        write_csv(output / name, rows)
    return {"matches_paper_tables": True, "table_rows": {name: len(rows) for name, rows in files.items()}}


def use_frozen_source(protocol, provenance):
    variant = f"river_{protocol.replace('-', '_')}"
    for relpath, expected in provenance["source_sha256"][protocol].items():
        if sha256(source_file(variant, relpath)) != expected:
            raise ValueError(f"Frozen source checksum mismatch: {protocol}/{relpath}")
    sys.dont_write_bytecode = True
    return load(variant)


def figures(output, provenance):
    cases = load_cases("r5", provenance)
    r5_sets(cases)
    kernel = use_frozen_source("r5", provenance)
    publication = import_module(f"{kernel.__name__}.river_publication")

    records = []
    for case in cases:
        trial = case["config"]["r5_trial"]
        for method in METHODS:
            saved = case["saved_methods"][method]
            records.append({
                "stage": trial["subcase"], "eta": trial["eta"], "t0": trial["t0"],
                "method": method, "cohort": "main" if is_r5_main(case) else "boundary",
                "reached_target": saved["reached_target"],
                "stationary_converged": saved["stationary_converged"], "case_id": case["case_id"],
            })
    publication.create_river_publication_figures(records, output, provenance={
        "frozen_R5_cases": len(cases), "archive_manifest_sha256": provenance["archive_manifest_sha256"]["r5"],
    })
    from PIL import Image

    comparisons = {}
    for name, expected in provenance["figure_and_csv_sha256"].items():
        reference = (PAPER_FIGURES if name.endswith(".png") else REFERENCE) / name
        produced = output / name
        if sha256(reference) != expected:
            raise ValueError(f"Archived publication reference checksum mismatch: {name}")
        actual = sha256(produced)
        item = {"sha256_expected": expected, "sha256_generated": actual, "byte_identical": actual == expected}
        if name.endswith(".png"):
            with Image.open(reference) as original, Image.open(produced) as new:
                item["pixel_identical"] = ((original.mode, original.size) == (new.mode, new.size)
                                          and original.tobytes() == new.tobytes())
        comparisons[name] = item
    matches = all(match.get("pixel_identical", match["byte_identical"]) for match in comparisons.values())
    return {"saved_cases": len(cases), "matches_reference": matches, "comparison": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "tables", "figures"),
                        help="replay one protocol, rebuild all tables, or regenerate the R5 figures")
    parser.add_argument("--output", required=True, type=Path, help="a new output directory")
    parser.add_argument("--protocol", choices=("r1-r4", "r5"), help="required for replay")
    args = parser.parse_args()
    if (args.action == "replay") != (args.protocol is not None):
        parser.error("--protocol is required only for replay")
    out = args.output.expanduser().resolve()
    implementation = tuple(SOURCE_ROOT / folder for folder in (
        "diffeomorphisms", "geometry", "inverse_problems", "solvers", "reporting", "experiments/runners",
    ))
    if any(out.is_relative_to(base) for base in (REFERENCE, BASE / "records", PAPER_FIGURES, *implementation)):
        parser.error("--output must be separate from frozen evidence or source")
    provenance = read_json(REFERENCE / "provenance.json")
    out.mkdir()
    if args.action == "figures" or (args.action == "replay" and args.protocol == "r5"):
        os.environ["MPLBACKEND"] = "Agg"
        for name, folder in (("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "cache"), ("TMPDIR", "temp")):
            child = out / folder
            child.mkdir()
            os.environ[name] = str(child)
    if args.action == "figures":
        result = figures(out, provenance)
    else:
        result = tables(out, provenance, args.protocol)
        if args.action == "replay" and args.protocol == "r5":
            result.update(figures(out, provenance))
    write_json(out / "verification.json", result)
    print(json.dumps(result, indent=2))
    return 0 if result.get("matches_reference", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
