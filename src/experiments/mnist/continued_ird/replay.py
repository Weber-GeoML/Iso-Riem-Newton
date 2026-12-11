#!/usr/bin/env python3
"""Rebuild the November matched-start timing result from saved scalar records."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data"


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_data():
    manifest = read_json("checksums.json")
    actual = {
        path.relative_to(DATA).as_posix()
        for path in DATA.rglob("*")
        if path.is_file() and path.name != "checksums.json"
    }
    require(actual == set(manifest), "The saved data set has missing or unexpected files.")
    for name, expected in manifest.items():
        payload = (DATA / name).read_bytes()
        require(hashlib.sha256(payload).hexdigest() == expected, f"Checksum mismatch: {name}")


def available_state(states, elapsed):
    return next(state for state in reversed(states) if state["elapsed_seconds"] <= elapsed)


def finite_nonnegative(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def load_cases(protocol):
    fixture = read_json("fixture_manifest.json")
    inputs = fixture["rows"]
    history = read_json("archived_irn.json")["rows"]
    require(len(inputs) == len(history) == fixture["count"] == 30, "Expected thirty matched cases.")
    require(len({row["target_id"] for row in inputs}) == 30, "Duplicate target.")
    require(all(sum(row["digit"] == digit for row in inputs) == 3 for digit in range(10)),
            "The saved cohort must contain exactly three targets per digit.")
    for ordinal, (shared, irn) in enumerate(zip(inputs, history)):
        target = shared["target_id"]
        label = shared["name"]
        ird = read_json(f"cases/{label}.json")
        require(all(row["ordinal"] == ordinal and row["target_id"] == target
                    for row in (shared, ird, irn)), f"Unmatched identities for {label}.")
        require(ird["native_input_identity"] == {"z": shared["z"], "datum": shared["datum"]}
                and shared["z"] == irn["initial_z_identity"], f"Different switch/datum identity for {target}.")
        require(shared["ird_remaining_steps"] == 100 - shared["prefix_steps"] == ird["iteration_budget"]
                and shared["prefix_steps"] == ird["original_prefix_steps"],
                f"Different recorded update budget for {target}.")
        require(irn["source_run_fingerprint"] == fixture["source_run_fingerprint"]
                and irn["name"] == label and not irn["accepted_iterate_timestamps_recorded"],
                f"Unexpected IRN archive at {target}.")
        require(ird["wall_budget_seconds"] == protocol["wall_cap_seconds_per_arm"]
                and ird["arm"] == "continued_armijo_ird" and not ird["newton_solves"],
                f"Unexpected IRD record for {target}.")
        states = ird["states"]
        require(bool(states) and states[0]["elapsed_seconds"] == 0
                and states[0]["rho"] == shared["saved_rho"]
                and states[0]["objective"] == shared["saved_F"], f"Missing saved switch for {target}.")
        require(all(state["state_index"] == index and finite_nonnegative(state["elapsed_seconds"])
                    and finite_nonnegative(state["rho"]) for index, state in enumerate(states))
                and all(first["elapsed_seconds"] <= second["elapsed_seconds"]
                        for first, second in zip(states, states[1:])),
                f"Inconsistent IRD state history for {target}.")
        require(finite_nonnegative(irn["physical_stage_wall_seconds"])
                and finite_nonnegative(irn["final_rho"]), f"Invalid IRN return for {target}.")
        yield shared, ird, irn


def rebuild():
    protocol = read_json("protocol.json")
    expected = read_json("recorded_summary.json")
    cutoff = protocol["wall_cap_seconds_per_arm"]
    tolerance = protocol["threshold_rho"]
    count = {"IRD_success": 0, "IRD_capped": 0, "IRD_failed": 0,
             "IRN_saved_success_within_1200": 0, "IRN_saved_converged_original_budget": 0,
             "IRN_saved_capped_original_budget": 0}
    paired = {"both_success_by_budget": 0, "IRD_only": 0, "IRN_only": 0, "neither": 0, "pending_IRD": 0}
    after_cutoff = []
    pairs = []
    equal_time = []
    for shared, ird, irn in load_cases(protocol):
        target = shared["target_id"]
        ird_hits = [state for state in ird["states"]
                    if state["elapsed_seconds"] <= cutoff and state["rho"] <= tolerance]
        ird_success = bool(ird_hits)
        irn_return = irn["physical_stage_wall_seconds"]
        irn_converged = irn["status"] == "residual_tolerance" and irn["final_rho"] <= tolerance
        irn_success = irn_converged and irn_return <= cutoff
        require(ird_success == ird["success_within_budget"] and irn_converged == irn["converged"],
                f"Recorded success flags disagree with saved residuals for {target}.")
        require(not ird_success or ird_hits[0]["elapsed_seconds"] == ird["time_to_threshold_seconds"],
                f"Recorded IRD threshold time differs for {target}.")
        final = available_state(ird["states"], cutoff)
        require(final == ird["available_final"], f"Recorded IRD cutoff state differs for {target}.")
        count["IRD_success"] += ird_success
        count["IRD_capped"] += bool(ird["right_censored"])
        count["IRD_failed"] += bool(ird["failed"])
        count["IRN_saved_success_within_1200"] += irn_success
        count["IRN_saved_converged_original_budget"] += irn_converged
        count["IRN_saved_capped_original_budget"] += irn["status"] == "iteration_cap_reached"
        outcome = {(True, True): "both_success_by_budget", (True, False): "IRD_only",
                   (False, True): "IRN_only", (False, False): "neither"}
        paired[outcome[ird_success, irn_success]] += 1
        if irn_return > cutoff:
            after_cutoff.append({"target_id": target, "return_seconds": irn_return,
                                 "status": irn["status"], "accepted_updates": irn["accepted_updates"],
                                 "return_rho": irn["final_rho"]})
        pairs.append({
            "ordinal": shared["ordinal"], "target_id": target,
            "IRD_success_by_cutoff": ird_success, "IRD_status": ird["kernel_status"],
            "IRD_wall_seconds": ird["actual_wall_seconds"], "IRD_rho_at_cutoff": final["rho"],
            "IRN_success_returned_by_cutoff": irn_success, "IRN_status": irn["status"],
            "IRN_original_return_seconds": irn_return, "IRN_original_return_rho": irn["final_rho"],
            "IRN_rho_known_at_cutoff": irn_return <= cutoff,
        })
        require(len(protocol["equal_time_seconds"]) == len(ird["equal_time"]),
                f"Incomplete saved IRD time grid for {target}.")
        for seconds, saved in zip(protocol["equal_time_seconds"], ird["equal_time"]):
            state = available_state(ird["states"], seconds)
            require({"seconds": seconds, **state} == saved, f"Saved IRD time sample differs for {target}.")
            # Use a saved IRN residual only from its return time onward (app:mnist-settings).
            available = irn_return <= seconds
            equal_time.append({
                "target_id": target, "seconds": seconds,
                "IRD_rho": state["rho"], "IRD_state_available_at": state["elapsed_seconds"],
                "IRN_archived_rho_available": available,
                "IRN_rho": irn["final_rho"] if available else None,
                "IRN_availability_basis": "archived terminal state" if available else "not recorded",
            })
    availability = {
        str(seconds): sum(row["IRN_archived_rho_available"] for row in equal_time if row["seconds"] == seconds)
        for seconds in protocol["equal_time_seconds"]
    }
    require(count == expected["counts"] == read_json("recorded_completion.json")["summary"],
            "Rebuilt outcomes differ from the original summary or completion record.")
    require(paired == expected["paired_success"], "Rebuilt paired outcomes differ from the original summary.")
    require(availability == {time: row["historical_IRN_comparable_pairs"]
                             for time, row in expected["equal_time_supported"].items()},
            "Rebuilt cutoff coverage differs from the original summary.")
    require(len(pairs) == expected["cohort_n"] and expected["complete"], "Source campaign is incomplete.")
    summary = {
        "cohort_n": len(pairs), "stationarity_tolerance": tolerance, "cutoff_seconds": cutoff,
        "counts": count, "paired_success": paired, "archived_IRN_equal_time_coverage": availability,
        "IRD_median_actual_wall_seconds": median(row["IRD_wall_seconds"] for row in pairs),
        "archived_IRN_returns_after_cutoff": after_cutoff,
    }
    require(summary["IRD_median_actual_wall_seconds"] == expected["IRD_actual_wall_seconds"]["median"],
            "Rebuilt median IRD time differs from the original summary.")
    return summary, pairs, equal_time


def latex(summary):
    n = summary["cohort_n"]
    counts = summary["counts"]
    ird = counts["IRD_success"]
    irn = counts["IRN_saved_success_within_1200"]
    return "\n".join((
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Refinement & Reached tolerance by cutoff & Success rate \\",
        r"\midrule",
        f"Continued Armijo IRD & {ird}/{n} & {100 * ird / n:.1f}" + r"\% \\",
        f"Iso-Exp IRN & {irn}/{n} & {100 * irn / n:.1f}" + r"\% \\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ))


def report(summary):
    n = summary["cohort_n"]
    cutoff = summary["cutoff_seconds"]
    tolerance = summary["stationarity_tolerance"]
    counts = summary["counts"]
    irn_in = counts["IRN_saved_success_within_1200"]
    ird_in = counts["IRD_success"]
    late = [row for row in summary["archived_IRN_returns_after_cutoff"] if row["status"] == "residual_tolerance"]
    missing = n - summary["archived_IRN_equal_time_coverage"][str(cutoff)]
    lines = [
        "# MNIST matched-start timing",
        "",
        f"From {n} matched saved IRD switches, {irn_in}/{n} ({100 * irn_in / n:.1f}%) "
        f"archived Iso-Exp IRN refinements returned within {cutoff:g} seconds at residual "
        f"at most {tolerance:g}. Continued Armijo IRD reached that tolerance on {ird_in}/{n}.",
        "",
        f"The timer stopped {counts['IRD_capped']}/{n} continued IRD runs. Those runs supply no "
        "evidence about IRD progress after the cutoff. The archived IRN runs have no per-iterate "
        f"timestamps, so {missing}/{n} IRN residuals are unobserved at the cutoff. "
        f"Under the original iteration cap, {counts['IRN_saved_converged_original_budget']}/{n} "
        f"archived IRN runs met tolerance and {counts['IRN_saved_capped_original_budget']} capped.",
    ]
    for row in late:
        minutes, seconds = divmod(round(row["return_seconds"]), 60)
        lines += ["", f"One archived success after the cutoff was {row['target_id']}. "
                  f"It returned at {row['return_seconds']:.3f} seconds ({minutes} min {seconds:02d} s), "
                  f"after {row['accepted_updates']} updates, with residual {row['return_rho']:.9g}."]
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new directory for the rebuilt outputs.")
    args = parser.parse_args()
    verify_data()
    summary, pairs, equal_time = rebuild()
    if args.output is not None:
        args.output.mkdir(parents=False, exist_ok=False)
        for name, content in (
            ("timing_summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n"),
            ("matched_start_timing.tex", latex(summary)),
            ("matched_start_timing.md", report(summary)),
        ):
            (args.output / name).write_text(content, encoding="utf-8")
        write_csv(args.output / "paired_timing.csv", pairs)
        write_csv(args.output / "equal_time_with_missingness.csv", equal_time)
    print(report(summary), end="")


if __name__ == "__main__":
    main()
