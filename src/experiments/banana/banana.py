"""Reconstruct the Banana paper evidence or smoke-test the frozen solver."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT.parents[1]
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))
from irn_sources import load, source_file

REFERENCE = ROOT.parents[2] / "paper_figures" / "banana"
METHODS = ("rn", "irn")
STATUS = {
    "reached_target": "Target",
    "escaped": "Escape guard",
    "linear_solve_failed": "Scalar Jacobian guard",
}
TITLES = {
    "target_error": r"$|z_k-z_\star|$",
    "field_norm": r"$|F(z_k)|/\sqrt{S(z_k)}$",
}
STYLE = {
    "rn": {"color": "#1f77b4", "marker": "o"},
    "irn": {"color": "#ff7f0e", "marker": "s"},
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    return {
        "python": platform.python_version(), "system": platform.system(),
        "machine": platform.machine(), "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "matplotlib", "Pillow")
        },
    }


def prepare(output_name):
    output_root = ROOT / "build"
    output = (output_root / output_name).resolve()
    if output.parent != output_root or output.name != output_name:
        raise ValueError("--output must be one directory name inside build/")
    output.mkdir(parents=True, exist_ok=False)
    prepare_environment(ROOT / ".cache")
    return output


def prepare_environment(cache):
    if cache.resolve() != cache:
        raise ValueError(".cache must remain inside the experiment folder")
    for key, name in (
        ("MPLCONFIGDIR", "matplotlib"), ("XDG_CACHE_HOME", "xdg"),
        ("XDG_CONFIG_HOME", "config"), ("TMPDIR", "tmp"),
        ("TEMP", "tmp"), ("TMP", "tmp"),
    ):
        location = cache / name
        if location.resolve() != location:
            raise ValueError(f"Cache for {key} must remain inside .cache/")
        location.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(location)
    os.environ["MPLBACKEND"] = "Agg"
    sys.dont_write_bytecode = True


def archive(manifest):
    import numpy as np

    for filename, expected in manifest["evidence_sha256"].items():
        path = (REFERENCE / filename.removeprefix("reference/")
                if filename.startswith("reference/") else ROOT / filename)
        if digest(path) != expected:
            raise ValueError(f"Saved evidence does not match the manifest: {filename}")
    results = {}
    for case in manifest["cases"]:
        cid = case["case_id"]
        results[cid] = {}
        for method in METHODS:
            source = ROOT / "saved" / cid / method
            summary = read_json(source / "summary.json")
            history = read_json(source / "history.json")
            with np.load(source / "arrays.npz", allow_pickle=False) as saved:
                coordinates = saved["z"][:, 0].copy()
            if (len(coordinates) != summary["num_steps"] + 1
                    or len(coordinates) != len(history)
                    or not np.array_equal(coordinates, [state["z_json"][0] for state in history])
                    or coordinates[-1] != summary["final_z"]):
                raise ValueError(f"Inconsistent archive at case {cid} method {method}")
            results[cid][method] = (summary, coordinates)
    return results


def metrics(case, coordinates):
    import numpy as np

    config = case["config"]
    target = config["z_star"][0]
    error = coordinates - target
    curvature = config["diffeo_params"]["a"]
    derivative = error
    if case["family"] == "positive":
        derivative = error * (1 + 2 * curvature * curvature * coordinates * (coordinates + target))
    return {
        "target_error": np.abs(error),
        "field_norm": np.abs(derivative) / np.hypot(1.0, 2 * curvature * coordinates),
    }


def tables(cases, saved, output):
    cases_tex = []
    with (output / "banana-saved-outcomes.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("case_id", "A", "z0", "rn_steps", "rn_status", "irn_steps", "irn_status"))
        for case in cases:
            cid = case["case_id"]
            rn = saved[cid]["rn"][0]
            irn = saved[cid]["irn"][0]
            operator = "I_2" if case["family"] == "positive" else "diag(0,1)"
            z0 = case["config"]["z0"][0]
            writer.writerow((cid, operator, z0, rn["num_steps"], rn["status"],
                             irn["num_steps"], irn["status"]))
            latex_operator = r"\operatorname{diag}(0,1)" if operator == "diag(0,1)" else operator
            start = {1000: "10^3", 10000: "10^4"}.get(z0, str(z0))
            if start.endswith(".0"):
                start = start[:-2]
            cells = [latex_operator, start, rn["num_steps"], irn["num_steps"]]
            cases_tex.append(" & ".join("$" + str(cell) + "$" for cell in cells)
                             + " & " + STATUS[irn["status"]] + r" \\")
    table_tex = "\n".join([
        r"\begin{tabular}{@{}llrrl@{}}", r"\toprule",
        r"$A$ & $z_0$ & RN steps & IRN steps & IRN stopping reason \\",
        r"\midrule", *cases_tex, r"\bottomrule", r"\end{tabular}", "",
    ])
    (output / "banana-saved-outcomes.tex").write_text(table_tex, encoding="utf-8")

    rows = (
        (r"\text{Target}", r"|z-z_*|", "target_tolerance"),
        (r"\text{Stationarity}", r"|F(z)|/\sqrt{S(z)}", "stationarity_tolerance"),
        (r"\text{Small proposed step}", r"|z_{k+1}-z_k|", "step_tolerance"),
    )
    stop_tex = [r"\(\begin{array}{c|c|c}", r" & \mathrm{RN} & \mathrm{IRN}\\ \hline"]
    for label, expression, key in rows:
        values = []
        for method in METHODS:
            thresholds = {case["config"]["solver"][key + "_" + method] for case in cases}
            if len(thresholds) != 1:
                raise ValueError(f"Multiple paper stopping thresholds for {key} {method}")
            head, power = f"{thresholds.pop():.0e}".split("e")
            if head != "1":
                raise ValueError(f"Unexpected stopping threshold mantissa for {key} {method}")
            values.append(expression + r"\le10^{" + str(int(power)) + "}")
        stop_tex.append(" & ".join((label, *values)) + r"\\")
    stop_tex.extend([r"\end{array}\)", ""])
    (output / "banana-stopping-tests.tex").write_text("\n".join(stop_tex), encoding="utf-8")


def configure_plotting():
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 11, "mathtext.fontset": "cm",
        "axes.titlesize": 12, "axes.labelsize": 12, "legend.fontsize": 10,
        "text.usetex": False, "figure.dpi": 150,
    })


def make_panel(manifest, case, panel, trajectories):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    lower, upper = panel["axis_limits"]
    for method in METHODS:
        coordinates = trajectories[case["case_id"]][method][1]
        data = metrics(case, coordinates)[panel["metric"]].copy()
        data[data == 0] = manifest["zero_display_floor"]
        if not np.all(np.isfinite(data) & (data >= lower) & (data <= upper)):
            raise ValueError(f"Saved {method} data exceed the plot range for {panel['output']}")
        axis.plot(np.arange(len(data), dtype=int), data, lw=1.6,
                  markersize=4.5, label=method.upper(), **STYLE[method])
    axis.set_yscale("log")
    axis.set_ylim(lower, upper)
    axis.set_xlabel(r"Newton updates $k$")
    axis.set_ylabel(TITLES[panel["metric"]])
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    axis.grid(True, which="both", alpha=.25)
    axis.legend(loc="best")
    matrix = r"I_2" if case["family"] == "positive" else r"\operatorname{diag}(0,1)"
    start = format(case["config"]["z0"][0], ".7g")
    axis.set_title(r"$A=" + matrix + r",\quad z_0=" + start + "$")
    figure.tight_layout(rect=(0, 0, 1, 1))
    return figure


def save_panel(figure, output, panel):
    destination = output / "figures" / panel["output"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches="tight")


def render_outputs(manifest, trajectories, output):
    import matplotlib.pyplot as plt

    configure_plotting()
    cases = {case["case_id"]: case for case in manifest["cases"]}
    for panel in manifest["panels"]:
        figure = make_panel(manifest, cases[panel["case_id"]], panel, trajectories)
        save_panel(figure, output, panel)
        plt.close(figure)
    tables(manifest["cases"], trajectories, output)

def compare_figures(manifest, output):
    import numpy as np
    from PIL import Image

    results = []
    for panel in manifest["panels"]:
        destination = output / "figures" / panel["output"]
        reference = REFERENCE / panel["output"]
        if digest(reference) != panel["reference_sha256"]:
            raise ValueError(f"Reference figure does not match the manifest: {panel['output']}")
        with Image.open(reference) as old_file, Image.open(destination) as new_file:
            old = np.asarray(old_file.convert("RGBA"))
            new = np.asarray(new_file.convert("RGBA"))
        changed = int(np.any(old != new, axis=2).sum()) if old.shape == new.shape else None
        current_hash = digest(destination)
        results.append({
            "figure_label": panel["figure_label"], "panel": panel["panel"],
            "case_id": panel["case_id"], "path": str(destination.relative_to(output)),
            "reference_sha256": panel["reference_sha256"], "sha256": current_hash,
            "matches_bytes": current_hash == panel["reference_sha256"],
            "reference_pixels": list(old.shape[:2]), "generated_pixels": list(new.shape[:2]),
            "changed_pixels": changed, "matches_pixels": changed == 0,
        })
    return results


def reconstruct(manifest, saved, output):
    render_outputs(manifest, saved, output)
    results = compare_figures(manifest, output)
    write_json(output / "figure-comparison.json", {
        "environment": environment(), "panels": results,
        "all_reference_hashes_verified": True,
        "all_figure_bytes_match": all(row["matches_bytes"] for row in results),
        "all_figure_pixels_match": all(row["matches_pixels"] for row in results),
        "solver_calls": 0,
    })
    print(f"{sum(row['matches_bytes'] for row in results)}/{len(results)} Banana PNGs match by SHA-256, "
          f"{sum(row['matches_pixels'] for row in results)}/{len(results)} by pixels")
    return all(row["matches_pixels"] for row in results)


def smoke(manifest, saved, output):
    import numpy as np

    for filename, expected in manifest["frozen_source_sha256"].items():
        if digest(source_file("banana", filename)) != expected:
            raise ValueError(f"Frozen numerical source changed: {filename}")
    load("banana")
    from irn_banana import banana_isoexp_diagnostic as iso
    from irn_banana import experiment, solvers
    from experiments.banana import roundoff

    modules = (iso, experiment, solvers)
    for module in modules:
        logical = f"irn_experiments/{module.__name__.rsplit('.', 1)[-1]}.py"
        if Path(module.__file__).resolve() != source_file("banana", logical):
            raise RuntimeError(f"External numerical code was imported: {module.__name__}")
    if roundoff.iso is not iso:
        raise RuntimeError("Banana solver and its fallback loaded separate kernels")
    if digest(ROOT / "roundoff.py") != manifest["release_fallback_sha256"]:
        raise ValueError("Release fallback differs from the packaged source")
    original_scale = iso.solve_scale
    results = []
    # Apply the archived endpoint guard for eq:iso-exp-coordinate-scaling.
    iso.solve_scale = roundoff.scale_with_roundoff_fallback
    try:
        for case in manifest["cases"]:
            cid = case["case_id"]
            config = case["config"]
            roundoff.active_target = np.asarray(config["z_star"], dtype=float)
            roundoff.active_target_tolerance = config["solver"]["target_tolerance_irn"]
            iso.CALL_RECORDS.clear()
            # Use the paired full steps and shared stops in app:banana-experiment-settings.
            run = experiment.run_experiment(config, results_root=output,
                                            save_artifacts=False, save_figures=False,
                                            show_plots=False, verbose=False)
            if not run.target_validation["passed"] or set(run.methods) != set(METHODS):
                raise ValueError(f"Target validation failed for {cid}")
            defects = [call["relative_residual"] for call in iso.CALL_RECORDS]
            fallback_calls = sum(bool(call["roundoff_fallback"]) for call in iso.CALL_RECORDS)
            for method, result in run.methods.items():
                summary, old = saved[cid][method]
                new = result.arrays["z"][:, 0]
                common = min(len(new), len(old))
                same_shape = new.shape == old.shape
                coordinates_close = same_shape and np.allclose(new, old, rtol=5e-13, atol=5e-13)
                item = {
                    "case_id": cid, "method": method,
                    "status": result.status, "expected_status": summary["status"],
                    "accepted_updates": result.num_steps, "expected_updates": summary["num_steps"],
                    "coordinates_identical": same_shape and new.tobytes() == old.tobytes(),
                    "coordinates_match_within_comparison_tolerance": bool(coordinates_close),
                    "maximum_common_prefix_difference": float(np.max(np.abs(new[:common] - old[:common]))),
                    "z": new.tolist(),
                    "matches_paper": (result.status == summary["status"]
                                      and result.num_steps == summary["num_steps"]
                                      and bool(coordinates_close)),
                }
                if method == "irn":
                    maximum_defect = max(defects, default=0.0)
                    item.update(length_calls=len(defects), fallback_calls=fallback_calls,
                                max_length_relative_defect=maximum_defect)
                    item["matches_paper"] &= (fallback_calls == 0
                                              and maximum_defect <= config["solver"]["iso_exp_tolerance"])
                results.append(item)
    finally:
        iso.solve_scale = original_scale
    success = all(row["matches_paper"] for row in results)
    write_json(output / "numerical-smoke.json", {
        "environment": environment(), "cases": len(manifest["cases"]),
        "cwd": str(Path.cwd()), "manifest": str(ROOT / "manifest.json"),
        "saved_inputs": str(ROOT / "saved"),
        "resolved_modules": {module.__name__: str(Path(module.__file__).resolve()) for module in (*modules, roundoff)},
        "solver_branches": len(results),
        "source_manifest_sha256": manifest["adopted_manifest_sha256"],
        "comparison_tolerance": {"rtol": 5e-13, "atol": 5e-13},
        "all_match_paper": success, "all_coordinates_identical": all(
            row["coordinates_identical"] for row in results), "branches": results,
    })
    print(f"{sum(row['matches_paper'] for row in results)}/{len(results)} Banana smoke branches match, "
          f"{sum(row['coordinates_identical'] for row in results)}/{len(results)} bit-identical")
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reconstruct", "smoke"))
    parser.add_argument("--output", metavar="NAME", help="New directory name under build/")
    args = parser.parse_args()
    output = prepare(args.output or args.mode)
    manifest = read_json(ROOT / "manifest.json")
    saved = archive(manifest)
    command = reconstruct if args.mode == "reconstruct" else smoke
    return 0 if command(manifest, saved, output) else 1


if __name__ == "__main__":
    sys.exit(main())
