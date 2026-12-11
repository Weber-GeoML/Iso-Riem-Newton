"""Replay the October paper tables and panels from scoped saved results."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import sys

from PIL import Image


ROOT = Path(__file__).resolve().parent
# Isolated Python mode omits the script directory from its import path.
sys.path.insert(0, str(ROOT))
METHODS = (
    ("rd_rn", "RD + RN", "iso", "armijo_rd+rn"),
    ("irn_iso", "IRD + Iso-Exp IRN", "iso", "armijo_ird+irn"),
    ("irn_exp", "IRD + Exp-IRN", "exp", "armijo_ird+irn"),
)
PANEL_NAMES = ("clean.png", "noisy.png", "baseline.png", "iso-irn.png", "exp-irn.png")
CROPS = {"full-history.png": (0, 40, 1017, 540), "newton-refinement.png": (1017, 40, 2034, 540)}
CONFIG = "configs/mnist_two_pipeline_30_target_robust_v2_iso_exp.json"
INPUT_FILES = {
    "data/matched-results.json",
    "data/paper-figure-inputs.json",
    "data/provenance.json",
    "reference/paper.json",
    CONFIG,
    "configs/mnist_two_pipeline_30_target_robust_v2_exp.json",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read_verified_inputs():
    checksums = read_json(ROOT / "data/checksums.json")
    if set(checksums) != INPUT_FILES:
        raise ValueError("The October replay input list changed")
    for name, expected in checksums.items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"October replay input SHA-256 differs: {name}")
    return {name: read_json(ROOT / name) for name in INPUT_FILES}


def math_mode(value):
    return "$" + str(value) + "$"


def scientific_tex(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return math_mode(rf"{mantissa}\times10^{{{int(exponent)}}}")


def outcome_rows(results):
    rows = []
    counts = {}
    success_sets = {}
    for key, label, _, _ in METHODS:
        data = [target["methods"][key] for target in results.values()]
        successful = [record for record in data if record["summary"]["classification"] == "converged"]
        counts[key] = Counter(row["summary"]["status"] for row in data)
        success_sets[key] = {case for case, target in results.items()
                             if target["methods"][key]["summary"]["classification"] == "converged"}
        rho = median(row["summary"]["common_residual_final"] for row in successful)
        objective = median(row["summary"]["objective_final"] for row in successful)
        rmse = median(row["rmse"] for row in successful)
        columns = (label, math_mode(f"{len(successful)}/{len(data)}"), scientific_tex(rho),
                   math_mode(f"{objective:.2f}"), math_mode(f"{rmse:.4f}"))
        rows.append(" & ".join(columns) + r" \\")
    common = success_sets["irn_iso"] & success_sets["irn_exp"]
    paired = {
        "both": len(common),
        "iso_only": len(success_sets["irn_iso"] - common),
        "exp_only": len(success_sets["irn_exp"] - common),
        "neither": len(set(results) - success_sets["irn_iso"] - success_sets["irn_exp"]),
        "max_common_rmse_difference": max(abs(results[case]["methods"]["irn_iso"]["rmse"]
                                              - results[case]["methods"]["irn_exp"]["rmse"]) for case in common),
        "median_successful_iso_objective_decrease_percent": median(results[case]["methods"]["irn_iso"]["percent_improvement"]
                                                                   for case in success_sets["irn_iso"]),
    }
    return rows, {"status_counts": counts, "paired": paired}


def settings_rows(config):
    warm, newton, armijo, operator = (config[k] for k in ("part_i", "newton", "armijo", "operator_settings"))
    exponents = armijo["alpha_exponents"]
    if exponents != list(range(len(exponents))) or newton["exact_irn_solver"] != "projected_nullspace":
        raise ValueError("The saved Armijo ladder or direction formulation differs from the paper")

    def power(value):
        mantissa, exponent = f"{value:e}".split("e")
        if float(mantissa) != 1:
            raise ValueError(f"Expected power of ten, found {value}")
        exponent = int(exponent)
        return rf"10^{{{exponent}}}" if exponent < 0 or exponent > 9 else f"10^{exponent}"

    budgets = f"{math_mode(warm['max_descent_steps'])}, {math_mode(newton['max_iter'])}"
    coefficient = math_mode(f"c_1={power(armijo['c1'])}")
    ladder = math_mode(rf"1,2^{{-1}},\ldots,2^{{-{exponents[-1]}}}")
    guards = (operator["maximum_gram_condition"], operator["maximum_direction_norm"], warm["escape_radius"])
    bounds = ", ".join(math_mode(power(guard)) for guard in guards)
    full_step = math_mode(f"{warm['fixed_step_size']:g}")
    return [
        rf"Update budgets & {budgets} & Accepted descent and Newton updates, respectively. \\",
        rf"Armijo settings & {coefficient} & Try {ladder} in order. \\",
        rf"Newton step size & {full_step} & Full updates without a line search. \\",
        r"IRN direction solver & Projected nullspace & Solve the iso-Newton equation. \\",
        rf"Safety bounds & {bounds} & Maximum Gram condition number, IRN direction norm, and escape radius. \\",
        rf"Arithmetic & {config['device'].upper()}, {config['dtype_reproduction']} & Eligible IRN retries and subsequent updates use float64. \\",
    ]


def write_tables(output, overview, settings, expected):
    for label, name, column_spec, heading, caption, rows in (
        ("tab:mnist-overview", "mnist-overview.tex", "@{}lrrrr@{}", r"Pipeline & Converged & Median $\rho$ & Median $f$ & Median RMSE \\",
         "MNIST denoising outcomes under the original iteration budgets. Medians are computed over each pipeline's own converged cases.", overview),
        ("tab:mnist-algorithm-settings", "mnist-algorithm-settings.tex", r"@{}p{0.22\linewidth}p{0.23\linewidth}p{0.45\linewidth}@{}",
         r"Parameter & Value & Role \\", "MNIST algorithm settings used in the completed study.", settings),
    ):
        if rows != expected[label]:
            raise ValueError(f"Rendered rows differ from the pinned manuscript table {label}:\n" + "\n".join(rows))
        lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
                 rf"\begin{{tabular}}{{{column_spec}}}", r"\toprule", heading, r"\midrule", *rows,
                 r"\bottomrule", r"\end{tabular}"]
        if label == "tab:mnist-overview":
            lines.extend([r"\smallskip", r"\begin{minipage}{\linewidth}", r"\small",
                          "The successful cohorts differ across rows, so these medians are descriptive rather than paired comparisons.",
                          r"\end{minipage}"])
        (output / name).write_text("\n".join([*lines, r"\end{table}", ""]), encoding="utf-8")


def write_images(output, cases, figure_inputs, config):
    os.environ["MPLCONFIGDIR"] = str(output / ".matplotlib")
    from history import draw_residuals

    if set(cases) != set(figure_inputs):
        raise ValueError("The three figure case IDs differ from the paper reference")
    receipts = {}
    for key, case in cases.items():
        inputs = figure_inputs[key]
        if inputs["target_id"] != case["target_id"] or set(inputs["rasters"]) != set(PANEL_NAMES):
            raise ValueError(f"Unexpected case or raster names for {key}")
        directory = output / "mnist_figures" / key
        directory.mkdir(parents=True)
        for name in PANEL_NAMES:
            display = base64.b64decode(inputs["rasters"][name], validate=True)
            if len(display) != 28 * 28 or sha256(display).hexdigest() != inputs["native_sha256"][name]:
                raise ValueError(f"MNIST display raster identity differs for {key}/{name}")
            image = Image.frombytes("L", (28, 28), display)
            image.resize((560, 560), resample=Image.Resampling.NEAREST).save(directory / name)

        full_history = output / f"{key}-history-uncropped.png"
        arms = [inputs["history"][name] for name, *_ in METHODS]
        draw_residuals(arms, full_history, config["part_i"]["convergence_tolerance"], config["part_i"]["switch_residual"])
        with Image.open(full_history) as image:
            if image.size != (2034, 540):
                raise ValueError(f"Unexpected history canvas dimensions: {full_history}")
            for name, box in CROPS.items():
                image.crop(box).save(directory / name)

        for name, expected in case["panels"].items():
            path = directory / name
            with Image.open(path) as image:
                check = {
                    "generated_from": "native_display_raster" if name in PANEL_NAMES else "saved_scalar_trace",
                    "pixel_equal": sha256(image.convert("RGB").tobytes()).hexdigest() == expected["pixel_sha256"],
                    "mode_equal": image.mode == expected["mode"],
                    "size_equal": list(image.size) == expected["size"],
                    "bytes_equal": file_hash(path) == expected["file_sha256"],
                }
            receipts[f"{key}/{name}"] = check
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for regenerated results.")
    args = parser.parse_args()

    inputs = read_verified_inputs()
    reference = inputs["reference/paper.json"]
    results = inputs["data/matched-results.json"]["targets"]
    if len(results) != 30:
        raise ValueError("The October analysis requires the complete 30-target cohort")
    overview, outcomes = outcome_rows(results)
    config = inputs[CONFIG]

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_tables(output, overview, settings_rows(config), reference["table_rows"])
    panels = write_images(output, reference["cases"], inputs["data/paper-figure-inputs.json"]["cases"], config)
    valid = ("pixel_equal", "mode_equal", "size_equal")
    passed = all(all(check[name] for name in valid) for check in panels.values())
    receipt = {
        "passed": passed,
        "targets": len(results),
        "table_rows_match": ["tab:mnist-overview", "tab:mnist-algorithm-settings"],
        "matched_paper_tables": len(reference["table_rows"]),
        "verified_input_files": len(inputs),
        "regenerated": {
            "tables": len(reference["table_rows"]),
            "history_panels": sum(row["generated_from"] == "saved_scalar_trace" for row in panels.values()),
            "raster_panels": sum(row["generated_from"] == "native_display_raster" for row in panels.values()),
        },
        "byte_identical_panels": sum(row["bytes_equal"] for row in panels.values()),
        "outcomes": outcomes,
        "panels": panels,
    }
    (output / "verification.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if not passed:
        differences = [name for name, status in panels.items() if not all(status[key] for key in valid)]
        raise SystemExit(f"Panel comparison failed for {', '.join(differences)}")
    print(f"{len(results)} targets, {receipt['matched_paper_tables']} matching tables, {len(panels)} matching panels")


if __name__ == "__main__":
    main()
