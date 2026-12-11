"""Recompute one October MNIST case from verified original inputs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[3]
CONTINUATION_DATA = HERE.parent / "continued_ird" / "data"
DEFAULT_TARGET = "seed31-val-p003-i33433-d1-o2"
RUN_SPEC_SHA256 = "9f2740f4673601c46fe6efd272cae4288bddaf967e07e25dd955623510bb0008"
CONFIG_PATH = HERE / "configs" / "mnist_two_pipeline_30_target_robust_v2_iso_exp.json"
THREAD_ENVIRON = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
TENSOR_FIELDS = ("z", "x", "datum")
ARMS = {"rd_rn": ("iso", 0), "iso_exp": ("iso", 1), "exp": ("exp", 1)}
ARM_FIELDS = (
    "status", "descent_steps", "newton_steps", "newton_started",
    "final_arithmetic_dtype", "common_residual_final", "objective_final",
)


@dataclass(frozen=True)
class CaseInputs:
    target: str
    run: dict | None
    record: dict
    configuration: dict
    settings: dict
    z0: Tensor
    clean: Tensor
    datum: Tensor
    archived_switch: dict
    archived_outcome: dict | None
    public_inputs_sha256: str | None = None


def configure_runtime(cache_directory: Path | None = None) -> None:
    """Bind the October scientific source and set the recorded thread counts."""
    if cache_directory is not None:
        os.environ["MPLCONFIGDIR"] = str(cache_directory / "matplotlib")
        os.environ["XDG_CACHE_HOME"] = str(cache_directory / "cache")
    os.environ["MPLBACKEND"] = "Agg"
    for name in THREAD_ENVIRON:
        os.environ[name] = "1"
    sys.dont_write_bytecode = True
    for import_root in (RELEASE / "src", HERE / "campaign"):
        if str(import_root) not in sys.path:
            sys.path.insert(0, str(import_root))

    import torch
    from irn_sources import activate_legacy

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    activate_legacy("mnist")


def output_directory(output: Path, archive: Path | None, upstream: Path, cache: Path | None) -> Path:
    """Resolve a new output location outside the release and input trees."""
    destination = output.resolve()
    protected = [RELEASE, upstream.resolve()]
    protected.extend(path.resolve().parent for path in (archive, cache) if path is not None)
    if destination.exists() or any(destination.is_relative_to(root) for root in protected):
        raise ValueError("Choose a new output directory outside the checkout and input trees.")
    return destination


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require_digest(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        from hashlib import file_digest
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {digest}, found {actual}")


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_retained_source(snapshot: dict | None = None) -> dict:
    """Verify the frozen kernels, shared runner, and both original configurations."""
    from irn_sources import source_file

    provenance = HERE / "data" / "provenance.json"
    require_digest(provenance, read_json(HERE / "data" / "checksums.json")["data/provenance.json"])
    retained = read_json(provenance)["retained_source_sha256"]
    for name, digest in retained.items():
        path = source_file("mnist", name.removeprefix("src/")) if name.startswith("src/") else HERE / name
        archived_name = name.replace("campaign/", "campaign_helpers/", 1)
        if snapshot is not None and snapshot.get(f"runtime_sources/{archived_name}") != digest:
            raise ValueError(f"Release source pin differs from the October snapshot for {name}")
        require_digest(path, digest)
    return retained


def load_switch_manifest() -> dict:
    """Read the published checksum-pinned case IDs and historical switch identities."""
    name = "fixture_manifest.json"
    path = CONTINUATION_DATA / name
    require_digest(path, read_json(CONTINUATION_DATA / "checksums.json")[name])
    return read_json(path)


def verified_records(
    archive: Path, cache: Path, target: str, *, compare_archive: bool = False,
) -> tuple[dict, dict, dict, dict | None]:
    """Authenticate source files and read archived scalar records, before any solver call."""
    require_digest(archive / "run_spec.json", RUN_SPEC_SHA256)
    run = read_json(archive / "run_spec.json")
    spec = run["spec"]
    for name, digest in run["immutable_file_sha256"].items():
        require_digest(archive / name, digest)
    require_digest(cache, spec["cache_sha256"])
    verify_retained_source(run["snapshot_file_sha256"])

    manifest = read_json(archive / "manifest" / "summary.json")["manifest"]
    if manifest != spec["manifest"]:
        raise ValueError("The October cohort manifest differs from the recorded run.")
    cohort = {row["target_id"]: row for row in manifest["targets"]}
    if target not in cohort:
        raise ValueError(f"Target is outside the October paper cohort: {target}")

    switches = load_switch_manifest()
    if switches["source_run_fingerprint"] != run["run_fingerprint"]:
        raise ValueError("The November switch manifest refers to a different October run.")
    switch = next(row for row in switches["rows"] if row["target_id"] == target)
    saved = archive / "targets" / switch["name"]
    require_digest(saved / "checkpoint.json", switch["source_target_checkpoint_sha256"])
    checkpoint = read_json(saved / "checkpoint.json")
    if (checkpoint["target_id"], checkpoint["run_fingerprint"]) != (target, run["run_fingerprint"]):
        raise ValueError("The October checkpoint does not belong to the chosen case.")
    outcome = None
    if compare_archive:
        require_digest(saved / "summary.json", checkpoint["file_sha256"]["summary.json"])
        outcome = read_json(saved / "summary.json")
    return run, cohort[target], switch, outcome


def prepare_chart(upstream_root: Path, cache: Path, spec: dict):
    """Load the verified model and chart from the exact October snapshot."""
    import torch
    from irn_experiments.mnist.compatibility import clone_chart_diffeomorphism
    from irn_experiments.mnist.geometry import MNISTPullbackAffineSubspace
    from irn_experiments.mnist.setup import validate_geometry_cache_tensors
    from irn_experiments.mnist.upstream import (
        import_upstream, inspect_upstream_checkout, load_pretrained_diffeomorphism,
    )

    provenance = inspect_upstream_checkout(upstream_root)
    expected = spec["upstream_provenance"]
    if provenance.commit != expected["commit"] or [item.as_dict() for item in provenance.files] != expected["files"]:
        raise ValueError("The upstream scientific files differ from the October checkout.")
    require_digest(upstream_root / "models" / "mnist_28x28" / "model.pth", spec["checkpoint_sha256"])
    symbols = import_upstream(upstream_root)
    model = load_pretrained_diffeomorphism(upstream_root, symbols, device=torch.device("cpu"), dtype=torch.float32)
    model, _ = clone_chart_diffeomorphism(model)
    require_digest(cache, spec["cache_sha256"])
    state = torch.load(cache, map_location="cpu", weights_only=True)
    validate_geometry_cache_tensors(state, cache)
    shape = tuple(state["metadata"]["ambient_shape"])
    return MNISTPullbackAffineSubspace(model, state["y0"], state["B"], ambient_shape=shape)


def load_inputs(archive: Path, target: str, record: dict, switch: dict):
    import torch
    from irn_experiments.mnist.setup import fingerprint_tensor

    initial = torch.load(archive / "initial_coordinate.pt", map_location="cpu", weights_only=True)
    z0 = initial["z_initial"]
    if tuple(z0.shape) != (20,) or z0.dtype != torch.float32 or torch.count_nonzero(z0).item():
        raise ValueError("Expected the archived CPU float32 rank-20 zero start.")
    inputs = torch.load(archive / "manifest" / "tensors.pt", map_location="cpu", weights_only=True)
    clean = inputs[f"targets/{target}/clean"]
    datum = inputs[f"targets/{target}/noisy"]
    if fingerprint_tensor(clean).as_dict() != record["clean_tensor"]:
        raise ValueError("The clean target differs from the cohort manifest.")
    if fingerprint_tensor(datum).as_dict() != record["noisy_tensor"] or record["noisy_tensor"] != switch["datum"]:
        raise ValueError("The noisy datum differs from the cohort or switch manifest.")
    return z0, clean, datum


def load_case(archive: Path, cache: Path, target: str, *, compare_archive: bool = False) -> CaseInputs:
    """Select clean/noisy inputs and the initial coordinate from the verified cohort."""
    from irn_experiments.mnist.robust_irn import load_robust_v2_configuration

    run, record, switch, outcome = verified_records(archive, cache, target, compare_archive=compare_archive)
    z0, clean, datum = load_inputs(archive, target, record, switch)
    return CaseInputs(
        target=target, run=run, record=record, configuration=load_robust_v2_configuration(CONFIG_PATH),
        settings=read_json(CONFIG_PATH), z0=z0, clean=clean, datum=datum,
        archived_switch=switch, archived_outcome=outcome,
    )


def input_report(case: CaseInputs, chart) -> dict:
    """Check loaded model and chart tensor identities and return the input receipt."""
    import torch
    from irn_experiments.mnist.setup import fingerprint_tensor
    from shared3_runner import tensor_id

    reference_name = "recorded_runtime_identity.json"
    require_digest(CONTINUATION_DATA / reference_name, read_json(CONTINUATION_DATA / "checksums.json")[reference_name])
    reference = read_json(CONTINUATION_DATA / reference_name)
    model = chart.diffeomorphism
    model_identity = {name: fingerprint_tensor(value).as_dict() for name, value in model.state_dict().items()}
    if (model_identity != reference["model_state_identity"]
            or tensor_id(chart.B) != reference["B"] or tensor_id(chart.y0) != reference["y0"]):
        raise ValueError("The chart or model differs from the recorded tensor identities.")
    if case.run is None:
        from experiments.mnist.descent_refinement.public_chart import CHART_SHA256
        from experiments.mnist.descent_refinement.public_inputs import PUBLIC_INPUTS, PUBLIC_INPUTS_SHA256

        if case.public_inputs_sha256 != PUBLIC_INPUTS_SHA256:
            raise ValueError("The case was not loaded against the pinned public MNIST inputs.")
        sources = verify_retained_source()
        require_digest(PUBLIC_INPUTS, PUBLIC_INPUTS_SHA256)
        input_pins = read_json(PUBLIC_INPUTS)
        if (tensor_id(case.z0) != input_pins["initial_coordinate"]
                or tensor_id(case.clean) != case.record["clean_tensor"]
                or tensor_id(case.datum) != case.archived_switch["datum"]):
            raise ValueError("A regenerated case tensor changed after public input verification.")
        switch_manifest = load_switch_manifest()
        provenance = {
            "input_mode": "verified_public_mnist",
            "public_inputs_sha256": PUBLIC_INPUTS_SHA256,
            "chart_sha256": CHART_SHA256,
            "configuration_sha256": sources[CONFIG_PATH.relative_to(HERE).as_posix()],
            "exp_configuration_sha256": sources[CONFIG_PATH.relative_to(HERE).as_posix().replace("_iso_exp.json", "_exp.json")],
            "upstream_commit": input_pins["upstream_commit"],
            "checkpoint_sha256": next(item["sha256"] for item in switch_manifest["upstream_files"]
                                      if item["relative_path"] == "models/mnist_28x28/model.pth"),
        }
    else:
        spec = case.run["spec"]
        provenance = {
            "input_mode": "verified_october_archive",
            "archive_run_spec_sha256": RUN_SPEC_SHA256,
            "source_run_fingerprint": case.run["run_fingerprint"],
            "configuration_sha256": spec["config_iso_sha256"],
            "exp_configuration_sha256": spec["config_exp_sha256"],
            "cache_sha256": spec["cache_sha256"],
            "upstream_commit": spec["upstream_provenance"]["commit"],
            "checkpoint_sha256": spec["checkpoint_sha256"],
        }
    return {
        "target_id": case.target,
        "status": "preflight_verified",
        **provenance,
        "initial_coordinate": tensor_id(case.z0),
        "datum": tensor_id(case.datum),
        "torch": torch.__version__,
        "threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "device": str(chart.device),
        "dtype": str(chart.dtype).removeprefix("torch."),
        "settings": case.settings,
        "stages": {},
    }


def save_switch(output: Path, prefix, datum, expected: dict, report: dict, tensor_id) -> dict:
    import torch

    if not prefix.reached_switch_residual or prefix.switch_checkpoint is None:
        raise ValueError("The selected case produced no eligible fresh IRD switch.")
    tensors = {
        "z": prefix.z_final.detach().cpu().contiguous(),
        "x": prefix.x_final.detach().cpu().contiguous(),
        "datum": datum.detach().cpu().contiguous(),
    }
    identities = {name: tensor_id(tensors[name]) for name in TENSOR_FIELDS}
    matches = {name: identities[name] == expected[name] for name in TENSOR_FIELDS}
    steps_match = prefix.num_steps == expected["prefix_steps"]
    path = output / "fresh-switch.pt"
    temporary = output / "fresh-switch.tmp"
    torch.save(tensors, temporary)
    temporary.replace(path)
    receipt = {
        "schema": "irn_mnist_fresh_switch_v1",
        "status": "switch_reached",
        "target_id": report["target_id"],
        "prefix_steps": prefix.num_steps,
        "ird_remaining_steps": report["settings"]["part_i"]["max_descent_steps"] - prefix.num_steps,
        "rho": prefix.common_residual_final,
        "objective": prefix.objective_final,
        "tensors": identities,
        "file_sha256": sha256(path.read_bytes()).hexdigest(),
        "archived_comparison": {
            "prefix_steps_match": steps_match,
            "tensor_matches": matches,
            "all_match": steps_match and all(matches.values()),
        },
        **{key: report[key] for key in (
            "source_run_fingerprint", "configuration_sha256", "cache_sha256",
            "upstream_commit", "input_mode", "public_inputs_sha256", "chart_sha256",
        ) if key in report},
    }
    write_json(output / "fresh-switch.json", receipt)
    return receipt


def save_audit_result(output: Path, relative: Path, value) -> dict:
    import torch

    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)
    return {"path": relative.as_posix(), "sha256": sha256(path.read_bytes()).hexdigest()}


def comparable_arm(arm: dict) -> dict:
    record = {field: arm.get(field) for field in ARM_FIELDS}
    return {key: value if not isinstance(value, float) or math.isfinite(value) else repr(value)
            for key, value in record.items()}



def write_artifacts(output: Path, clean, datum, iso, exp, report: dict) -> dict:
    import csv
    from matplotlib import pyplot as plt

    results = {"iso": iso, "exp": exp}
    labels = {"rd_rn": "RD → RN", "iso_exp": "IRD → IRN (iso-Exp)", "exp": "IRD → IRN (Exp)"}
    panels = [("Clean", clean), ("Noisy", datum)]
    for name, (view, index) in ARMS.items():
        arm = results[view].summary["arms"][index]
        panels.append((labels[name], results[view].tensors[f"arms/{arm['name']}/x_final"]))

    figure, axes = plt.subplots(1, len(panels), figsize=(10, 2.4), layout="constrained")
    for axis, (label, tensor) in zip(axes, panels, strict=True):
        raster = tensor.detach().cpu().reshape(28, 28).numpy() * 0.3081 + 0.1307
        axis.imshow(raster, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
        axis.set_title(label)
        axis.set_axis_off()
    figure.savefig(output / "fresh-reconstructions.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for name, (view, index) in ARMS.items():
        arm = results[view].summary["arms"][index]
        points = [(row["iteration"], row.get("common_residual")) for row in arm["history"]]
        points = [(step, rho) for step, rho in points if isinstance(rho, (int, float)) and math.isfinite(rho) and rho > 0]
        if points:
            iterations, residuals = zip(*points)
            axis.semilogy(iterations, residuals, label=labels[name])
    axis.axhline(report["settings"]["part_i"]["convergence_tolerance"], color="0.5",
                 linestyle=":", linewidth=1, label="Convergence threshold")
    axis.set(xlabel="Iteration", ylabel="Common residual")
    axis.legend()
    figure.savefig(output / "fresh-residual-history.png", dpi=150)
    plt.close(figure)

    table_fields = ["pipeline", *ARM_FIELDS]
    rows = [{"pipeline": labels[name], **report["arms"][name]} for name in ARMS]
    if "arm_matches" in report:
        table_fields.append("matches_archived_fields")
        for name, row in zip(ARMS, rows, strict=True):
            row["matches_archived_fields"] = report["arm_matches"][name]
    with (output / "fresh-results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, table_fields)
        writer.writeheader()
        writer.writerows(rows)

    return {"reconstructions": "fresh-reconstructions.png", "residual_history": "fresh-residual-history.png",
            "table": "fresh-results.csv"}



def paper_figure_data(clean, datum, views: dict) -> tuple[dict, dict]:
    """Build the paper's display grids and residual traces from computed outputs."""
    import numpy as np

    methods = (
        ("rd_rn", "baseline.png", "iso", 0),
        ("irn_iso", "iso-irn.png", "iso", 1),
        ("irn_exp", "exp-irn.png", "exp", 1),
    )
    tensors = {"clean.png": clean, "noisy.png": datum}
    history = {}
    for method, panel, side, index in methods:
        view = views[side]
        arm = view["summary"]["arms"][index]
        tensors[panel] = view["tensors"][f"arms/{arm['name']}/x_final"]
        history[method] = arm

    # Apply the original paper display transform in float64 before rounding.
    grids = {}
    for name, tensor in tensors.items():
        pixels = tensor.detach().cpu().reshape(28, 28).numpy().astype(np.float64)
        grids[name] = np.rint(np.clip(pixels * 0.3081 + 0.1307, 0, 1) * 255).astype(np.uint8).tobytes()
    return grids, history


def render_fresh_panels(output: Path, clean, datum, views: dict, target: str, settings: dict) -> dict | None:
    """Render the chosen paper layout without accessing archived curves or images."""
    from PIL import Image
    from experiments.mnist.descent_refinement.history import draw_residuals

    cases = {"seed31-val-p050-i41126-d0-o3": "digit0",
             "seed31-val-p003-i33433-d1-o2": "digit1",
             "seed31-val-p024-i03517-d8-o3": "digit8"}
    key = cases.get(target)
    if key is None:
        return None
    grids, history = paper_figure_data(clean, datum, views)
    location = Path("mnist_figures") / key
    directory = output / location
    directory.mkdir(parents=True)
    for name, pixels in grids.items():
        image = Image.frombytes("L", (28, 28), pixels)
        image.resize((560, 560), resample=Image.Resampling.NEAREST).save(directory / name)

    uncropped = output / f"{key}-history-uncropped.png"
    part_i = settings["part_i"]
    draw_residuals(
        [history[method] for method in ("rd_rn", "irn_iso", "irn_exp")],
        uncropped, part_i["convergence_tolerance"], part_i["switch_residual"],
    )
    with Image.open(uncropped) as image:
        if image.size != (2034, 540):
            raise ValueError("Unexpected MNIST history canvas size.")
        image.crop((0, 40, 1017, 540)).save(directory / "full-history.png")
        image.crop((1017, 40, 2034, 540)).save(directory / "newton-refinement.png")
    return {"case": key, "directory": location.as_posix()}


def write_paper_panels(output: Path, clean, datum, views: dict, target: str, configuration: dict) -> dict | None:
    """Compare panels independently rendered from the computed case to paper hashes."""
    import base64
    import runpy

    reference = read_json(HERE / "reference" / "paper.json")["cases"]
    case_key = next((key for key, row in reference.items() if row["target_id"] == target), None)
    if case_key is None:
        return None
    grids, history = paper_figure_data(clean, datum, views)
    computed = {
        "target_id": target,
        "rasters": {name: base64.b64encode(data).decode("ascii") for name, data in grids.items()},
        "native_sha256": {name: sha256(data).hexdigest() for name, data in grids.items()},
        "history": history,
    }
    # Use the same renderer and reference comparison as the saved-output path.
    # Its saved-input checksum validation remains in its original entry point.
    replay = runpy.run_path(str(HERE / "reproduce.py"))
    panels = replay["write_images"](output, {case_key: reference[case_key]}, {case_key: computed}, configuration)
    archived = read_json(HERE / "data" / "paper-figure-inputs.json")["cases"][case_key]
    return {
        "case": case_key,
        "directory": f"mnist_figures/{case_key}",
        "native_raster_matches": {name: digest == archived["native_sha256"][name]
                                  for name, digest in computed["native_sha256"].items()},
        "panels": panels,
    }


def solve_case(
    case: CaseInputs, chart, output: Path, *, compare_archive: bool = False, audit_raw: bool = False,
) -> dict:
    """Run both prefixes and the eligible Newton branches from the verified start."""
    from shared3_runner import run_shared_target, tensor_id

    if compare_archive and case.archived_outcome is None:
        raise ValueError("Load the case with compare_archive=True for an archived outcome comparison.")
    report = input_report(case, chart)
    output = output.resolve()
    if output.is_relative_to(RELEASE):
        raise ValueError("Choose an output directory outside the checkout.")
    output.mkdir(parents=True)
    result_path = output / "result.json"
    report["status"] = "running"
    if audit_raw:
        report["raw_audit"] = {"stages": {}, "views": {}}
    write_json(result_path, report)

    def execute_stage(name, compute):
        started = perf_counter()
        print(f"Starting {name}", flush=True)
        value = compute()
        elapsed = perf_counter() - started
        report["stages"][name] = {
            "status": value.status, "accepted_steps": value.num_steps,
            "elapsed_seconds": elapsed,
        }
        if audit_raw:
            report["raw_audit"]["stages"][name] = save_audit_result(
                output, Path("raw_stages") / name / "result.pt", value,
            )
        if name == "prefix/armijo_ird":
            report["switch"] = save_switch(output, value, case.datum, case.archived_switch, report, tensor_id)
        write_json(result_path, report)
        print(f"Completed {name} ({value.status})", flush=True)
        return value

    try:
        # Recompute both warm starts and the three eligible arms (alg:mnist-matched-arms).
        iso, exp, sharing = run_shared_target(
            chart, case.datum, case.z0, target_id=case.target, configuration=case.configuration,
            stage_executor=execute_stage,
        )
        views = {name: {"summary": view.summary, "tensors": view.tensors}
                 for name, view in (("iso", iso), ("exp", exp))}
        if audit_raw:
            for name, view in views.items():
                report["raw_audit"]["views"][name] = save_audit_result(
                    output, Path("raw_views") / f"{name}.pt", view,
                )
            report["raw_audit"]["input_images"] = save_audit_result(
                output, Path("raw_views") / "input-images.pt", {"clean": case.clean, "noisy": case.datum},
            )
        fresh = {"iso": iso.summary, "exp": exp.summary}
        report["arms"] = {name: comparable_arm(fresh[view]["arms"][index])
                          for name, (view, index) in ARMS.items()}
        if compare_archive:
            report["archived_arms"] = {
                name: comparable_arm(case.archived_outcome[view]["arms"][index])
                for name, (view, index) in ARMS.items()
            }
            report["arm_matches"] = {name: report["arms"][name] == report["archived_arms"][name] for name in ARMS}
        report["sharing"] = sharing
        report["artifacts"] = write_artifacts(output, case.clean, case.datum, iso, exp, report)
        panel_root = "audit-panels" if audit_raw else "paper-panels"
        render = write_paper_panels if compare_archive else render_fresh_panels
        panels = render(output / panel_root, case.clean, case.datum, views, case.target, case.settings)
        if panels is not None:
            panels["directory"] = f"{panel_root}/{panels['directory']}"
            report["paper_panels"] = panels
            if audit_raw:
                report["raw_audit"]["paper_panels"] = panels
        exact = (report["switch"]["archived_comparison"]["all_match"]
                 and all(report.get("arm_matches", {}).values()))
        report["status"] = "completed" if exact else "completed_with_archival_differences"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        write_json(result_path, report)
        raise
    write_json(result_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--october-archive", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--chart-cache", required=True, type=Path)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--output", type=Path, help="A new directory outside the release and source inputs.")
    parser.add_argument("--preflight", action="store_true", help="Verify inputs and load the chart without a trajectory.")
    parser.add_argument("--audit-raw", action="store_true",
                        help="Retain private scientific stage records and selected-case tensors.")
    args = parser.parse_args()
    archive, upstream, cache = (path.resolve(strict=True) for path in (
        args.october_archive, args.upstream, args.chart_cache,
    ))
    if not args.preflight and args.output is None:
        parser.error("--output is required for fresh execution")
    output = None if args.output is None else output_directory(args.output, archive, upstream, cache)
    if output is not None:
        cache_root = output.parent / (output.name + "-cache")
    else:
        cache_root = None
    configure_runtime(cache_root)
    case = load_case(archive, cache, args.target, compare_archive=not args.preflight)
    chart = prepare_chart(upstream, cache, case.run["spec"])
    if args.preflight:
        report = input_report(case, chart)
        if output is not None:
            output.mkdir(parents=True)
            write_json(output / "result.json", report)
        print(json.dumps(report, indent=2))
        return

    report = solve_case(case, chart, output, compare_archive=True, audit_raw=args.audit_raw)
    print(output / "result.json", flush=True)
    if report["status"] != "completed":
        raise SystemExit("The fresh result differs from its archived comparison. See result.json.")


if __name__ == "__main__":
    main()
