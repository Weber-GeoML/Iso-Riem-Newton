#!/usr/bin/env python3
"""Time two fresh refinements sequentially from one freshly computed MNIST switch."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import signal
import sys
import time
from typing import Any
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]
RELEASE = SOURCE.parent
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from experiments.mnist.continued_ird import measure_ird as ir

SWITCH_SCHEMA = "irn_mnist_fresh_switch_v1"
RESULT_SCHEMA = "irn_mnist_fresh_timed_refinement_v1"
UPSTREAM_COMMIT = "1aea1b16f28932610761cf62adf0012aa65b3427"
PUBLIC_INPUT_MODE = "verified_public_mnist"
ARCHIVED_INPUT_MODE = "verified_october_archive"
PANEL_NAMES = {
    "continued_armijo_ird": "Continued Armijo IRD",
    "full_step_irn_iso_exp_v2": "Iso-Exp IRN",
}
SHAPES = {"z": [20], "x": [784], "datum": [1, 28, 28]}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ir.json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_events(out, rows):
    with (out / "events.jsonl").open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(ir.json_safe(row), allow_nan=False) + "\n")


def emit(out, event, **fields):
    body = {"event": event, "at_utc": utc_now(), **fields}
    append_events(out, [body])
    print(json.dumps(ir.json_safe(body), allow_nan=False), file=sys.stderr, flush=True)


def load_fresh_switch(directory, torch):
    receipt_file = directory / "fresh-switch.json"
    values_file = directory / "fresh-switch.pt"
    receipt = ir.read_json(receipt_file)
    if receipt.get("schema") != SWITCH_SCHEMA:
        raise ValueError("The switch sidecar does not use the fresh-switch schema.")
    if receipt.get("status") != "switch_reached":
        raise ValueError(f"The fresh prefix did not supply a switch: {receipt.get('status')}.")
    binary_switch = values_file.read_bytes()
    if hashlib.sha256(binary_switch).hexdigest() != receipt["file_sha256"]:
        raise ValueError("Fresh-switch file checksum changed.")
    tensors = torch.load(io.BytesIO(binary_switch), map_location="cpu", weights_only=True)
    if not isinstance(tensors, dict) or set(tensors) != set(SHAPES):
        raise ValueError("The fresh switch must contain exactly z, x and datum.")
    for key, shape in SHAPES.items():
        tensor = tensors[key]
        if (
            not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32
            or list(tensor.shape) != shape or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError(f"The switch tensor {key} is not finite float32 with shape {shape}.")
    identity = {key: ir.tensor_identity(tensor, torch) for key, tensor in tensors.items()}
    if identity != receipt["tensors"]:
        raise ValueError("Fresh-switch tensor identities differ from the sidecar.")
    for name in ("rho", "objective"):
        if not math.isfinite(receipt[name]) or receipt[name] < 0:
            raise ValueError(f"The fresh-switch {name} is invalid.")
    steps = receipt["prefix_steps"]
    if type(steps) is not int or not 0 <= steps <= 100 or receipt["ird_remaining_steps"] != 100 - steps:
        raise ValueError("Fresh prefix and continuation do not share the total 100-update budget.")
    if receipt["rho"] >= 0.3:
        raise ValueError("The fresh switch does not meet the strict 0.3 residual threshold.")

    mode = receipt.get("input_mode", ARCHIVED_INPUT_MODE)
    if mode == PUBLIC_INPUT_MODE:
        from experiments.mnist.descent_refinement.fresh import load_switch_manifest
        from experiments.mnist.descent_refinement.public_chart import CHART_SHA256
        from experiments.mnist.descent_refinement.public_inputs import PUBLIC_INPUTS, PUBLIC_INPUTS_SHA256

        if ir.file_sha256(PUBLIC_INPUTS) != PUBLIC_INPUTS_SHA256:
            raise ValueError("The bundled public MNIST input manifest differs from its pinned identity.")
        manifest = load_switch_manifest()
        expected = {
            "configuration_sha256": manifest["configuration_sha256"],
            "chart_sha256": CHART_SHA256,
            "public_inputs_sha256": PUBLIC_INPUTS_SHA256,
        }
    elif mode == ARCHIVED_INPUT_MODE:
        manifest = ir.read_json(ir.DATA / "fixture_manifest.json")
        expected = {key: manifest[key] for key in ("source_run_fingerprint", "configuration_sha256", "cache_sha256")}
    else:
        raise ValueError(f"Unsupported fresh-switch input mode: {mode!r}.")
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"The fresh switch and verified input provenance differ on {key}.")
    if receipt.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError("The fresh switch did not use the pinned upstream revision.")
    row = next((row for row in manifest["rows"] if row["target_id"] == receipt["target_id"]), None)
    if row is None:
        raise ValueError("The fresh switch target is outside the recorded October cohort.")
    matches = {key: identity[key] == row[key] for key in SHAPES}
    if not matches["datum"]:
        raise ValueError("The fresh switch datum differs from the archived datum for this target.")
    archived_check = {
        "prefix_steps_match": steps == row["prefix_steps"],
        "tensor_matches": matches,
        "all_match": steps == row["prefix_steps"] and all(matches.values()),
        "archived_prefix_steps": row["prefix_steps"],
        "archived_tensors": {key: row[key] for key in SHAPES},
        "archived_initial_rho": row["saved_rho"],
        "archived_initial_objective": row["saved_F"],
    }
    return receipt, tensors, archived_check, row["ordinal"]


def measure_newton(chart, inputs, receipt, config, cap, trace, torch):
    """Observe accepted native and coherent64 states without editing the Newton kernel."""
    from irn_experiments.mnist import geometry, newton

    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("A real-time timer is already active.")
    z, x, datum = (inputs[key] for key in ("z", "x", "datum"))
    identity = {key: ir.tensor_identity(value, torch) for key, value in inputs.items()}
    states = [{
        "kind": "fresh_switch", "elapsed_seconds": 0.0, "accepted_updates": 0,
        "rho": receipt["rho"], "objective": receipt["objective"], "dtype": str(z.dtype),
    }]
    vectors = [(z.clone(), x.clone())]
    calls, counters = [], []
    started = 0.0
    accepted = 0
    initial_observed = False
    heartbeat = 0.0

    def elapsed():
        return time.perf_counter() - started

    def add_state(state, kind):
        timestamp = elapsed()
        rho, objective = state.common_residual, state.objective
        row = {
            "kind": kind, "elapsed_seconds": timestamp, "accepted_updates": accepted,
            "rho": rho, "objective": objective, "dtype": str(state.z.dtype),
        }
        vectors.append((state.z.detach().clone(), state.quantities.x.detach().clone()))
        states.append(row)
        trace("state_available", row)

    original_evaluate = newton._evaluate_state

    def evaluate(*args, **kwargs):
        nonlocal initial_observed
        state = original_evaluate(*args, **kwargs)
        if not initial_observed:
            initial_observed = True
            add_state(state, "initial_evaluated")
        return state

    original_trial = newton._record_trial

    def observe_trial(iteration, state, direction, update, trial, **kwargs):
        nonlocal accepted
        row = original_trial(iteration, state, direction, update, trial, **kwargs)
        if row.event in {"step_taken", "residual_tolerance"}:
            accepted += 1
            add_state(trial, "accepted_irn")
        return row

    original_without_trial = newton._record_without_trial

    def observe_without_trial(iteration, state, **kwargs):
        row = original_without_trial(iteration, state, **kwargs)
        if row.event == "residual_tolerance":
            add_state(state, "converged_reevaluation")
        return row

    original_counter = newton._CostCounter

    def observe_counter(*args, **kwargs):
        counter = original_counter(*args, **kwargs)
        counters.append(counter)
        return counter

    original_direction = newton._direction_attempt

    def observe_direction(method, model, datum, state, **kwargs):
        entry = {"kind": "newton_direction", "started_seconds": elapsed(), "dtype": str(state.z.dtype)}
        calls.append(entry)
        try:
            value = original_direction(method, model, datum, state, **kwargs)
            entry["status"] = value.status
            return value
        except BaseException as exc:
            entry["status"] = type(exc).__name__
            raise
        finally:
            entry["ended_seconds"] = elapsed()

    original_length = geometry.MNISTPullbackAffineSubspace.discrete_ray_length

    def observe_length(model, *args, **kwargs):
        nonlocal heartbeat
        entry = {"kind": "L50", "started_seconds": elapsed(), "dtype": str(model.dtype)}
        calls.append(entry)
        try:
            length = original_length(model, *args, **kwargs)
            entry.update(status="returned", length=float(length))
            return length
        except BaseException as exc:
            entry["status"] = type(exc).__name__
            raise
        finally:
            entry["ended_seconds"] = elapsed()
            if entry["ended_seconds"] - heartbeat >= 60:
                heartbeat = entry["ended_seconds"]
                trace("arm_heartbeat", {"elapsed_seconds": heartbeat, "accepted_updates": accepted})

    def deadline(_signum, _frame):
        raise ir.WallBudgetExpired()

    result = None
    handler = signal.getsignal(signal.SIGALRM)
    with ExitStack() as stack:
        for name, callback in (
            ("_evaluate_state", evaluate), ("_record_trial", observe_trial),
            ("_record_without_trial", observe_without_trial), ("_CostCounter", observe_counter),
            ("_direction_attempt", observe_direction),
        ):
            stack.enter_context(patch.object(newton, name, callback))
        stack.enter_context(patch.object(geometry.MNISTPullbackAffineSubspace, "discrete_ray_length", observe_length))

        signal.signal(signal.SIGALRM, deadline)
        cpu_start = time.process_time()
        started = time.perf_counter()
        try:
            signal.setitimer(signal.ITIMER_REAL, cap)
            result = newton.run_irn_exact(
                chart, datum, z, newton_settings=config["newton_settings"],
                operator_settings=config["operator_settings"], iso_exp_settings=config["iso_exp_settings"],
                irn_solver_mode=config["irn_solver_mode"], irn_update_map="iso_exp",
                escape_radius=config["part_i_settings"].escape_radius,
            )
            status = result.status
        except ir.WallBudgetExpired:
            status = "wall_budget_censored"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, handler)
            duration = elapsed()
            cpu_seconds = time.process_time() - cpu_start

    if identity != {key: ir.tensor_identity(value, torch) for key, value in inputs.items()}:
        raise RuntimeError("Newton mutated one of the fresh-switch inputs.")
    if len(states) != len(vectors) or (result is not None and result.num_steps != accepted):
        raise RuntimeError("Newton accepted-state observations do not match the kernel.")
    for row, (coordinate, point) in zip(states, vectors, strict=True):
        row["coordinate_identity"] = ir.tensor_identity(coordinate, torch)
        row["point_identity"] = ir.tensor_identity(point, torch)
    available = [state for state in states if state["elapsed_seconds"] <= cap]
    tolerance = config["newton_settings"].common_residual_tolerance
    hits = [state for state in available if state["rho"] <= tolerance]
    precision_events = (
        list(result.precision_events) if result is not None
        else [event for counter in counters for event in counter._precision_events]
    )
    return {
        "native_input_identity": identity, "kernel_status": status,
        "kernel_message": None if result is None else result.message,
        "wall_budget_seconds": cap, "iteration_budget": config["newton_settings"].max_iter,
        "actual_wall_seconds": duration, "actual_process_cpu_seconds": cpu_seconds,
        "deadline_response_overrun_seconds": max(0.0, duration - cap),
        "success_within_budget": bool(hits), "time_to_threshold_seconds": hits[0]["elapsed_seconds"] if hits else None,
        "returned_success_within_budget": status == "residual_tolerance" and duration <= cap,
        "available_final": available[-1], "states": states, "instrumented_calls": calls,
        "precision_events": precision_events,
        "suffix_costs": None if result is None else asdict(result.suffix_costs),
    }


def write_table(out, records):
    columns = [
        "method", "elapsed_seconds", "available_updates", "available_final_rho", "status",
        "time_to_threshold_seconds", "returned_success_within_budget",
    ]
    with (out / "pair-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(columns)
        for name, result in records.items():
            last = result["available_final"]
            table.writerow([
                PANEL_NAMES[name], result["actual_wall_seconds"], last["accepted_updates"], last["rho"],
                result["kernel_status"], result["time_to_threshold_seconds"], result["returned_success_within_budget"],
            ])


def plot_records(out, records, tolerance, cap):
    os.environ.setdefault("MPLCONFIGDIR", str(out / "matplotlib-cache"))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.5, 4.4))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for name, result in records.items():
        observed = [state for state in result["states"] if state["elapsed_seconds"] <= cap]
        times = [state["elapsed_seconds"] for state in observed]
        floor = tolerance / 1000
        values = [max(state["rho"], floor) for state in observed]
        if result["actual_wall_seconds"] < cap:
            timed_end = result["actual_wall_seconds"]
        else:
            timed_end = cap
        times.append(max(times[-1], timed_end))
        values.append(values[-1])
        ax.step(times, values, where="post", marker=".", label=PANEL_NAMES[name])
    ax.axhline(tolerance, color="0.35", ls=":", label="Tolerance")
    ax.set(xlabel="Seconds from fresh switch", ylabel="Projected-gradient residual",
           yscale="log", xlim=(0, cap), title="Fresh matched-start refinement")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pair-residuals.png", dpi=150)


@dataclass(frozen=True)
class TimingInputs:
    chart: Any
    switch_directory: Path
    upstream_root: Path
    chart_cache: Path | None
    receipt: dict
    tensors: dict
    archived_comparison: dict
    ordinal: int
    config: dict
    runtime: dict


def prepare_timing(switch_directory, upstream_root, chart_cache=None, *, target_id=None):
    """Verify the fresh switch and load its pinned chart outside both clocks."""
    switch_directory = Path(switch_directory).expanduser().resolve()
    upstream_root = Path(upstream_root).expanduser().resolve()
    if chart_cache is not None:
        chart_cache = Path(chart_cache).expanduser().resolve()

    torch = ir.configure_cpu_runtime()
    from irn_sources import source_file
    from irn_experiments.mnist import descent, geometry, newton
    from irn_experiments.mnist.upstream import inspect_upstream_checkout

    receipt, tensors, archive, ordinal = load_fresh_switch(switch_directory, torch)
    if target_id is not None and receipt["target_id"] != target_id:
        raise ValueError("The fresh switch does not belong to the selected target.")
    config = ir.continuation_settings()
    if config["irn_update_map"] != "iso_exp" or config["newton_settings"].max_iter != 20:
        raise ValueError("The verified timing configuration must use Iso-Exp IRN and the 20-update cap.")
    if receipt.get("input_mode") == PUBLIC_INPUT_MODE:
        from experiments.mnist.descent_refinement.public_chart import prepare_public_chart

        if chart_cache is not None:
            raise ValueError("A public fresh switch uses the bundled chart. Omit the private chart cache.")
        chart = prepare_public_chart(upstream_root)
        chart_provenance = {key: receipt[key] for key in ("chart_sha256", "public_inputs_sha256")}
    else:
        if chart_cache is None:
            raise ValueError("The archived-input route requires its exact rank-20 chart cache.")
        upstream = inspect_upstream_checkout(upstream_root)
        if upstream.commit != UPSTREAM_COMMIT:
            raise ValueError("The supplied upstream checkout is not the pinned revision.")
        chart = ir.load_chart(upstream_root, chart_cache, torch)
        chart_provenance = {"cache_sha256": receipt["cache_sha256"]}
    with torch.no_grad():
        evaluated = chart.x(tensors["z"])
    if ir.tensor_identity(evaluated, torch) != receipt["tensors"]["x"]:
        raise ValueError("The supplied chart does not reproduce the freshly accepted point.")

    module_hashes = {"measure_ird": ir.file_sha256(Path(ir.__file__))}
    for module in (descent, geometry, newton):
        relative = module.__name__.replace(".", "/") + ".py"
        physical = Path(source_file("mnist", relative)).resolve()
        if physical != Path(module.__file__).resolve():
            raise RuntimeError(f"The active {module.__name__} is outside the relocated MNIST source.")
        module_hashes[module.__name__] = ir.file_sha256(physical)
    runtime = {
        "python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
        "device": "cpu", "threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "upstream_commit": UPSTREAM_COMMIT, **chart_provenance,
        "configuration_sha256": receipt["configuration_sha256"], "module_sha256": module_hashes,
    }
    return TimingInputs(
        chart, switch_directory, upstream_root, chart_cache, receipt, tensors,
        archive, ordinal, config, runtime,
    )


def _measure_pair(prepared, out, report, cap):
    import torch

    receipt = prepared.receipt
    tensors = prepared.tensors
    config = prepared.config
    chart = prepared.chart
    ordinal = prepared.ordinal
    order = list(PANEL_NAMES)
    if ordinal % 2:
        order.reverse()
    branch_inputs = {
        arm: {key: value.detach().clone() for key, value in tensors.items()}
        for arm in order
    }
    report.update(
        status="running", target_id=receipt["target_id"], case_ordinal=ordinal,
        prefix_steps=receipt["prefix_steps"], prefix_switch=receipt["tensors"],
        prefix_receipt_sha256=ir.file_sha256(prepared.switch_directory / "fresh-switch.json"),
        prefix_tensor_file_sha256=receipt["file_sha256"], checkpoint_comparison=prepared.archived_comparison,
        order=order, timed_methods={}, clock_policy=(
            "Each arm starts its own wall clock from an independent clone of the same fresh switch. "
            "Chart loading, fresh-prefix computation and plotting are excluded. Instruments are included."
        ),
        runtime=prepared.runtime,
    )
    if receipt.get("input_mode") == PUBLIC_INPUT_MODE:
        report["input_mode"] = PUBLIC_INPUT_MODE
    write_json(out / "result.json", report)

    tolerance = config["newton_settings"].common_residual_tolerance
    protocol = ir.read_json(ir.DATA / "protocol.json")
    cutoffs = sorted({seconds for seconds in protocol["equal_time_seconds"] if seconds <= cap} | {cap})
    records = {}
    for arm in order:
        values = branch_inputs[arm]
        if {key: ir.tensor_identity(value, torch) for key, value in values.items()} != receipt["tensors"]:
            raise RuntimeError(f"Branch {arm} did not start from the fresh switch.")

        observations = []

        def trace(event, fields):
            row = {"event": event, "at_utc": utc_now(), "method": arm, **fields}
            observations.append(row)
            if event == "arm_heartbeat":
                print(json.dumps(ir.json_safe(row), allow_nan=False), file=sys.stderr, flush=True)

        emit(out, "arm_started", method=arm, elapsed_seconds=0.0, wall_budget_seconds=cap)
        try:
            if arm == "continued_armijo_ird":
                record = ir.measure_continuation(
                    chart, values["z"], values["x"], values["datum"], receipt["target_id"],
                    steps=receipt["ird_remaining_steps"], wall_seconds=cap, initial_rho=receipt["rho"],
                    initial_objective=receipt["objective"], initial_kind="fresh_switch", trace=trace,
                    capture_state_identity=True,
                )
            else:
                record = measure_newton(chart, values, receipt, config, cap, trace, torch)
        finally:
            append_events(out, observations)

        if record["native_input_identity"] != receipt["tensors"]:
            raise RuntimeError(f"Branch {arm} recorded different switch identities.")
        record.update(arm=arm, target_id=receipt["target_id"], scope="fresh matched-start refinement")
        record["equal_time"] = [
            {"cutoff_seconds": cutoff, **next(
                state for state in reversed(record["states"]) if state["elapsed_seconds"] <= cutoff
            )} for cutoff in cutoffs
        ]
        path = f"{arm}.json"
        write_json(out / path, record)
        records[arm] = record
        report["timed_methods"][arm] = {
            "file": path, "kernel_status": record["kernel_status"],
            "actual_wall_seconds": record["actual_wall_seconds"], "available_final": record["available_final"],
            "success_within_budget": record["success_within_budget"],
            "returned_success_within_budget": record["returned_success_within_budget"],
            "time_to_threshold_seconds": record["time_to_threshold_seconds"],
        }
        emit(out, "arm_completed", method=arm, **report["timed_methods"][arm])
        write_json(out / "result.json", report)

    write_table(out, records)
    report["table"] = "pair-summary.csv"
    try:
        plot_records(out, records, tolerance, cap)
    except Exception as exc:
        report["plot_status"] = f"unavailable: {type(exc).__name__}: {exc}"
    else:
        report["plot"] = "pair-residuals.png"
        report["plot_status"] = "complete"
    report["status"] = "complete"


def _run_with_receipt(output, deadline_seconds, prepare, protected_paths):
    if not 0 < deadline_seconds <= 1200:
        raise ValueError("The timing window must be positive and at most 1200 seconds per method.")
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(RELEASE) or any(
        output.is_relative_to(path) for path in protected_paths if path is not None
    ):
        raise ValueError("Use a new output directory outside the release candidate and all input locations.")
    output.mkdir(exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib-cache"))
    report = {
        "schema": RESULT_SCHEMA, "status": "validating", "started_utc": utc_now(),
        "scope": "fresh matched-start refinement; independent of the archived November timings",
        "wall_budget_seconds_per_arm": deadline_seconds,
        "measurement_window": "full" if deadline_seconds == 1200 else "smoke",
        "timed_methods": {},
    }
    write_json(output / "result.json", report)
    try:
        _measure_pair(prepare(), output, report, deadline_seconds)
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by the operator.")
    except Exception as exc:
        stage = "blocked" if report["status"] == "validating" else "failed"
        report.update(status=stage, error=f"{type(exc).__name__}: {exc}")
    report["finished_utc"] = utc_now()
    write_json(output / "result.json", report)
    return report


def measure_timing(prepared, output, *, deadline_seconds=1200):
    """Run the timed pair with previously verified fresh switch inputs."""
    return _run_with_receipt(
        output, deadline_seconds, lambda: prepared,
        (prepared.switch_directory, prepared.upstream_root, prepared.chart_cache),
    )


def run_timing(switch_directory, upstream_root, chart_cache=None, output=None, *, target_id=None, deadline_seconds=1200):
    """Verify the inputs, time both refinements, and return the saved report."""
    if output is None:
        raise ValueError("Choose a new verification directory for the timing outputs.")
    switch_directory = Path(switch_directory).expanduser().resolve()
    upstream_root = Path(upstream_root).expanduser().resolve()
    if chart_cache is not None:
        chart_cache = Path(chart_cache).expanduser().resolve()
    paths = (switch_directory, upstream_root, chart_cache)
    return _run_with_receipt(
        output, deadline_seconds, lambda: prepare_timing(*paths, target_id=target_id), paths,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switch-directory", required=True, type=Path, help="Fresh pipeline output directory.")
    parser.add_argument("--upstream", required=True, type=Path, help="Pinned upstream checkout supplied by the reader.")
    parser.add_argument("--chart-cache", type=Path, help="Exact rank-20 chart cache for archived inputs only.")
    parser.add_argument("--output", required=True, type=Path, help="New verification directory outside the candidate.")
    parser.add_argument("--deadline-seconds", type=float, default=1200, help="1200 seconds per method. A shorter window is a smoke check.")
    parser.add_argument("--target", help="Optional check against the selected case ID.")
    args = parser.parse_args()
    try:
        report = run_timing(
            args.switch_directory, args.upstream, args.chart_cache, args.output,
            target_id=args.target, deadline_seconds=args.deadline_seconds,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(ir.json_safe(report), allow_nan=False), flush=True)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
