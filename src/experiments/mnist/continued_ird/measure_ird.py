#!/usr/bin/env python3
"""Measure one continued-IRD case from a separately supplied saved switch."""

from contextlib import ExitStack
from dataclasses import fields
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import sys
import time
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SOURCE = HERE.parents[2]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))


class WallBudgetExpired(BaseException):
    pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_identity(value, torch):
    value = value.detach().cpu().contiguous()
    raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {"dtype": str(value.dtype).removeprefix("torch."), "shape": list(value.shape),
            "sha256": hashlib.sha256(raw).hexdigest()}


def saved_case(target_id):
    manifest = read_json(DATA / "fixture_manifest.json")
    return next((row for row in manifest["rows"] if row["target_id"] == target_id), None)


def configure_cpu_runtime():
    """Activate the relocated MNIST modules with the recorded CPU thread counts."""
    from irn_sources import activate_legacy

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    sys.dont_write_bytecode = True
    import torch

    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    activate_legacy("mnist")
    return torch


def continuation_settings():
    from irn_experiments.mnist.robust_irn import load_robust_v2_configuration

    config = DATA / "solver_configuration.json"
    expected = read_json(DATA / "fixture_manifest.json")["configuration_sha256"]
    if file_sha256(config) != expected:
        raise ValueError("The frozen continuation configuration changed.")
    return load_robust_v2_configuration(config)


def load_chart(upstream, cache, torch):
    from irn_experiments.mnist.compatibility import clone_chart_diffeomorphism
    from irn_experiments.mnist.geometry import MNISTPullbackAffineSubspace
    from irn_experiments.mnist.upstream import import_upstream, load_pretrained_diffeomorphism

    expected = read_json(DATA / "fixture_manifest.json")
    for artifact in expected["upstream_files"]:
        path = upstream / artifact["relative_path"]
        if file_sha256(path) != artifact["sha256"]:
            raise ValueError(f"Unexpected upstream file: {artifact['relative_path']}")
    if file_sha256(cache) != expected["cache_sha256"]:
        raise ValueError("The rank-20 cache differs from the recorded cache.")
    symbols = import_upstream(upstream)
    model = load_pretrained_diffeomorphism(
        upstream, symbols, device=torch.device("cpu"), dtype=torch.float32,
    )
    model, _ = clone_chart_diffeomorphism(model)
    tensors = torch.load(cache, map_location="cpu", weights_only=True)
    chart = MNISTPullbackAffineSubspace(model, tensors["y0"], tensors["B"], ambient_shape=(1, 28, 28))
    runtime = read_json(DATA / "recorded_runtime_identity.json")
    if (tensor_identity(chart.B, torch) != runtime["B"]
            or tensor_identity(chart.y0, torch) != runtime["y0"]
            or {key: tensor_identity(value, torch) for key, value in model.state_dict().items()}
            != runtime["model_state_identity"]):
        raise ValueError("The loaded chart differs from the recorded frame or model state.")
    return chart


def measure_case(chart, z, x, datum, target_id, *, wall_seconds, max_updates=None, trace=None):
    """Apply native float32 Armijo IRD to one verified switch, timing only the public continuation."""
    import torch
    row = saved_case(target_id)
    if row is None:
        raise ValueError(f"Cannot find target {target_id}")
    protocol = read_json(DATA / "protocol.json")
    if not 0 < wall_seconds <= protocol["wall_cap_seconds_per_arm"]:
        raise ValueError("The one-case timing window must be positive and at most 1200 seconds.")
    steps = row["ird_remaining_steps"] if max_updates is None else max_updates
    if not 1 <= steps <= row["ird_remaining_steps"]:
        raise ValueError("Update budget must fit the saved continuation budget.")
    for key, tensor in (("z", z), ("x", x), ("datum", datum)):
        if tensor.device.type != "cpu" or tensor_identity(tensor, torch) != row[key]:
            raise ValueError(f"The supplied {key} differs from the recorded CPU input.")
    result = measure_continuation(
        chart, z, x, datum, target_id, wall_seconds=wall_seconds, steps=steps,
        initial_rho=row["saved_rho"], initial_objective=row["saved_F"],
        initial_kind="saved_initial", trace=trace,
    )
    result["native_input_identity"].pop("x")
    result.pop("returned_success_within_budget")
    return result


def measure_continuation(
    chart, z, x, datum, target_id, *, wall_seconds, steps, initial_rho,
    initial_objective, initial_kind, trace=None, capture_state_identity=False,
):
    """Observe native Armijo IRD from a validated saved or fresh switch."""
    import torch
    from irn_experiments.mnist import descent, geometry

    protocol = read_json(DATA / "protocol.json")
    if not 0 < wall_seconds <= protocol["wall_cap_seconds_per_arm"]:
        raise ValueError("The timing window must be positive and at most 1200 seconds.")
    if type(steps) is not int or not 0 <= steps <= 100:
        raise ValueError("The remaining descent budget must be between 0 and 100.")
    for value in (initial_rho, initial_objective):
        if not math.isfinite(value) or value < 0:
            raise ValueError("The starting residual and objective must be finite and nonnegative.")
    if (torch.get_num_threads(), torch.get_num_interop_threads()) != (
        protocol["threads"], protocol["interop_threads"]
    ):
        raise ValueError("This continuation uses one intra-op and one inter-op Torch thread.")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise ValueError("A real-time timer is already active.")

    config = continuation_settings()
    rho_tolerance = protocol["threshold_rho"]
    states = [{"kind": initial_kind, "elapsed_seconds": 0.0, "accepted_updates": 0,
               "rho": initial_rho, "objective": initial_objective, "dtype": str(z.dtype)}]
    if capture_state_identity:
        states[0]["_state_tensors"] = (z.detach().clone(), x.detach().clone())
    counters = []
    trials = []
    lengths = []
    terminal = []
    last_trial = None
    initial_observed = False
    accepted = 0
    started = 0.0
    last_heartbeat = 0.0

    def elapsed():
        return time.perf_counter() - started

    def emit(event, **values):
        if trace is not None:
            trace(event, values)

    def accept(coordinate, quantities, kind):
        rho = descent._norm(quantities.U @ quantities.xi)
        objective = descent._objective_from_residual(quantities.residual)
        if not math.isfinite(rho) or not math.isfinite(objective) or not bool(torch.isfinite(coordinate).all()):
            return
        state = {"kind": kind, "elapsed_seconds": elapsed(), "accepted_updates": accepted,
                 "rho": rho, "objective": objective, "dtype": str(coordinate.dtype)}
        if capture_state_identity:
            snapshots = (coordinate.detach().clone(), quantities.x.detach().clone())
            states.append({**state, "_state_tensors": snapshots})
        else:
            states.append(state)
        emit("state_available", **state)

    original_projection = descent.projected_quantities

    def projected(*args, **kwargs):
        nonlocal last_trial, initial_observed
        try:
            quantities = original_projection(*args, **kwargs)
        except BaseException as error:
            if trials:
                trials[-1]["validation_error"] = f"{type(error).__name__}: {error}"
            raise
        coordinate = args[1] if len(args) > 1 else kwargs["z"]
        last_trial = coordinate, quantities
        if not initial_observed:
            initial_observed = True
            accept(coordinate, quantities, "initial_evaluated")
        return quantities

    original_iteration = descent.DescentIteration

    def observe_iteration(*args, **kwargs):
        nonlocal accepted
        record = original_iteration(*args, **kwargs)
        if record.attempted_alphas:
            attempts = trials[-len(record.attempted_alphas):]
            for trial, alpha in zip(attempts, record.attempted_alphas):
                trial.update(iteration=record.iteration, alpha=alpha,
                             armijo_bound=record.objective + descent.ARMIJO_C1 * alpha * record.directional_derivative,
                             accepted=record.accepted_alpha is not None and trial is attempts[-1])
        if record.event == "step_taken":
            accepted += 1
            coordinate, quantities = last_trial
            accept(coordinate, quantities, "accepted_ird")
        elif record.event != "residual_tolerance":
            terminal.append(record.event)
        return record

    original_iso_exp = descent._iso_exp_from_projected_state

    def observe_map(*args, **kwargs):
        trial = {"started_seconds": elapsed(), "status": "in_progress", "accepted": False}
        trials.append(trial)
        try:
            result = original_iso_exp(*args, **kwargs)
            trial.update(status="map_returned", lambda_estimate=result.lambda_estimate)
            return result
        except BaseException as error:
            trial.update(status=type(error).__name__, error=str(error))
            raise
        finally:
            trial["ended_seconds"] = elapsed()

    original_objective = descent._objective_from_point

    def observe_objective(*args, **kwargs):
        objective = original_objective(*args, **kwargs)
        if trials:
            trials[-1]["objective"] = objective
        return objective

    original_length = geometry.MNISTPullbackAffineSubspace.discrete_ray_length

    def observe_length(model, *args, **kwargs):
        nonlocal last_heartbeat
        entry = {"started_seconds": elapsed(), "dtype": str(model.dtype),
                 "scale": float(args[2] if len(args) > 2 else kwargs["scale"]),
                 "num_intervals": kwargs.get("num_intervals", 50), "status": "in_progress"}
        lengths.append(entry)
        try:
            result = original_length(model, *args, **kwargs)
            entry.update(status="returned", length=float(result))
            return result
        except BaseException as error:
            entry.update(status=type(error).__name__, error=str(error))
            raise
        finally:
            entry["ended_seconds"] = elapsed()
            if elapsed() - last_heartbeat >= 60:
                last_heartbeat = elapsed()
                emit("arm_heartbeat", elapsed_seconds=last_heartbeat, accepted_updates=accepted,
                     length_calls=len(lengths), line_trials=len(trials))

    original_counter = descent._CostCounter

    def observe_counter(*args, **kwargs):
        value = original_counter(*args, **kwargs)
        counters.append(value)
        return value

    def alarm(_signum, _frame):
        raise WallBudgetExpired()

    before = {key: tensor_identity(tensor, torch) for key, tensor in (("z", z), ("x", x), ("datum", datum))}
    previous_handler = signal.getsignal(signal.SIGALRM)
    result = None
    with ExitStack() as stack:
        for name, replacement in (
            ("projected_quantities", projected), ("DescentIteration", observe_iteration),
            ("_iso_exp_from_projected_state", observe_map), ("_objective_from_point", observe_objective),
            ("_CostCounter", observe_counter),
        ):
            stack.enter_context(patch.object(descent, name, replacement))
        stack.enter_context(patch.object(geometry.MNISTPullbackAffineSubspace, "discrete_ray_length", observe_length))
        started = time.perf_counter()
        process_start = time.process_time()
        signal.signal(signal.SIGALRM, alarm)
        try:
            # Time Armijo IRD from the saved switch (eq:mnist-armijo, app:mnist-settings).
            signal.setitimer(signal.ITIMER_REAL, wall_seconds)
            result = descent.run_descent_continuation(
                chart, datum, z, descent.ARMIJO_IRD, residual_tolerance=rho_tolerance, max_steps=steps,
                iso_exp_settings=config["iso_exp_settings"], operator_settings=config["operator_settings"],
            )
            status = result.status
        except WallBudgetExpired:
            status = "wall_budget_censored"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            duration = elapsed()
            process_seconds = time.process_time() - process_start

    if capture_state_identity:
        for state in states:
            coordinate, point = state.pop("_state_tensors")
            state["coordinate_identity"] = tensor_identity(coordinate, torch)
            state["point_identity"] = tensor_identity(point, torch)

    # Count only states available by the cutoff (app:mnist-settings, Matched-start timing).
    eligible = [state for state in states if state["elapsed_seconds"] <= wall_seconds]
    hits = [state for state in eligible if state["rho"] <= rho_tolerance]
    if before != {key: tensor_identity(tensor, torch) for key, tensor in (("z", z), ("x", x), ("datum", datum))}:
        raise RuntimeError("The continuation mutated a caller input.")
    return {
        "scope": "new independent one-case measurement",
        "target_id": target_id, "native_input_identity": before, "kernel_status": status,
        "kernel_message": None if result is None else result.message,
        "wall_budget_seconds": wall_seconds, "iteration_budget": steps,
        "actual_wall_seconds": duration, "actual_process_cpu_seconds": process_seconds,
        "deadline_response_overrun_seconds": max(0.0, duration - wall_seconds),
        "success_within_budget": bool(hits), "time_to_threshold_seconds": hits[0]["elapsed_seconds"] if hits else None,
        "returned_success_within_budget": status == "residual_tolerance" and duration <= wall_seconds,
        "available_final": eligible[-1], "states": states, "line_search_trials": trials,
        "L50_evaluations": lengths, "terminal_records": terminal,
        "counter_records": [{field.name: getattr(counter, field.name)
                             for field in fields(counter) if not field.name.startswith("_")}
                            for counter in counters],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="Target ID from data/fixture_manifest.json.")
    parser.add_argument("--inputs", required=True, type=Path, help="Private November inputs.pt.")
    parser.add_argument("--upstream", required=True, type=Path, help="Pinned Iso-Riem-Opt checkout.")
    parser.add_argument("--cache", required=True, type=Path, help="Exact recorded rank-20 chart cache.")
    parser.add_argument("--wall-seconds", required=True, type=float, help="Maximum 1200; use a smaller value for a smoke test.")
    parser.add_argument("--max-updates", type=int, help="Optional smaller update cap for a smoke test.")
    args = parser.parse_args()
    row = saved_case(args.target)
    if row is None:
        parser.error(f"unknown target: {args.target}")
    if not 0 < args.wall_seconds <= 1200 or (
        args.max_updates is not None and not 1 <= args.max_updates <= row["ird_remaining_steps"]
    ):
        parser.error("the wall or update cap falls outside this saved continuation's budget")
    torch = configure_cpu_runtime()
    from irn_experiments.mnist import descent, geometry, operators

    chart = load_chart(args.upstream.resolve(), args.cache.resolve(), torch)
    expected = read_json(DATA / "fixture_manifest.json")
    if file_sha256(args.inputs) != expected["inputs_sha256"]:
        parser.error("the private tensor bundle must be the recorded November inputs.pt")
    inputs = torch.load(args.inputs, map_location="cpu", weights_only=True)
    z, x, datum = (inputs[f"{row['name']}/{key}"] for key in ("z", "x", "datum"))
    for key, tensor in (("z", z), ("x", x), ("datum", datum)):
        if tensor_identity(tensor, torch) != row[key]:
            parser.error(f"the private {key} tensor differs from the archived switch")
    config = continuation_settings()
    # Warm only the IRD primitives, outside the timed call.
    projected = operators.projected_quantities(chart, z, datum, create_graph=False, settings=config["operator_settings"])
    chart.discrete_ray_length(z, -projected.xi, 0.01, num_intervals=50)

    def trace(event, values):
        print(json.dumps({"event": event, "target_id": args.target, **values}, allow_nan=False),
              file=sys.stderr, flush=True)

    result = measure_case(chart, z, x, datum, args.target, wall_seconds=args.wall_seconds,
                          max_updates=args.max_updates, trace=trace)
    result["runtime"] = {
        "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "cwd": str(Path.cwd()),
        "resolved_modules": {module.__name__: str(Path(module.__file__).resolve())
                             for module in (descent, geometry, operators)},
        "resolved_inputs": {"upstream": str(args.upstream.resolve()), "cache": str(args.cache.resolve()),
                            "switch_tensors": str(args.inputs.resolve())},
        "kernel_source_sha256": {module.__name__: file_sha256(Path(module.__file__))
                                 for module in (descent, geometry, operators)},
    }
    print(json.dumps(json_safe(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
