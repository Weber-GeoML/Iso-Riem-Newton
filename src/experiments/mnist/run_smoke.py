"""One established MNIST retry fixture through the released shared-target entry point."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
RELEASE = SOURCE.parent
MATCHED = HERE / "descent_refinement"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from experiments.mnist.continued_ird.measure_ird import configure_cpu_runtime
PRIVATE = RELEASE / "private-fixtures"
TARGET_ID = "seed31-val-p001-i50527-d2-o1"
CONFIG_NAME = "mnist_two_pipeline_30_target_robust_v2_iso_exp.json"
FIXTURE_NAME = "endpoint-retry-50527.pt"
REFERENCE_NAME = "endpoint-retry-50527-reference.json"
REFERENCE_SHA256 = "14922780209d20215a990497867ae749bac9ce556777d8e7266f4598b8c6452f"
CONFIG_SHA256 = "10384f0291a10c8707039a132263a344d9db14632c8200b089d94a27d7137003"
FIXTURE_SHA256 = "ab902bd7e10e1892c6f68271dfebb516b5d6df832c1322f39662cf11eac31ce2"
CACHE_SHA256 = "ca943efddffd696a22e94e7db4bbcb31c380e62b2d5860f33d99a29a454a2915"


def approved_file(path: Path, expected_hash: str) -> Path:
    if sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def save_report(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def check_reference(arms: dict, reference: dict, stages: dict, sharing: dict) -> dict:
    expected_control, expected_irn = reference["arms"]
    control = arms["rd_rn"]
    iso = arms["iso_exp"]
    ordinary = arms["exp"]
    transition = next(
        (event for event in iso["precision_events"]
         if event["kind"] == "consistent64_precision_transition"), {}
    )
    expected_transition, expected_certificate = expected_irn["precision_events"]
    # Check the 50-chord endpoint certificate in eq:mnist-discrete-iso-exp.
    certificate = next(
        (event for event in iso["precision_events"]
         if event["kind"] == "coherent64_endpoint_certificate"), {}
    )
    return {
        "all_five_stages": len(stages) == 5,
        "both_ird_suffixes_share_checkpoint": sharing["irn_starts_byte_identical"] is True,
        "native_rn_converged_in_one": (
            control["status"] == "residual_tolerance" and control["newton_steps"] == 1
            and not control.get("precision_events")
            and math.isclose(control["common_residual_final"], expected_control["common_residual_final"],
                             rel_tol=1e-3, abs_tol=1e-8)
        ),
        "committed_endpoint_retry": (
            transition.get("retry_trigger") == "endpoint" and transition.get("committed") is True
            and iso["status"] == "residual_tolerance" and iso["newton_steps"] == 1
            and iso["final_arithmetic_dtype"] == "float64"
        ),
        "retained_native_direction_exact": (
            transition.get("native_direction_identity") == expected_transition["native_direction_identity"]
        ),
        "coherent64_endpoint_matches": (
            certificate.get("passed") is True
            and certificate["num_intervals"] == 50
            and certificate["relative_residual"] <= certificate["relative_length_tolerance"]
            and certificate["z_next_identity"] == expected_certificate["z_next_identity"]
            and math.isclose(iso["common_residual_final"], expected_irn["common_residual_final"],
                             rel_tol=1e-5, abs_tol=1e-9)
        ),
        "ordinary_exp_converged_without_iso_exp": (
            ordinary["status"] == "residual_tolerance"
            and ordinary["costs"]["total"]["iso_exp_evaluations"] == 0
        ),
    }


def run_smoke(output, *, fixtures=PRIVATE, preflight=False):
    """Verify one established late-state fixture and optionally run its solver checks."""
    out = Path(output).expanduser().resolve()
    fixtures = Path(fixtures).expanduser().resolve()
    legacy_output = RELEASE / "verification"
    if out.is_relative_to(fixtures) or (
        out.is_relative_to(RELEASE) and not out.is_relative_to(legacy_output)
    ):
        raise ValueError("Choose a new verification directory outside the inputs.")
    out.mkdir(exist_ok=False)

    os.environ.setdefault("MPLCONFIGDIR", str(out / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(out / "cache"))
    campaign = str(MATCHED / "campaign")
    if campaign not in sys.path:
        sys.path.insert(0, campaign)

    torch = configure_cpu_runtime()
    from irn_sources import source_file
    from irn_experiments.mnist import geometry, newton, setup, upstream
    from irn_experiments.mnist.compatibility import clone_chart_diffeomorphism
    from irn_experiments.mnist.robust_irn import load_robust_v2_configuration
    import shared3_runner

    config_path = approved_file(MATCHED / "configs" / CONFIG_NAME, CONFIG_SHA256)
    config = load_robust_v2_configuration(config_path)
    reference = json.loads(approved_file(fixtures / REFERENCE_NAME, REFERENCE_SHA256).read_text())
    fixture_path = approved_file(fixtures / FIXTURE_NAME, FIXTURE_SHA256)
    cache_path = approved_file(fixtures / "mnist_rank20_seed31_1aea1b.pt", CACHE_SHA256)
    upstream_root = fixtures / "Iso-Riem-Opt"
    provenance = upstream.inspect_upstream_checkout(upstream_root)
    symbols = upstream.import_upstream(provenance.root)
    model = upstream.load_pretrained_diffeomorphism(
        provenance.root, symbols, device=torch.device("cpu"), dtype=torch.float32
    )
    chart_model, compatibility = clone_chart_diffeomorphism(model)
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    setup.validate_geometry_cache_tensors(cache, cache_path)
    chart = geometry.MNISTPullbackAffineSubspace(
        chart_model, cache["y0"], cache["B"], ambient_shape=tuple(cache["metadata"]["ambient_shape"])
    )
    fixture = torch.load(fixture_path, map_location="cpu", weights_only=True)
    result_path = out / "result.json"
    start = fixture["z"]
    datum = fixture["datum"].reshape(1, 28, 28)
    if shared3_runner.tensor_id(start) != reference["source"]["tensors"]["z"]:
        raise ValueError("Archived endpoint-retry coordinate identity changed")

    modules = [geometry, newton, shared3_runner]
    resolved_modules = {module.__name__: str(Path(module.__file__).resolve()) for module in modules}
    for module in (geometry, newton):
        relative = module.__name__.replace(".", "/") + ".py"
        expected_path = Path(source_file("mnist", relative)).resolve()
        if Path(resolved_modules[module.__name__]) != expected_path:
            raise RuntimeError(f"The active {module.__name__} is outside the relocated MNIST source.")
    if Path(shared3_runner.__file__).resolve() != MATCHED / "campaign" / "shared3_runner.py":
        raise RuntimeError("The shared runner is outside the release tree.")
    upstream_module = sys.modules[symbols.MNIST28NFlowImageDiffeomorphism.__module__]
    upstream_model = Path(upstream_module.__file__).resolve()
    if not upstream_model.is_relative_to(provenance.root / "src"):
        raise RuntimeError("The upstream model is outside the pinned checkout.")
    resolved_modules["upstream_model"] = str(upstream_model)

    report = {
        "status": "preflight_verified" if preflight else "running",
        "target_id": TARGET_ID,
        "cwd": str(Path.cwd()),
        "resolved_modules": resolved_modules,
        "inputs": {key: str(value) for key, value in {
            "config": config_path, "cache": cache_path, "fixture": fixture_path,
            "upstream": provenance.root,
        }.items()},
        "device": "cpu",
        "native_dtype": "float32",
        "torch": torch.__version__,
        "threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "upstream_commit": provenance.commit,
        "upstream_verified_files": len(provenance.files),
        "compatibility": asdict(compatibility),
        "config_unchanged": True,
        "fixture_scope": "one archived late Newton state with the paper configuration",
        "stages": {},
    }
    save_report(result_path, report)
    if preflight:
        return report

    def execute_stage(name, compute):
        started = perf_counter()
        print(f"Starting {name}", flush=True)
        value = compute()
        report["stages"][name] = {"elapsed_seconds": perf_counter() - started, "status": value.status}
        save_report(result_path, report)
        print(f"Completed {name}: {value.status}", flush=True)
        return value

    # Share the IRD switch across both endpoint maps (alg:mnist-matched-arms).
    iso, exp, sharing = shared3_runner.run_shared_target(
        chart, datum, start, target_id=TARGET_ID, configuration=config, stage_executor=execute_stage
    )
    arms = {
        "rd_rn": iso.summary["arms"][0],
        "iso_exp": iso.summary["arms"][1],
        "exp": exp.summary["arms"][1],
    }
    checks = check_reference(arms, reference, report["stages"], sharing)
    report.update(
        status="passed" if all(checks.values()) else "mismatch",
        checks=checks,
        sharing=sharing,
        arms={key: {field: arm.get(field) for field in (
            "status", "descent_steps", "newton_steps", "common_residual_final",
            "final_arithmetic_dtype", "precision_events"
        )} for key, arm in arms.items()},
    )
    save_report(result_path, report)
    if report["status"] != "passed":
        raise RuntimeError(f"Smoke checks failed: {checks}; see {result_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RELEASE / "verification" / "mnist-smoke")
    parser.add_argument("--fixtures", type=Path, default=PRIVATE, help="Directory with the exact private fixture files.")
    parser.add_argument("--preflight", action="store_true", help="Verify inputs and imports without running the solvers.")
    args = parser.parse_args()
    run_smoke(args.output, fixtures=args.fixtures, preflight=args.preflight)
    print(args.output.expanduser().resolve() / "result.json")


if __name__ == "__main__":
    main()
