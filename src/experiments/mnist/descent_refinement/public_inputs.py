"""Regenerate the paper's verified MNIST data inputs from the pinned public checkout."""

from pathlib import Path

from experiments.mnist.descent_refinement import fresh


PUBLIC_INPUTS = Path(__file__).resolve().parent / "data" / "public-inputs.json"
PUBLIC_INPUTS_SHA256 = "cdd77fe8ae61d8a077ba7a40485f86699c828c6962364d56393c452e74daac3e"


def load_public_cases(upstream_root: Path) -> dict[str, fresh.CaseInputs]:
    """Return the 30 exact paper inputs in archived order after binding the MNIST runtime."""
    import torch
    from irn_experiments.mnist.robust_irn import load_robust_v2_configuration
    from irn_experiments.mnist.setup import fingerprint_tensor, load_official_fixture
    from irn_experiments.mnist.targets import (
        FIRST_THREE_PER_DIGIT_30,
        TargetManifestSettings,
        build_target_manifest,
    )
    from irn_experiments.mnist.upstream import inspect_upstream_checkout

    if (torch.get_num_threads(), torch.get_num_interop_threads()) != (1, 1):
        raise ValueError("Call fresh.configure_runtime before loading public MNIST cases.")
    fresh.require_digest(PUBLIC_INPUTS, PUBLIC_INPUTS_SHA256)
    pins = fresh.read_json(PUBLIC_INPUTS)
    if pins["schema"] != "irn_mnist_public_inputs_v1":
        raise ValueError("Unexpected public MNIST input manifest schema.")

    sources = fresh.verify_retained_source()
    switch_manifest = fresh.load_switch_manifest()
    for name, digest in sources.items():
        if name.startswith("src/") and switch_manifest["source_package_sha256"].get(name) != digest:
            raise ValueError(f"Retained solver pin differs from the recorded MNIST source: {name}")
    iso_name = fresh.CONFIG_PATH.relative_to(fresh.HERE).as_posix()
    if sources[iso_name] != switch_manifest["configuration_sha256"]:
        raise ValueError("The v2 Iso-Exp setting differs from the original continuation setting.")

    provenance = inspect_upstream_checkout(upstream_root)
    if (provenance.commit != pins["upstream_commit"]
            or [item.as_dict() for item in provenance.files] != switch_manifest["upstream_files"]):
        raise ValueError("The Iso-Riem-Opt checkout differs from the pinned public source.")
    data_root = provenance.root / "data"
    for relpath, digest in pins["training_files_sha256"].items():
        fresh.require_digest(data_root / relpath, digest)
    fixture = load_official_fixture(data_root)
    generated = build_target_manifest(
        fixture, provenance,
        settings=TargetManifestSettings(selection_policy=FIRST_THREE_PER_DIGIT_30),
    )
    # The selection hash includes batch fingerprints and both tensor fingerprints
    # for every case, along with the ordered identifiers and selection settings.
    if generated.selection_sha256 != pins["selection_sha256"]:
        raise ValueError("Regenerated clean/noisy MNIST inputs differ from the pinned paper cohort.")
    switches = switch_manifest["rows"]
    if (len(switches) != pins["target_count"]
            or [row["ordinal"] for row in switches] != list(range(pins["target_count"]))
            or [target.target_id for target in generated.targets] != [row["target_id"] for row in switches]):
        raise ValueError("Regenerated case IDs differ from the recorded cohort order.")

    config = load_robust_v2_configuration(fresh.CONFIG_PATH)
    settings = fresh.read_json(fresh.CONFIG_PATH)
    start = torch.zeros(settings["rank"], dtype=torch.float32, device="cpu")
    if fingerprint_tensor(start).as_dict() != pins["initial_coordinate"]:
        raise ValueError("The rank-20 float32 zero start differs from its pinned identity.")

    cases = {}
    for target, switch in zip(generated.targets, switches, strict=True):
        if target.noisy_fingerprint.as_dict() != switch["datum"] or target.label != switch["digit"]:
            raise ValueError(f"Regenerated datum differs from the paper input for {target.target_id}.")
        cases[target.target_id] = fresh.CaseInputs(
            target=target.target_id, run=None, record=target.as_dict(), configuration=config,
            settings=settings, z0=start.clone(), clean=target.clean_image, datum=target.noisy_image,
            archived_switch=switch, archived_outcome=None, public_inputs_sha256=PUBLIC_INPUTS_SHA256,
        )
    return cases
