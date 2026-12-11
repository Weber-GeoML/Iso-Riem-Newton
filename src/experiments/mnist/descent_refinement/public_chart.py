"""Load the exact rank-20 chart from its two published numerical arrays."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from irn_experiments.mnist.geometry import MNISTPullbackAffineSubspace

CHART_SHA256 = "d1c30bd6930f53d3c8a9b8019a4eb7e9fe0fab0de220d19bac1d9d5eba44217d"
AMBIENT_SHAPE = (1, 28, 28)
_METADATA_SHA256 = "37c16734ff19cf0cff72b17c40678bc257f6122c580847b1e899a67167e7be28"
_DATA = Path(__file__).resolve().parent / "data"
_RUNTIME_IDENTITY = _DATA.parent.parent / "continued_ird/data/recorded_runtime_identity.json"


def _read_verified(path: Path, expected_sha256: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def _decode_tensor(payload: bytes, description: dict) -> Tensor:
    import numpy as np
    import torch

    start = description["offset"]
    raw = payload[start:start + description["bytes"]]
    if sha256(raw).hexdigest() != description["storage_sha256"]:
        raise ValueError("Rank-20 chart tensor storage differs from the published chart.")
    order = description["order"]
    values = np.frombuffer(raw, dtype="<f4").reshape(description["shape"], order=order)
    tensor = torch.from_numpy(values.astype(np.float32, order=order, copy=True))
    if tuple(tensor.stride()) != tuple(description["stride"]):
        raise ValueError("Rank-20 chart tensor stride differs from the published chart.")
    return tensor


def prepare_public_chart(upstream_root: str | Path) -> MNISTPullbackAffineSubspace:
    """Load the verified chart and patched official flow on CPU in float32."""
    manifest = json.loads(_read_verified(_DATA / "mnist-rank20-chart.json", _METADATA_SHA256))
    payload = _read_verified(_DATA / manifest["file"], CHART_SHA256)
    if len(payload) != manifest["bytes"]:
        raise ValueError("Rank-20 chart size differs from the published chart.")
    reference = json.loads(_read_verified(_RUNTIME_IDENTITY, manifest["runtime_identity_sha256"]))
    basis = _decode_tensor(payload, manifest["tensors"]["B"])
    base = _decode_tensor(payload, manifest["tensors"]["y0"])

    import torch
    from irn_sources import activate_legacy

    activate_legacy("mnist")
    from irn_experiments.mnist.compatibility import clone_chart_diffeomorphism
    from irn_experiments.mnist.geometry import MNISTPullbackAffineSubspace
    from irn_experiments.mnist.setup import fingerprint_tensor
    from irn_experiments.mnist.upstream import (
        import_upstream,
        inspect_upstream_checkout,
        load_pretrained_diffeomorphism,
    )

    upstream = Path(upstream_root).expanduser().resolve()
    provenance = inspect_upstream_checkout(upstream)
    expected_upstream = manifest["upstream"]
    if provenance.commit != expected_upstream["commit"]:
        raise ValueError("The upstream revision differs from the published chart provenance.")
    _read_verified(upstream / expected_upstream["checkpoint"], expected_upstream["checkpoint_sha256"])
    symbols = import_upstream(upstream)
    official = load_pretrained_diffeomorphism(upstream, symbols, device=torch.device("cpu"), dtype=torch.float32)
    model, compatibility = clone_chart_diffeomorphism(official)
    compatibility_identity = compatibility.as_dict()
    compatibility_identity["activation_orders"] = list(compatibility.activation_orders)
    if compatibility_identity != reference["compatibility"]:
        raise ValueError("The chart derivative patch differs from the recorded runtime.")

    chart = MNISTPullbackAffineSubspace(model, base, basis, ambient_shape=AMBIENT_SHAPE)
    if (fingerprint_tensor(chart.B).as_dict() != reference["B"]
            or fingerprint_tensor(chart.y0).as_dict() != reference["y0"]
            or tuple(chart.B.stride()) != tuple(manifest["tensors"]["B"]["stride"])
            or tuple(chart.y0.stride()) != tuple(manifest["tensors"]["y0"]["stride"])):
        raise ValueError("The loaded chart differs from the recorded runtime.")
    model_identity = {name: fingerprint_tensor(value).as_dict() for name, value in model.state_dict().items()}
    if model_identity != reference["model_state_identity"]:
        raise ValueError("The official model state differs from the recorded runtime.")
    return chart
