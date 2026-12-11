"""Transactional numerical-artifact persistence for MNIST studies.

The numerical summary and tensor bundle are committed together before an
optional plotting callback is invoked.  Plotting failures therefore leave the
expensive numerical result recoverable and are returned as explicit statuses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Mapping

import torch

from .geometry import IsoExpSettings


Tensor = torch.Tensor
Plotter = Callable[[Path], Mapping[str, str | Path] | None]


@dataclass(frozen=True)
class ArtifactPersistenceResult:
    status: str
    message: str
    run_directory: Path
    summary_path: Path | None
    tensor_path: Path | None
    figure_paths: tuple[tuple[str, str], ...]

    @property
    def numerical_artifacts_saved(self) -> bool:
        return self.status in {"artifacts_saved", "plotting_failed"}


def strict_json_safe(value: Any) -> Any:
    """Convert diagnostics to strict JSON without emitting NaN or infinity."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, Tensor):
        tensor = value.detach().cpu()
        if tensor.numel() == 1:
            return strict_json_safe(float(tensor.reshape(())))
        return {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "stored_in_tensor_bundle": True,
        }
    if isinstance(value, IsoExpSettings):
        settings = asdict(value)
        # Preserve historical default configuration JSON; opt-in is explicit.
        if value.scalar_search_mode == "legacy":
            settings.pop("scalar_search_mode")
        return strict_json_safe(settings)
    if is_dataclass(value) and not isinstance(value, type):
        return strict_json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): strict_json_safe(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [strict_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return strict_json_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def _strict_json_text(summary: Mapping[str, Any]) -> str:
    return json.dumps(
        strict_json_safe(summary),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"


def _portable_tensor_bundle(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    bundle: dict[str, Tensor] = {}
    for name, value in tensors.items():
        if not isinstance(name, str) or not name:
            raise ValueError("tensor bundle keys must be nonempty strings")
        if not isinstance(value, Tensor):
            raise TypeError(f"tensor bundle entry {name!r} is not a tensor")
        bundle[name] = value.detach().cpu().clone()
    return bundle


def persist_numerical_artifacts(
    run_directory: str | Path,
    *,
    summary: Mapping[str, Any],
    tensors: Mapping[str, Tensor],
    plotter: Plotter | None = None,
) -> ArtifactPersistenceResult:
    """Atomically save strict JSON and tensors, then optionally make figures."""

    destination = Path(run_directory).expanduser().resolve()
    if destination.exists():
        return ArtifactPersistenceResult(
            status="artifact_directory_exists",
            message=f"artifact directory already exists: {destination}",
            run_directory=destination,
            summary_path=None,
            tensor_path=None,
            figure_paths=(),
        )

    temporary: Path | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.partial-",
                dir=destination.parent,
            )
        )
        summary_path = temporary / "summary.json"
        tensor_path = temporary / "tensors.pt"
        summary_path.write_text(_strict_json_text(summary), encoding="utf-8")
        torch.save(_portable_tensor_bundle(tensors), tensor_path)
        os.replace(temporary, destination)
        temporary = None
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        if temporary is not None and temporary.exists():
            shutil.rmtree(temporary)
        return ArtifactPersistenceResult(
            status="artifact_write_failed",
            message=f"failed to persist numerical artifacts: {exc}",
            run_directory=destination,
            summary_path=None,
            tensor_path=None,
            figure_paths=(),
        )

    committed_summary = destination / "summary.json"
    committed_tensors = destination / "tensors.pt"
    if plotter is None:
        return ArtifactPersistenceResult(
            status="artifacts_saved",
            message="numerical artifacts were saved; plotting was not requested",
            run_directory=destination,
            summary_path=committed_summary,
            tensor_path=committed_tensors,
            figure_paths=(),
        )

    try:
        plotted = plotter(destination) or {}
        figure_paths = tuple(
            sorted((str(name), str(path)) for name, path in plotted.items())
        )
    except Exception as exc:  # plotting must not invalidate numerical work
        return ArtifactPersistenceResult(
            status="plotting_failed",
            message=(
                "numerical artifacts were saved before plotting failed: "
                f"{type(exc).__name__}: {exc}"
            ),
            run_directory=destination,
            summary_path=committed_summary,
            tensor_path=committed_tensors,
            figure_paths=(),
        )

    return ArtifactPersistenceResult(
        status="artifacts_saved",
        message="numerical artifacts were saved before plotting completed",
        run_directory=destination,
        summary_path=committed_summary,
        tensor_path=committed_tensors,
        figure_paths=figure_paths,
    )


__all__ = [
    "ArtifactPersistenceResult",
    "Plotter",
    "persist_numerical_artifacts",
    "strict_json_safe",
]
