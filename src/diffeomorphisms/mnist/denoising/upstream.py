"""Lazy connection to the pinned Iso-Riem-Opt checkout.

Normal package imports perform no upstream, PyTorch, or torchvision imports.
Call :func:`import_upstream` only when constructing the MNIST runtime.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping

from .provenance import (
    PINNED_UPSTREAM_COMMIT,
    PINNED_UPSTREAM_SHA256,
    UpstreamProvenance,
    capture_upstream_provenance,
)


@dataclass(frozen=True)
class UpstreamSymbols:
    """Classes imported lazily from the configured Iso-Riem-Opt checkout."""

    MNIST28NFlowImageDiffeomorphism: type
    StandardPullbackImageEuclidean: type
    l2IsometrizedImageEuclidean: type
    l2TangentSpacePCAImageSolver: type
    ImageGeodesicSubmanifoldEuclidean: type
    l2IsometrizedImageGeodesicSubmanifoldEuclidean: type
    IdentityForwardOperator: type
    ImageInverseProblem: type


def inspect_upstream_checkout(
    path: str | Path,
    *,
    expected_commit: str = PINNED_UPSTREAM_COMMIT,
    expected_hashes: Mapping[str, str] | None = PINNED_UPSTREAM_SHA256,
) -> UpstreamProvenance:
    """Validate the revision and critical bytes before any upstream import."""

    return capture_upstream_provenance(
        path,
        expected_commit=expected_commit,
        expected_hashes=expected_hashes,
    )


def resolve_upstream_root(
    path: str | Path,
    *,
    expected_commit: str = PINNED_UPSTREAM_COMMIT,
    expected_hashes: Mapping[str, str] | None = PINNED_UPSTREAM_SHA256,
) -> Path:
    """Return a checkout root only after strict provenance validation."""

    return inspect_upstream_checkout(
        path,
        expected_commit=expected_commit,
        expected_hashes=expected_hashes,
    ).root


def import_upstream(path: str | Path) -> UpstreamSymbols:
    """Import the exact Iso-Riem-Opt classes required by the MNIST experiment."""

    root = resolve_upstream_root(path)
    upstream_src = (root / "src").resolve()
    existing_src = sys.modules.get("src")
    if existing_src is not None:
        known_paths = {
            Path(item).resolve() for item in getattr(existing_src, "__path__", [])
        }
        if upstream_src not in known_paths:
            raise RuntimeError(
                "A different top-level 'src' package is already imported. "
                "Restart Python before loading the pinned Iso-Riem-Opt checkout."
            )

    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    importlib.invalidate_caches()

    from src.diffeomorphisms.image.nflow.mnist28 import (  # type: ignore
        MNIST28NFlowImageDiffeomorphism,
    )
    from src.dimension_reduction.principal_geodesic_analysis.image.l2_tangent_space_pca import (  # type: ignore  # noqa: E501
        l2TangentSpacePCAImageSolver,
    )
    from src.forward_operators.identity import IdentityForwardOperator  # type: ignore
    from src.inverse_problems.image import ImageInverseProblem  # type: ignore
    from src.manifolds.euclidean.image.pullback.standard import (  # type: ignore
        StandardPullbackImageEuclidean,
    )
    from src.manifolds.geodesic_submanifold_euclidean.image import (  # type: ignore
        ImageGeodesicSubmanifoldEuclidean,
    )
    from src.manifolds.isometrized_euclidean.image import (  # type: ignore
        l2IsometrizedImageEuclidean,
    )
    from src.manifolds.isometrized_geodesic_submanifold_euclidean.image import (  # type: ignore  # noqa: E501
        l2IsometrizedImageGeodesicSubmanifoldEuclidean,
    )

    return UpstreamSymbols(
        MNIST28NFlowImageDiffeomorphism=MNIST28NFlowImageDiffeomorphism,
        StandardPullbackImageEuclidean=StandardPullbackImageEuclidean,
        l2IsometrizedImageEuclidean=l2IsometrizedImageEuclidean,
        l2TangentSpacePCAImageSolver=l2TangentSpacePCAImageSolver,
        ImageGeodesicSubmanifoldEuclidean=ImageGeodesicSubmanifoldEuclidean,
        l2IsometrizedImageGeodesicSubmanifoldEuclidean=(
            l2IsometrizedImageGeodesicSubmanifoldEuclidean
        ),
        IdentityForwardOperator=IdentityForwardOperator,
        ImageInverseProblem=ImageInverseProblem,
    )


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def torch_device_and_dtype(
    device: str = "auto", dtype: str = "float32"
) -> tuple[Any, Any]:
    """Resolve PyTorch options without importing PyTorch at module import time."""

    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "MNIST support requires PyTorch; install the optional MNIST runtime."
        ) from exc

    if device == "auto":
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(device)
    try:
        resolved_dtype = {
            "float32": torch.float32,
            "float64": torch.float64,
        }[dtype]
    except KeyError as exc:
        raise ValueError("dtype must be 'float32' or 'float64'") from exc
    return resolved_device, resolved_dtype


def load_pretrained_diffeomorphism(
    upstream_root: str | Path,
    symbols: UpstreamSymbols,
    *,
    device: Any,
    dtype: Any,
) -> Any:
    """Load and freeze the released flow after revalidating its checkout."""

    root = resolve_upstream_root(upstream_root)
    with _working_directory(root):
        diffeomorphism = symbols.MNIST28NFlowImageDiffeomorphism()
    diffeomorphism = diffeomorphism.to(device=device, dtype=dtype)
    diffeomorphism.eval()
    for parameter in diffeomorphism.parameters():
        parameter.requires_grad_(False)
    return diffeomorphism
