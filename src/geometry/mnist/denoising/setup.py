"""Reproduce the released MNIST fixture and rank-20 learned chart.

The expensive construction is explicit: importing this module does not load
MNIST, import torchvision, import Iso-Riem-Opt, or instantiate the flow model.
Geometry caches are accepted only when both upstream provenance and the clean
seeded reference-batch identity agree exactly.  Target/noise identity is kept
separate because it does not enter the geometry construction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping

import torch

from .compatibility import (
    ChartCompatibilityReport,
    clone_chart_diffeomorphism,
)
from .geometry import MNISTPullbackAffineSubspace
from .provenance import UpstreamProvenance
from .upstream import (
    UpstreamSymbols,
    import_upstream,
    inspect_upstream_checkout,
    load_pretrained_diffeomorphism,
    torch_device_and_dtype,
)


CACHE_FORMAT_VERSION = 3
LEGACY_CACHE_FORMAT_VERSION = 2
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
OFFICIAL_SEED = 31
OFFICIAL_BATCH_SIZE = 128
OFFICIAL_NOISE_STD = 0.5

# Independently reproduced with torch 2.7.1 / torchvision 0.22.1 from the
# released notebook's exact RNG sequence.  Digests are over raw contiguous CPU
# tensor bytes; shape and dtype are recorded separately by TensorFingerprint.
OFFICIAL_TARGET_LABEL = 4
OFFICIAL_VALIDATION_INDEX_ZERO = 19281
OFFICIAL_TRAIN_INDEX_ZERO = 31826
OFFICIAL_CLEAN_TARGET_SHA256 = (
    "70b60460634a71f40bce5a27406313ba6897029f323382c31dfcf3f80a96d044"
)
OFFICIAL_NOISY_TARGET_SHA256 = (
    "3509a57ff67ff2a3a9720820ad795bb9512d3c4e1e3d5dae9764efd622b5701b"
)
OFFICIAL_VALIDATION_INDICES_SHA256 = (
    "a4376414b6fe6f4f412741f4148353b352a857ae5c1f144d8f9bd7272f0eaf9c"
)

NUMERIC_GEOMETRY_TENSOR_NAMES = (
    "x_bary",
    "y0",
    "B",
    "R",
    "mapped_pca_basis",
    "official_pca_basis_at_bary",
    "chart_tangent_basis_at_bary",
    "pca_singular_values",
)

DatasetFactory = Callable[[Path, bool], Any]


@dataclass(frozen=True)
class TensorFingerprint:
    shape: tuple[int, ...]
    dtype: str
    sha256: str

    def as_dict(self) -> dict[str, object]:
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "sha256": self.sha256,
        }


def fingerprint_tensor(tensor: torch.Tensor) -> TensorFingerprint:
    """Fingerprint tensor values independently of their current device."""

    if tensor.layout != torch.strided:
        raise TypeError("only strided tensors can be fingerprinted")
    value = tensor.detach().resolve_conj().resolve_neg().cpu().contiguous()
    digest = hashlib.sha256()
    shape = tuple(int(item) for item in value.shape)
    dtype = str(value.dtype).removeprefix("torch.")
    raw = value.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
    digest.update(raw)
    return TensorFingerprint(shape=shape, dtype=dtype, sha256=digest.hexdigest())


@dataclass(frozen=True)
class FixtureSettings:
    seed: int = OFFICIAL_SEED
    batch_size: int = OFFICIAL_BATCH_SIZE
    noise_std: float = OFFICIAL_NOISE_STD
    validation_batch_position: int = 0
    train_fraction: float = 0.8

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not math.isfinite(self.noise_std) or self.noise_std < 0.0:
            raise ValueError("noise_std must be finite and nonnegative")
        if not 0 <= self.validation_batch_position < self.batch_size:
            raise ValueError("validation_batch_position is outside the first batch")
        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must lie in (0,1)")


@dataclass(frozen=True)
class FixtureMetadata:
    settings: FixtureSettings
    dataset_type: str
    dataset_size: int
    train_size: int
    validation_size: int
    download_requested: bool
    train_indices: TensorFingerprint
    validation_indices: TensorFingerprint
    first_train_batch: TensorFingerprint
    reference_batch: TensorFingerprint
    noisy_reference_batch: TensorFingerprint
    reference_labels: TensorFingerprint
    clean_target: TensorFingerprint
    noisy_target: TensorFingerprint

    def as_dict(self) -> dict[str, object]:
        return {
            "settings": asdict(self.settings),
            "dataset_type": self.dataset_type,
            "dataset_size": self.dataset_size,
            "train_size": self.train_size,
            "validation_size": self.validation_size,
            "download_requested": self.download_requested,
            "train_indices": self.train_indices.as_dict(),
            "validation_indices": self.validation_indices.as_dict(),
            "first_train_batch": self.first_train_batch.as_dict(),
            "reference_batch": self.reference_batch.as_dict(),
            "noisy_reference_batch": self.noisy_reference_batch.as_dict(),
            "reference_labels": self.reference_labels.as_dict(),
            "clean_target": self.clean_target.as_dict(),
            "noisy_target": self.noisy_target.as_dict(),
        }


@dataclass(frozen=True)
class MNISTFixture:
    """The first official validation batch and its noisy target."""

    reference_images: torch.Tensor
    noisy_reference_images: torch.Tensor
    reference_labels: torch.Tensor
    validation_indices: torch.Tensor
    metadata: FixtureMetadata

    def __post_init__(self) -> None:
        reference = self.reference_images.detach().clone().contiguous()
        noisy = self.noisy_reference_images.detach().clone().contiguous()
        labels = self.reference_labels.detach().clone().contiguous()
        validation_indices = (
            self.validation_indices.detach().clone().to(dtype=torch.int64).contiguous()
        )
        if reference.shape != noisy.shape:
            raise ValueError("clean and noisy reference batches must have equal shapes")
        if reference.shape[0] != labels.shape[0]:
            raise ValueError("reference images and labels must have equal batch sizes")
        if validation_indices.ndim != 1:
            raise ValueError("validation_indices must be one-dimensional")
        if int(validation_indices.shape[0]) < int(reference.shape[0]):
            raise ValueError(
                "validation_indices must cover the complete reference batch"
            )
        if fingerprint_tensor(validation_indices) != self.metadata.validation_indices:
            raise ValueError(
                "validation_indices do not match their fixture fingerprint"
            )
        position = self.metadata.settings.validation_batch_position
        if not 0 <= position < int(reference.shape[0]):
            raise IndexError("validation_batch_position is outside the loaded batch")
        object.__setattr__(self, "reference_images", reference)
        object.__setattr__(self, "noisy_reference_images", noisy)
        object.__setattr__(self, "reference_labels", labels)
        object.__setattr__(self, "validation_indices", validation_indices)

    @property
    def clean_image(self) -> torch.Tensor:
        return self.reference_images[self.metadata.settings.validation_batch_position]

    @property
    def noisy_image(self) -> torch.Tensor:
        return self.noisy_reference_images[
            self.metadata.settings.validation_batch_position
        ]

    @property
    def label(self) -> int:
        return int(
            self.reference_labels[self.metadata.settings.validation_batch_position]
        )

    def source_index(self, batch_position: int) -> int:
        """Return the original MNIST training index for a batch position."""

        if not 0 <= batch_position < int(self.reference_images.shape[0]):
            raise IndexError("batch_position is outside the loaded reference batch")
        return int(self.validation_indices[batch_position])


def _default_mnist_dataset(data_root: Path, download: bool) -> Any:
    try:
        import torchvision
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "MNIST fixture construction requires the optional torchvision runtime"
        ) from exc

    transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize((28, 28)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    return torchvision.datasets.MNIST(
        root=str(data_root),
        train=True,
        download=download,
        transform=transform,
    )


def load_official_fixture(
    data_root: str | Path,
    *,
    settings: FixtureSettings | None = None,
    download: bool = False,
    dataset_factory: DatasetFactory | None = None,
) -> MNISTFixture:
    """Repeat the released notebook's split, loader, and noise RNG sequence.

    The factory hook receives ``(resolved_data_root, download)`` and permits
    offline tests with a synthetic, already-transformed dataset.
    """

    selected = settings or FixtureSettings()
    root = Path(data_root).expanduser().resolve()

    # This is deliberately the global generator: the released notebook uses
    # torch.manual_seed followed by random_split without a custom generator.
    torch.manual_seed(selected.seed)
    using_official_dataset = dataset_factory is None
    factory = dataset_factory or _default_mnist_dataset
    dataset = factory(root, bool(download))
    dataset_size = len(dataset)
    train_size = int(selected.train_fraction * dataset_size)
    validation_size = dataset_size - train_size
    if train_size <= 0 or validation_size <= 0:
        raise ValueError("dataset is too small for the official 80/20 split")

    from torch.utils.data import DataLoader, random_split

    data_train, data_validation = random_split(dataset, [train_size, validation_size])
    train_loader = DataLoader(data_train, batch_size=selected.batch_size, shuffle=False)
    validation_loader = DataLoader(
        data_validation, batch_size=selected.batch_size, shuffle=False
    )

    # Creating and consuming both iterators before randn_like is part of the
    # official RNG stream, even though the training batch is not used later.
    first_train_images, _ = next(iter(train_loader))
    reference_images, reference_labels = next(iter(validation_loader))
    noisy_reference_images = (
        reference_images + torch.randn_like(reference_images) * selected.noise_std
    )

    train_indices = torch.as_tensor(data_train.indices, dtype=torch.int64)
    validation_indices = torch.as_tensor(data_validation.indices, dtype=torch.int64)
    metadata = FixtureMetadata(
        settings=selected,
        dataset_type=(f"{type(dataset).__module__}.{type(dataset).__qualname__}"),
        dataset_size=int(dataset_size),
        train_size=int(train_size),
        validation_size=int(validation_size),
        download_requested=bool(download),
        train_indices=fingerprint_tensor(train_indices),
        validation_indices=fingerprint_tensor(validation_indices),
        first_train_batch=fingerprint_tensor(first_train_images),
        reference_batch=fingerprint_tensor(reference_images),
        noisy_reference_batch=fingerprint_tensor(noisy_reference_images),
        reference_labels=fingerprint_tensor(reference_labels),
        clean_target=fingerprint_tensor(
            reference_images[selected.validation_batch_position]
        ),
        noisy_target=fingerprint_tensor(
            noisy_reference_images[selected.validation_batch_position]
        ),
    )
    fixture = MNISTFixture(
        reference_images=reference_images,
        noisy_reference_images=noisy_reference_images,
        reference_labels=reference_labels,
        validation_indices=validation_indices,
        metadata=metadata,
    )
    if using_official_dataset and selected == FixtureSettings():
        observed = {
            "target_label": fixture.label,
            "validation_index_zero": int(validation_indices[0]),
            "train_index_zero": int(train_indices[0]),
            "clean_target_sha256": metadata.clean_target.sha256,
            "noisy_target_sha256": metadata.noisy_target.sha256,
            "validation_indices_sha256": metadata.validation_indices.sha256,
        }
        expected = {
            "target_label": OFFICIAL_TARGET_LABEL,
            "validation_index_zero": OFFICIAL_VALIDATION_INDEX_ZERO,
            "train_index_zero": OFFICIAL_TRAIN_INDEX_ZERO,
            "clean_target_sha256": OFFICIAL_CLEAN_TARGET_SHA256,
            "noisy_target_sha256": OFFICIAL_NOISY_TARGET_SHA256,
            "validation_indices_sha256": OFFICIAL_VALIDATION_INDICES_SHA256,
        }
        if observed != expected:
            differences = ", ".join(
                f"{key}: expected {expected[key]!r}, observed {value!r}"
                for key, value in observed.items()
                if value != expected[key]
            )
            raise RuntimeError(
                "official MNIST seed-31 fixture fingerprint mismatch ("
                + differences
                + ")"
            )
    return fixture


@dataclass(frozen=True)
class GeometryBuildSettings:
    rank: int = 20
    sample_count: int = 128
    num_intervals: int = 50
    barycentre_tolerance: float = 0.1
    barycentre_max_iterations: int = 100
    barycentre_max_backtracks: int = 60
    target_batch_size: int = 8
    path_batch_size: int = 8

    def __post_init__(self) -> None:
        for name in (
            "rank",
            "sample_count",
            "num_intervals",
            "barycentre_max_iterations",
            "barycentre_max_backtracks",
            "target_batch_size",
            "path_batch_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not math.isfinite(self.barycentre_tolerance)
            or self.barycentre_tolerance <= 0.0
        ):
            raise ValueError("barycentre_tolerance must be finite and positive")


@dataclass(frozen=True)
class CanonicalQR:
    Q: torch.Tensor
    R: torch.Tensor


def canonical_qr(matrix: torch.Tensor) -> CanonicalQR:
    """Thin QR with deterministic column signs and the matching stored R."""

    if matrix.ndim != 2 or matrix.shape[0] < matrix.shape[1]:
        raise ValueError("matrix must be tall or square")
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("matrix contains non-finite values")
    Q, R = torch.linalg.qr(matrix, mode="reduced")
    diagonal = torch.diagonal(R)
    signs = torch.where(
        diagonal < 0.0,
        -torch.ones_like(diagonal),
        torch.ones_like(diagonal),
    )
    Q = Q * signs.unsqueeze(0)
    R = signs.unsqueeze(1) * R
    return CanonicalQR(Q=Q, R=R)


def _chunk_bounds(length: int, batch_size: int) -> Iterator[tuple[int, int]]:
    for start in range(0, length, batch_size):
        yield start, min(start + batch_size, length)


def _pullback_barycentre_batched(
    diffeomorphism: Any,
    images: torch.Tensor,
    *,
    target_batch_size: int,
) -> torch.Tensor:
    latent_batches: list[torch.Tensor] = []
    with torch.no_grad():
        for start, stop in _chunk_bounds(int(images.shape[0]), target_batch_size):
            latent_batches.append(diffeomorphism.forward(images[start:stop]).detach())
        latent_mean = torch.cat(latent_batches, dim=0).mean(dim=0)
        return diffeomorphism.inverse(latent_mean.unsqueeze(0))[0]


def _discrete_iso_distances_batched(
    diffeomorphism: Any,
    latent_base: torch.Tensor,
    latent_targets: torch.Tensor,
    *,
    num_intervals: int,
    path_batch_size: int,
) -> torch.Tensor:
    # Omit dtype to reproduce the released torch.linspace call.
    times = torch.linspace(0.0, 1.0, num_intervals + 1, device=latent_base.device)
    point_shape = tuple(int(item) for item in latent_base.shape)
    target_count = int(latent_targets.shape[0])
    segment_batches: list[torch.Tensor] = []
    previous: torch.Tensor | None = None
    for start, stop in _chunk_bounds(int(times.shape[0]), path_batch_size):
        time_batch = times[start:stop]
        weights = time_batch.reshape(1, -1, *([1] * len(point_shape)))
        latent_path = (1.0 - weights) * latent_base.reshape(
            1, 1, *point_shape
        ) + weights * latent_targets[:, None]
        image_path = diffeomorphism.inverse(
            latent_path.reshape(-1, *point_shape)
        ).reshape(target_count, -1, *point_shape)
        if previous is not None:
            boundary = image_path[:, 0] - previous
            segment_batches.append(
                boundary.reshape(target_count, -1).norm(dim=1).unsqueeze(1)
            )
        if image_path.shape[1] > 1:
            increments = image_path[:, 1:] - image_path[:, :-1]
            segment_batches.append(
                increments.reshape(target_count, increments.shape[1], -1).norm(dim=2)
            )
        previous = image_path[:, -1]
    segments = torch.cat(segment_batches, dim=1)
    if segments.shape != (target_count, num_intervals):
        raise RuntimeError("batched iso-distance produced the wrong segment count")
    return segments.sum(dim=1)


def _iso_logs_batched(
    diffeomorphism: Any,
    base_point: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_intervals: int,
    target_batch_size: int,
    path_batch_size: int,
) -> torch.Tensor:
    with torch.no_grad():
        latent_base = diffeomorphism.forward(base_point.unsqueeze(0))[0]
    point_shape = tuple(int(item) for item in latent_base.shape)
    pieces: list[torch.Tensor] = []
    for start, stop in _chunk_bounds(int(targets.shape[0]), target_batch_size):
        target_batch = targets[start:stop]
        with torch.no_grad():
            latent_targets = diffeomorphism.forward(target_batch)
            latent_logs = latent_targets - latent_base.unsqueeze(0)
        repeated_base = latent_base.unsqueeze(0).repeat(
            int(target_batch.shape[0]), *([1] * len(point_shape))
        )
        pullback_logs = diffeomorphism.differential_inverse(repeated_base, latent_logs)
        iso_distances = _discrete_iso_distances_batched(
            diffeomorphism,
            latent_base,
            latent_targets,
            num_intervals=num_intervals,
            path_batch_size=path_batch_size,
        )
        pullback_norms = pullback_logs.reshape(int(target_batch.shape[0]), -1).norm(
            dim=1
        )
        scale = iso_distances / pullback_norms
        pieces.append(
            (scale.reshape(-1, *([1] * len(point_shape))) * pullback_logs).detach()
        )
    return torch.cat(pieces, dim=0)


def _iso_barycentre_batched(
    diffeomorphism: Any,
    pullback_manifold: Any,
    images: torch.Tensor,
    settings: GeometryBuildSettings,
) -> torch.Tensor:
    with torch.no_grad():
        point = _pullback_barycentre_batched(
            diffeomorphism,
            images,
            target_batch_size=settings.target_batch_size,
        )
        logs = _iso_logs_batched(
            diffeomorphism,
            point,
            images,
            num_intervals=settings.num_intervals,
            target_batch_size=settings.target_batch_size,
            path_batch_size=settings.path_batch_size,
        )
        gradient = -logs.mean(dim=0)
        error = gradient.reshape(-1).norm()
        iteration = 0
        while (
            iteration < settings.barycentre_max_iterations
            and float(error) >= settings.barycentre_tolerance
        ):
            trial_step = 0.5
            accepted = False
            for _ in range(settings.barycentre_max_backtracks + 1):
                candidate = pullback_manifold.exp(
                    point.unsqueeze(0),
                    (-trial_step * gradient).unsqueeze(0).unsqueeze(0),
                )[0, 0]
                candidate_logs = _iso_logs_batched(
                    diffeomorphism,
                    candidate,
                    images,
                    num_intervals=settings.num_intervals,
                    target_batch_size=settings.target_batch_size,
                    path_batch_size=settings.path_batch_size,
                )
                candidate_gradient = -candidate_logs.mean(dim=0)
                candidate_error = candidate_gradient.reshape(-1).norm()
                if float(candidate_error) < float(error):
                    accepted = True
                    break
                trial_step *= 0.5
            if not accepted:
                raise RuntimeError("iso-barycentre backtracking failed")
            point = candidate
            gradient = candidate_gradient
            error = candidate_error
            iteration += 1
        return point.detach()


def _differential_batched(
    method: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    base_point: torch.Tensor,
    vectors: torch.Tensor,
    *,
    batch_size: int,
) -> torch.Tensor:
    pieces: list[torch.Tensor] = []
    point_shape = tuple(int(item) for item in base_point.shape)
    for start, stop in _chunk_bounds(int(vectors.shape[0]), batch_size):
        repeated_base = base_point.unsqueeze(0).repeat(
            stop - start, *([1] * len(point_shape))
        )
        pieces.append(method(repeated_base, vectors[start:stop]).detach())
    return torch.cat(pieces, dim=0)


def geometry_cache_metadata(
    provenance: UpstreamProvenance,
    fixture: MNISTFixture,
    settings: GeometryBuildSettings,
    *,
    construction_dtype: str,
) -> dict[str, object]:
    """Return the complete identity of a reusable numeric geometry cache."""

    return {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "upstream": provenance.as_dict(),
        "fixture": geometry_fixture_identity(fixture),
        "geometry_settings": asdict(settings),
        "construction_dtype": construction_dtype,
    }


def _geometry_fixture_identity_from_metadata(
    metadata: Mapping[str, Any],
) -> dict[str, object]:
    """Select only fixture fields that affect numeric geometry construction."""

    settings = metadata.get("settings")
    if not isinstance(settings, Mapping):
        raise ValueError("fixture metadata has no settings mapping")
    required_settings = ("seed", "batch_size", "train_fraction")
    missing_settings = [name for name in required_settings if name not in settings]
    if missing_settings:
        raise ValueError(
            "fixture metadata is missing geometry settings: "
            + ", ".join(missing_settings)
        )
    required_fields = (
        "dataset_type",
        "dataset_size",
        "train_size",
        "validation_size",
        "validation_indices",
        "reference_batch",
    )
    missing_fields = [name for name in required_fields if name not in metadata]
    if missing_fields:
        raise ValueError(
            "fixture metadata is missing geometry identity fields: "
            + ", ".join(missing_fields)
        )
    return {
        "settings": {
            "seed": settings["seed"],
            "batch_size": settings["batch_size"],
            "train_fraction": settings["train_fraction"],
        },
        "normalization": {"mean": MNIST_MEAN, "std": MNIST_STD},
        "dataset_type": metadata["dataset_type"],
        "dataset_size": metadata["dataset_size"],
        "train_size": metadata["train_size"],
        "validation_size": metadata["validation_size"],
        "validation_indices": metadata["validation_indices"],
        "reference_batch": metadata["reference_batch"],
    }


def geometry_fixture_identity(fixture: MNISTFixture) -> dict[str, object]:
    """Return the target-independent clean-data identity used by geometry."""

    return _geometry_fixture_identity_from_metadata(fixture.metadata.as_dict())


def _normalise_geometry_cache_metadata(
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Map a valid legacy v2 cache identity onto the target-independent v3 form."""

    normalised = dict(metadata)
    if normalised.get("cache_format_version") != LEGACY_CACHE_FORMAT_VERSION:
        return normalised
    fixture = normalised.get("fixture")
    if not isinstance(fixture, Mapping):
        return normalised
    try:
        normalised["fixture"] = _geometry_fixture_identity_from_metadata(fixture)
    except ValueError:
        return normalised
    normalised["cache_format_version"] = CACHE_FORMAT_VERSION
    return normalised


def validate_geometry_cache_metadata(
    cached: Mapping[str, Any],
    expected: Mapping[str, Any],
    cache_path: str | Path,
) -> None:
    normalised_cached = _normalise_geometry_cache_metadata(cached)
    normalised_expected = _normalise_geometry_cache_metadata(expected)
    mismatches = [
        key
        for key, expected_value in normalised_expected.items()
        if normalised_cached.get(key) != expected_value
    ]
    if mismatches:
        raise ValueError(
            f"MNIST geometry cache {Path(cache_path)} is incompatible; "
            "mismatched keys: " + ", ".join(mismatches)
        )


def validate_geometry_cache_tensors(
    state: Mapping[str, Any], cache_path: str | Path
) -> None:
    """Reject a cache whose numeric tensors no longer match its metadata."""

    metadata = state.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError(f"MNIST geometry cache {cache_path} has no metadata")
    fingerprints = metadata.get("numeric_tensor_fingerprints")
    if not isinstance(fingerprints, Mapping):
        raise ValueError(
            f"MNIST geometry cache {cache_path} has no numeric tensor provenance"
        )
    mismatches: list[str] = []
    for name in NUMERIC_GEOMETRY_TENSOR_NAMES:
        tensor = state.get(name)
        if not isinstance(tensor, torch.Tensor):
            mismatches.append(name)
            continue
        if fingerprints.get(name) != fingerprint_tensor(tensor).as_dict():
            mismatches.append(name)
    if mismatches:
        raise ValueError(
            f"MNIST geometry cache {cache_path} failed tensor integrity for: "
            + ", ".join(mismatches)
        )


def build_numeric_geometry(
    fixture: MNISTFixture,
    provenance: UpstreamProvenance,
    symbols: UpstreamSymbols,
    diffeomorphism: Any,
    *,
    settings: GeometryBuildSettings | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Construct the official iso-barycentre/PGA chart numeric state."""

    selected = settings or GeometryBuildSettings()
    reference = fixture.reference_images[: selected.sample_count].to(
        device=device, dtype=dtype
    )
    if int(reference.shape[0]) < selected.sample_count:
        raise ValueError("fixture does not contain geometry sample_count images")
    point_shape = tuple(int(item) for item in reference.shape[1:])
    ambient_dimension = math.prod(point_shape)
    if selected.rank > min(selected.sample_count, ambient_dimension):
        raise ValueError("rank exceeds the available PCA dimension")

    pullback = symbols.StandardPullbackImageEuclidean(diffeomorphism)
    x_bary = _iso_barycentre_batched(diffeomorphism, pullback, reference, selected)
    pca_logs = _iso_logs_batched(
        diffeomorphism,
        x_bary,
        reference,
        num_intervals=selected.num_intervals,
        target_batch_size=selected.target_batch_size,
        path_batch_size=selected.path_batch_size,
    )
    _, singular_values, right_vectors = torch.svd(
        pca_logs.reshape(selected.sample_count, -1)
    )
    original_basis = (
        right_vectors.mT[: selected.rank].reshape(selected.rank, *point_shape).detach()
    )
    latent_basis_images = _differential_batched(
        diffeomorphism.differential_forward,
        x_bary,
        original_basis,
        batch_size=selected.target_batch_size,
    )
    mapped_basis = latent_basis_images.reshape(selected.rank, -1).mT
    qr = canonical_qr(mapped_basis)
    y0_image = diffeomorphism.forward(x_bary.unsqueeze(0))[0].detach()
    chart_tangent_basis = _differential_batched(
        diffeomorphism.differential_inverse,
        y0_image,
        qr.Q.mT.reshape(selected.rank, *point_shape),
        batch_size=selected.target_batch_size,
    )
    expected_metadata = geometry_cache_metadata(
        provenance,
        fixture,
        selected,
        construction_dtype=str(dtype).removeprefix("torch."),
    )
    orthogonality_error = float(
        torch.linalg.vector_norm(
            qr.Q.mT @ qr.Q
            - torch.eye(selected.rank, device=qr.Q.device, dtype=qr.Q.dtype)
        )
    )
    reconstruction_error = float(torch.linalg.vector_norm(qr.Q @ qr.R - mapped_basis))
    numeric_tensors = {
        "x_bary": x_bary.detach().cpu(),
        "y0": y0_image.reshape(-1).detach().cpu(),
        "B": qr.Q.detach().cpu(),
        "R": qr.R.detach().cpu(),
        "mapped_pca_basis": mapped_basis.detach().cpu(),
        "official_pca_basis_at_bary": original_basis.detach().cpu(),
        "chart_tangent_basis_at_bary": chart_tangent_basis.detach().cpu(),
        "pca_singular_values": singular_values.detach().cpu(),
    }
    numeric_tensor_fingerprints = {
        name: fingerprint_tensor(tensor).as_dict()
        for name, tensor in numeric_tensors.items()
    }
    canonical_qr_metadata = {
        "rule": "thin QR; flip each Q column and matching R row when diag(R)<0",
        "orthogonality_error": orthogonality_error,
        "reconstruction_error": reconstruction_error,
    }
    return {
        "metadata": {
            **expected_metadata,
            "ambient_shape": list(point_shape),
            "ambient_dimension": ambient_dimension,
            "basis_orthogonality_error": orthogonality_error,
            "canonical_qr": canonical_qr_metadata,
            "numeric_tensor_fingerprints": numeric_tensor_fingerprints,
            "basis_roles": {
                "official_pca_basis_at_bary": (
                    "raw V.T[:rank] basis passed to the released "
                    "ImageGeodesicSubmanifoldEuclidean"
                ),
                "chart_tangent_basis_at_bary": (
                    "Dpsi(Q), retained for the affine-chart construction only"
                ),
            },
            "construction": (
                "official seeded validation batch -> batched iso-barycentre -> "
                "tangent-space PCA -> Dphi -> canonical thin QR"
            ),
        },
        **numeric_tensors,
    }


@dataclass(frozen=True)
class MNISTGeometryRuntime:
    provenance: UpstreamProvenance
    fixture: MNISTFixture
    symbols: UpstreamSymbols
    # Raw released model used only by the official reproduction objects.
    diffeomorphism: Any
    # Deep-copied model with vault-local derivative compatibility for the chart.
    chart_diffeomorphism: Any
    chart_compatibility: ChartCompatibilityReport
    pullback_manifold: Any
    iso_manifold: Any
    geodesic_submanifold: Any
    iso_geodesic_submanifold: Any
    chart: MNISTPullbackAffineSubspace
    x_bary: torch.Tensor
    y0: torch.Tensor
    B: torch.Tensor
    R: torch.Tensor
    official_pca_basis_at_bary: torch.Tensor
    chart_tangent_basis_at_bary: torch.Tensor
    metadata: Mapping[str, Any]
    device: torch.device
    dtype: torch.dtype

    @property
    def clean_image(self) -> torch.Tensor:
        return self.fixture.clean_image.to(device=self.device, dtype=self.dtype)

    @property
    def noisy_image(self) -> torch.Tensor:
        return self.fixture.noisy_image.to(device=self.device, dtype=self.dtype)

    @property
    def label(self) -> int:
        return self.fixture.label

    @property
    def tangent_basis_at_bary(self) -> torch.Tensor:
        """Backward-compatible name for the chart-only Dpsi(Q) basis."""

        return self.chart_tangent_basis_at_bary


def build_official_manifolds(
    symbols: UpstreamSymbols,
    diffeomorphism: Any,
    *,
    x_bary: torch.Tensor,
    official_pca_basis_at_bary: torch.Tensor,
    rank: int,
    num_intervals: int,
) -> tuple[Any, Any, Any, Any]:
    """Build the released manifolds with the notebook's raw PCA basis.

    The upstream tangent projection contains a fixed ``1e-5 I`` ridge, so a
    general basis change is not numerically invariant.  The QR-derived chart
    basis must therefore never be substituted here.
    """

    pullback = symbols.StandardPullbackImageEuclidean(diffeomorphism)
    iso_manifold = symbols.l2IsometrizedImageEuclidean(
        pullback, num_intervals=num_intervals
    )
    geodesic = symbols.ImageGeodesicSubmanifoldEuclidean(
        rank,
        x_bary,
        official_pca_basis_at_bary,
        pullback,
        project_point_iter=1,
    )
    iso_geodesic = symbols.l2IsometrizedImageGeodesicSubmanifoldEuclidean(
        geodesic, num_intervals=num_intervals
    )
    return pullback, iso_manifold, geodesic, iso_geodesic


def _atomic_torch_save(state: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(dict(state), temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def prepare_mnist_geometry(
    upstream_root: str | Path,
    data_root: str | Path,
    *,
    cache_path: str | Path | None = None,
    fixture_settings: FixtureSettings | None = None,
    geometry_settings: GeometryBuildSettings | None = None,
    device: str = "auto",
    dtype: str = "float32",
    download_data: bool = False,
    rebuild_geometry: bool = False,
    dataset_factory: DatasetFactory | None = None,
) -> MNISTGeometryRuntime:
    """Prepare the pinned fixture, cached chart, and official manifold objects."""

    selected_geometry = geometry_settings or GeometryBuildSettings()
    provenance = inspect_upstream_checkout(upstream_root)
    fixture = load_official_fixture(
        data_root,
        settings=fixture_settings,
        download=download_data,
        dataset_factory=dataset_factory,
    )
    resolved_device, resolved_dtype = torch_device_and_dtype(device, dtype)
    expected = geometry_cache_metadata(
        provenance,
        fixture,
        selected_geometry,
        construction_dtype=dtype,
    )

    symbols = import_upstream(provenance.root)
    diffeomorphism = load_pretrained_diffeomorphism(
        provenance.root,
        symbols,
        device=resolved_device,
        dtype=resolved_dtype,
    )
    resolved_cache = (
        None if cache_path is None else Path(cache_path).expanduser().resolve()
    )
    if resolved_cache is not None and resolved_cache.is_file() and not rebuild_geometry:
        state = torch.load(resolved_cache, map_location="cpu", weights_only=True)
        validate_geometry_cache_metadata(
            state.get("metadata", {}), expected, resolved_cache
        )
        validate_geometry_cache_tensors(state, resolved_cache)
    else:
        state = build_numeric_geometry(
            fixture,
            provenance,
            symbols,
            diffeomorphism,
            settings=selected_geometry,
            device=resolved_device,
            dtype=resolved_dtype,
        )
        if resolved_cache is not None:
            _atomic_torch_save(state, resolved_cache)

    x_bary = state["x_bary"].to(device=resolved_device, dtype=resolved_dtype)
    y0 = state["y0"].to(device=resolved_device, dtype=resolved_dtype)
    B = state["B"].to(device=resolved_device, dtype=resolved_dtype)
    R = state["R"].to(device=resolved_device, dtype=resolved_dtype)
    official_pca_basis = state["official_pca_basis_at_bary"].to(
        device=resolved_device, dtype=resolved_dtype
    )
    chart_tangent_basis = state["chart_tangent_basis_at_bary"].to(
        device=resolved_device, dtype=resolved_dtype
    )
    pullback, iso_manifold, geodesic, iso_geodesic = build_official_manifolds(
        symbols,
        diffeomorphism,
        x_bary=x_bary,
        official_pca_basis_at_bary=official_pca_basis,
        rank=selected_geometry.rank,
        num_intervals=selected_geometry.num_intervals,
    )
    chart_diffeomorphism, chart_compatibility = clone_chart_diffeomorphism(
        diffeomorphism
    )
    ambient_shape = tuple(int(item) for item in state["metadata"]["ambient_shape"])
    chart = MNISTPullbackAffineSubspace(
        chart_diffeomorphism, y0, B, ambient_shape=ambient_shape
    )
    return MNISTGeometryRuntime(
        provenance=provenance,
        fixture=fixture,
        symbols=symbols,
        diffeomorphism=diffeomorphism,
        chart_diffeomorphism=chart_diffeomorphism,
        chart_compatibility=chart_compatibility,
        pullback_manifold=pullback,
        iso_manifold=iso_manifold,
        geodesic_submanifold=geodesic,
        iso_geodesic_submanifold=iso_geodesic,
        chart=chart,
        x_bary=x_bary,
        y0=y0,
        B=B,
        R=R,
        official_pca_basis_at_bary=official_pca_basis,
        chart_tangent_basis_at_bary=chart_tangent_basis,
        metadata=MappingProxyType(dict(state["metadata"])),
        device=resolved_device,
        dtype=resolved_dtype,
    )
