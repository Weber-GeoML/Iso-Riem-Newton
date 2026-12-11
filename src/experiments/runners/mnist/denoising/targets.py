"""Deterministic target manifests for the multi-digit MNIST study.

The primary manifests select images from the released notebook's already
materialised seed-31 validation batch.  They reuse the exact clean and noisy
tensors stored by :class:`MNISTFixture`; selection never advances an RNG and is
independent of method execution order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from typing import Any

import torch

from .artifacts import ArtifactPersistenceResult, persist_numerical_artifacts
from .provenance import UpstreamProvenance
from .setup import (
    MNISTFixture,
    MNIST_MEAN,
    MNIST_STD,
    OFFICIAL_SEED,
    TensorFingerprint,
    fingerprint_tensor,
    geometry_fixture_identity,
)


TARGET_MANIFEST_SCHEMA_VERSION = 1
SEED31_VALIDATION_BATCH = "seed31_validation_batch"
OFFICIAL_TEST_SPLIT = "official_test"
FIRST_OCCURRENCE_10 = "first_occurrence_per_digit_10"
FIRST_THREE_PER_DIGIT_30 = "first_three_per_digit_30"
OFFICIAL_BATCH_NOISE_RNG_SEQUENCE = (
    "torch_manual_seed_random_split_consume_train_and_validation_loaders_"
    "single_randn_like_batch_v1"
)

_SUPPORTED_SOURCES = (SEED31_VALIDATION_BATCH, OFFICIAL_TEST_SPLIT)
_TARGETS_PER_DIGIT = {
    FIRST_OCCURRENCE_10: 1,
    FIRST_THREE_PER_DIGIT_30: 3,
}


@dataclass(frozen=True)
class TargetManifestSettings:
    """Serializable selection settings, including a future held-out source."""

    selection_policy: str = FIRST_OCCURRENCE_10
    source_split: str = SEED31_VALIDATION_BATCH
    digits: tuple[int, ...] = tuple(range(10))

    def __post_init__(self) -> None:
        if self.selection_policy not in _TARGETS_PER_DIGIT:
            raise ValueError(
                f"selection_policy must be one of {tuple(_TARGETS_PER_DIGIT)}"
            )
        if self.source_split not in _SUPPORTED_SOURCES:
            raise ValueError(f"source_split must be one of {_SUPPORTED_SOURCES}")
        if not self.digits:
            raise ValueError("digits must not be empty")
        if len(set(self.digits)) != len(self.digits):
            raise ValueError("digits must be unique")
        for digit in self.digits:
            if isinstance(digit, bool) or not isinstance(digit, int):
                raise ValueError("digits must contain integers")
            if not 0 <= digit <= 9:
                raise ValueError("digits must lie in [0,9]")

    @property
    def targets_per_digit(self) -> int:
        return _TARGETS_PER_DIGIT[self.selection_policy]

    def as_dict(self) -> dict[str, object]:
        return {
            "selection_policy": self.selection_policy,
            "source_split": self.source_split,
            "digits": list(self.digits),
            "targets_per_digit": self.targets_per_digit,
        }


@dataclass(frozen=True)
class TargetEnvironmentProvenance:
    """Runtime versions captured when a target manifest is materialised."""

    python_version: str
    platform: str
    torch_version: str
    torchvision_version: str | None
    cuda_runtime_version: str | None
    cuda_available: bool
    mps_available: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "python_version": self.python_version,
            "platform": self.platform,
            "torch_version": self.torch_version,
            "torchvision_version": self.torchvision_version,
            "cuda_runtime_version": self.cuda_runtime_version,
            "cuda_available": self.cuda_available,
            "mps_available": self.mps_available,
        }


def capture_target_environment() -> TargetEnvironmentProvenance:
    """Capture versions without importing torchvision or upstream code."""

    try:
        torchvision_version = version("torchvision")
    except PackageNotFoundError:
        torchvision_version = None
    mps_backend = getattr(torch.backends, "mps", None)
    return TargetEnvironmentProvenance(
        python_version=platform.python_version(),
        platform=platform.platform(),
        torch_version=str(torch.__version__),
        torchvision_version=torchvision_version,
        cuda_runtime_version=torch.version.cuda,
        cuda_available=bool(torch.cuda.is_available()),
        mps_available=bool(mps_backend is not None and mps_backend.is_available()),
    )


@dataclass(frozen=True)
class TargetBatchProvenance:
    """Identity of the batch and exact noise realisation targets come from."""

    fixture_seed: int
    batch_size: int
    train_fraction: float
    noise_std: float
    dataset_type: str
    dataset_size: int
    train_size: int
    validation_size: int
    normalization_mean: float
    normalization_std: float
    noise_rng_sequence: str
    validation_indices: TensorFingerprint
    reference_batch: TensorFingerprint
    noisy_reference_batch: TensorFingerprint
    reference_labels: TensorFingerprint

    @classmethod
    def from_fixture(cls, fixture: MNISTFixture) -> TargetBatchProvenance:
        metadata = fixture.metadata
        settings = metadata.settings
        return cls(
            fixture_seed=settings.seed,
            batch_size=settings.batch_size,
            train_fraction=settings.train_fraction,
            noise_std=settings.noise_std,
            dataset_type=metadata.dataset_type,
            dataset_size=metadata.dataset_size,
            train_size=metadata.train_size,
            validation_size=metadata.validation_size,
            normalization_mean=MNIST_MEAN,
            normalization_std=MNIST_STD,
            noise_rng_sequence=OFFICIAL_BATCH_NOISE_RNG_SEQUENCE,
            validation_indices=metadata.validation_indices,
            reference_batch=metadata.reference_batch,
            noisy_reference_batch=metadata.noisy_reference_batch,
            reference_labels=metadata.reference_labels,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "fixture_seed": self.fixture_seed,
            "batch_size": self.batch_size,
            "train_fraction": self.train_fraction,
            "noise_std": self.noise_std,
            "dataset_type": self.dataset_type,
            "dataset_size": self.dataset_size,
            "train_size": self.train_size,
            "validation_size": self.validation_size,
            "normalization": {
                "mean": self.normalization_mean,
                "std": self.normalization_std,
            },
            "noise_rng_sequence": self.noise_rng_sequence,
            "validation_indices": self.validation_indices.as_dict(),
            "reference_batch": self.reference_batch.as_dict(),
            "noisy_reference_batch": self.noisy_reference_batch.as_dict(),
            "reference_labels": self.reference_labels.as_dict(),
        }


@dataclass(frozen=True)
class MNISTTarget:
    """One immutable clean/noisy target selected from a manifest source."""

    target_id: str
    source_split: str
    batch_position: int
    source_index: int
    label: int
    occurrence_within_digit: int
    clean_image: torch.Tensor
    noisy_image: torch.Tensor
    clean_fingerprint: TensorFingerprint = field(init=False)
    noisy_fingerprint: TensorFingerprint = field(init=False)

    def __post_init__(self) -> None:
        if not self.target_id:
            raise ValueError("target_id must not be empty")
        if self.source_split not in _SUPPORTED_SOURCES:
            raise ValueError(f"source_split must be one of {_SUPPORTED_SOURCES}")
        if self.batch_position < 0 or self.source_index < 0:
            raise ValueError("target indices must be nonnegative")
        if not 0 <= self.label <= 9:
            raise ValueError("target label must lie in [0,9]")
        if self.occurrence_within_digit <= 0:
            raise ValueError("occurrence_within_digit must be positive")
        clean = self.clean_image.detach().clone().contiguous()
        noisy = self.noisy_image.detach().clone().contiguous()
        if clean.shape != noisy.shape or clean.dtype != noisy.dtype:
            raise ValueError("clean and noisy targets must share shape and dtype")
        object.__setattr__(self, "clean_image", clean)
        object.__setattr__(self, "noisy_image", noisy)
        object.__setattr__(self, "clean_fingerprint", fingerprint_tensor(clean))
        object.__setattr__(self, "noisy_fingerprint", fingerprint_tensor(noisy))

    def as_dict(self) -> dict[str, object]:
        return {
            "target_id": self.target_id,
            "source_split": self.source_split,
            "batch_position": self.batch_position,
            "source_index": self.source_index,
            "label": self.label,
            "occurrence_within_digit": self.occurrence_within_digit,
            "clean_tensor": self.clean_fingerprint.as_dict(),
            "noisy_tensor": self.noisy_fingerprint.as_dict(),
        }


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class TargetManifest:
    """Selected tensors and all provenance needed to replay their identity."""

    settings: TargetManifestSettings
    batch_provenance: TargetBatchProvenance
    upstream_provenance: UpstreamProvenance
    environment: TargetEnvironmentProvenance
    intended_device: str
    intended_dtype: str
    geometry_identity: dict[str, object]
    geometry_cache_sha256: str | None
    targets: tuple[MNISTTarget, ...]

    def __post_init__(self) -> None:
        expected_count = len(self.settings.digits) * self.settings.targets_per_digit
        if len(self.targets) != expected_count:
            raise ValueError(
                f"manifest requires {expected_count} targets, got {len(self.targets)}"
            )
        identifiers = [target.target_id for target in self.targets]
        positions = [target.batch_position for target in self.targets]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("manifest target IDs must be unique")
        if len(set(positions)) != len(positions):
            raise ValueError("manifest batch positions must be unique")
        expected_labels = {
            digit: self.settings.targets_per_digit for digit in self.settings.digits
        }
        observed_labels = {
            digit: sum(target.label == digit for target in self.targets)
            for digit in self.settings.digits
        }
        if observed_labels != expected_labels:
            raise ValueError("manifest is not balanced over its requested digits")
        if not self.intended_device or not self.intended_dtype:
            raise ValueError("intended device and dtype must be recorded")
        if self.geometry_cache_sha256 is not None:
            value = self.geometry_cache_sha256
            if len(value) != 64 or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise ValueError("geometry_cache_sha256 must be lowercase hexadecimal")
        object.__setattr__(self, "geometry_identity", dict(self.geometry_identity))

    @property
    def selection_sha256(self) -> str:
        """Stable selection digest independent of execution environment."""

        return _canonical_sha256(
            {
                "schema_version": TARGET_MANIFEST_SCHEMA_VERSION,
                "settings": self.settings.as_dict(),
                "batch_provenance": self.batch_provenance.as_dict(),
                "geometry_identity": self.geometry_identity,
                "targets": [target.as_dict() for target in self.targets],
            }
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": TARGET_MANIFEST_SCHEMA_VERSION,
            "selection_sha256": self.selection_sha256,
            "settings": self.settings.as_dict(),
            "batch_provenance": self.batch_provenance.as_dict(),
            "upstream_provenance": self.upstream_provenance.as_dict(),
            "environment": self.environment.as_dict(),
            "runtime_intent": {
                "device": self.intended_device,
                "dtype": self.intended_dtype,
            },
            "geometry_identity": self.geometry_identity,
            "geometry_cache_sha256": self.geometry_cache_sha256,
            "targets": [target.as_dict() for target in self.targets],
        }


def build_target_manifest(
    fixture: MNISTFixture,
    upstream_provenance: UpstreamProvenance,
    *,
    settings: TargetManifestSettings | None = None,
    environment: TargetEnvironmentProvenance | None = None,
    intended_device: str = "cpu",
    intended_dtype: str = "float32",
    geometry_cache_sha256: str | None = None,
) -> TargetManifest:
    """Select a balanced manifest without generating or modifying target noise."""

    selected = settings or TargetManifestSettings()
    if selected.source_split == OFFICIAL_TEST_SPLIT:
        raise NotImplementedError(
            "official_test is reserved in the schema; provide a separately "
            "provenanced held-out fixture before materialising it"
        )
    if fixture.metadata.settings.seed != OFFICIAL_SEED:
        raise ValueError(
            f"seed-31 validation manifests require fixture seed {OFFICIAL_SEED}"
        )
    labels = fixture.reference_labels.reshape(-1)
    targets: list[MNISTTarget] = []
    for digit in selected.digits:
        positions = torch.nonzero(labels == digit, as_tuple=False).reshape(-1)
        required = selected.targets_per_digit
        if int(positions.numel()) < required:
            raise ValueError(
                f"digit {digit} has {int(positions.numel())} available targets; "
                f"{required} required"
            )
        for occurrence, tensor_position in enumerate(positions[:required], start=1):
            position = int(tensor_position)
            source_index = fixture.source_index(position)
            target_id = (
                f"seed31-val-p{position:03d}-i{source_index:05d}-d{digit}-o{occurrence}"
            )
            targets.append(
                MNISTTarget(
                    target_id=target_id,
                    source_split=selected.source_split,
                    batch_position=position,
                    source_index=source_index,
                    label=digit,
                    occurrence_within_digit=occurrence,
                    clean_image=fixture.reference_images[position],
                    noisy_image=fixture.noisy_reference_images[position],
                )
            )
    return TargetManifest(
        settings=selected,
        batch_provenance=TargetBatchProvenance.from_fixture(fixture),
        upstream_provenance=upstream_provenance,
        environment=environment or capture_target_environment(),
        intended_device=intended_device,
        intended_dtype=intended_dtype,
        geometry_identity=geometry_fixture_identity(fixture),
        geometry_cache_sha256=geometry_cache_sha256,
        targets=tuple(targets),
    )


def target_manifest_tensor_bundle(
    manifest: TargetManifest,
) -> dict[str, torch.Tensor]:
    """Return exact selected clean/noisy tensors for pre-run persistence."""

    bundle: dict[str, torch.Tensor] = {}
    for target in manifest.targets:
        prefix = f"targets/{target.target_id}"
        bundle[f"{prefix}/clean"] = target.clean_image
        bundle[f"{prefix}/noisy"] = target.noisy_image
    return bundle


def persist_target_manifest(
    manifest: TargetManifest,
    directory: str | Path,
) -> ArtifactPersistenceResult:
    """Commit target identities and tensors before any numerical study begins."""

    return persist_numerical_artifacts(
        directory,
        summary={
            "artifact_type": "mnist_target_manifest",
            "manifest": manifest.as_dict(),
        },
        tensors=target_manifest_tensor_bundle(manifest),
    )


__all__ = [
    "FIRST_OCCURRENCE_10",
    "FIRST_THREE_PER_DIGIT_30",
    "MNISTTarget",
    "OFFICIAL_TEST_SPLIT",
    "SEED31_VALIDATION_BATCH",
    "TARGET_MANIFEST_SCHEMA_VERSION",
    "TargetBatchProvenance",
    "TargetEnvironmentProvenance",
    "TargetManifest",
    "TargetManifestSettings",
    "build_target_manifest",
    "capture_target_environment",
    "persist_target_manifest",
    "target_manifest_tensor_bundle",
]
