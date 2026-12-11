"""Validated configuration for the fixed MNIST RN/IRN study."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping


DESCENT_POLICIES = ("fixed_rd", "fixed_ird", "armijo_rd", "armijo_ird")
NEWTON_METHODS = ("rn", "irn")


@dataclass(frozen=True)
class ArmijoSettings:
    c1: float = 1e-4
    alpha_exponents: tuple[int, ...] = tuple(range(17))

    def __post_init__(self) -> None:
        if not 0.0 < self.c1 < 1.0:
            raise ValueError("Armijo c1 must lie strictly between zero and one")
        if not self.alpha_exponents:
            raise ValueError("at least one Armijo step must be configured")
        if tuple(sorted(set(self.alpha_exponents))) != self.alpha_exponents:
            raise ValueError("Armijo exponents must be unique and increasing")
        if self.alpha_exponents[0] != 0 or any(j < 0 for j in self.alpha_exponents):
            raise ValueError("Armijo exponents must start at zero and be nonnegative")

    @property
    def alphas(self) -> tuple[float, ...]:
        return tuple(2.0 ** (-j) for j in self.alpha_exponents)


@dataclass(frozen=True)
class WarmStartSettings:
    residual_checkpoints: tuple[float, ...] = (0.3, 0.1, 0.03, 0.01, 0.003)
    require_two_consecutive_full_pg_steps_for_controller: bool = True
    probe_contraction_factor: float = 0.8
    max_pg_iter: int = 100

    def __post_init__(self) -> None:
        if not self.residual_checkpoints:
            raise ValueError("at least one residual checkpoint is required")
        if any(level <= 0.0 for level in self.residual_checkpoints):
            raise ValueError("residual checkpoints must be positive")
        if any(
            left <= right
            for left, right in zip(
                self.residual_checkpoints[:-1], self.residual_checkpoints[1:]
            )
        ):
            raise ValueError("residual checkpoints must be strictly decreasing")
        if not 0.0 < self.probe_contraction_factor < 1.0:
            raise ValueError("probe contraction factor must lie in (0,1)")
        if self.max_pg_iter <= 0:
            raise ValueError("max_pg_iter must be positive")


@dataclass(frozen=True)
class NewtonSettings:
    max_iter: int = 20
    common_residual_tolerance: float = 2e-3
    local_rate_residual_tolerance: float = 1e-5
    exact_irn_solver: str = "projected_nullspace"
    split_irn_role: str = "diagnostic_cross_check"

    def __post_init__(self) -> None:
        if self.max_iter <= 0:
            raise ValueError("Newton max_iter must be positive")
        if self.common_residual_tolerance <= 0.0:
            raise ValueError("common residual tolerance must be positive")
        if (
            not 0.0
            < self.local_rate_residual_tolerance
            <= self.common_residual_tolerance
        ):
            raise ValueError(
                "local-rate tolerance must be positive and no larger than the "
                "common tolerance"
            )
        if self.exact_irn_solver != "projected_nullspace":
            raise ValueError(
                "the first implementation supports projected_nullspace only"
            )
        if self.split_irn_role not in {"diagnostic_cross_check", "reported_arm"}:
            raise ValueError("unrecognized split_irn_role")


@dataclass(frozen=True)
class OfficialBaselineSettings:
    step_size: float = 1.0
    max_iter: int = 20
    # The released notebook passes ``2 * 1e-3`` to its normalized stopping rule.
    tolerance: float = 2e-3
    projection_ridge: float = 1e-5


@dataclass(frozen=True)
class MethodPairSettings:
    descent: str
    newton: str

    def __post_init__(self) -> None:
        if self.descent not in DESCENT_POLICIES:
            raise ValueError(f"unrecognized descent policy {self.descent!r}")
        if self.newton not in NEWTON_METHODS:
            raise ValueError(f"unrecognized Newton method {self.newton!r}")

    @property
    def name(self) -> str:
        return f"{self.descent}+{self.newton}"


@dataclass(frozen=True)
class PartISettings:
    switch_residual: float = 0.3
    convergence_tolerance: float = 2e-3
    max_warm_start_steps: int = 20
    max_descent_steps: int = 100
    max_newton_steps: int = 20
    fixed_step_size: float = 1.0
    escape_radius: float = 1e6
    default_pairs: tuple[MethodPairSettings, ...] = (
        MethodPairSettings("fixed_rd", "rn"),
        MethodPairSettings("fixed_ird", "rn"),
    )

    def __post_init__(self) -> None:
        if not 0.0 < self.convergence_tolerance < self.switch_residual:
            raise ValueError(
                "Part I convergence tolerance must be positive and below the "
                "switch residual"
            )
        if (
            self.max_warm_start_steps <= 0
            or self.max_descent_steps <= 0
            or self.max_newton_steps <= 0
        ):
            raise ValueError("Part I iteration budgets must be positive")
        if self.max_warm_start_steps > self.max_descent_steps:
            raise ValueError(
                "Part I warm-start budget cannot exceed the total descent budget"
            )
        if self.fixed_step_size <= 0.0:
            raise ValueError("Part I fixed step size must be positive")
        if self.escape_radius <= 0.0:
            raise ValueError("Part I escape radius must be positive")
        if not self.default_pairs:
            raise ValueError("Part I requires at least one default method pair")
        names = tuple(pair.name for pair in self.default_pairs)
        if len(set(names)) != len(names):
            raise ValueError("Part I default method pairs must be unique")


@dataclass(frozen=True)
class MultiDigitSettings:
    source: str = "seed31_validation_batch"
    selection_rule: str = "first_occurrences_by_batch_position"
    pilot_policy: str = "first_occurrence_per_digit_10"
    primary_policy: str = "first_three_per_digit_30"
    digits: tuple[int, ...] = tuple(range(10))
    pilot_occurrences_per_digit: int = 1
    primary_occurrences_per_digit: int = 3
    reuse_existing_noise: bool = True
    held_out_test_role: str = "separate_later_extension"

    def __post_init__(self) -> None:
        if self.source != "seed31_validation_batch":
            raise ValueError("the primary multi-digit source is frozen")
        if self.selection_rule != "first_occurrences_by_batch_position":
            raise ValueError("the primary target selection rule is frozen")
        if self.digits != tuple(range(10)):
            raise ValueError("the primary study is frozen to digits zero through nine")
        if self.pilot_occurrences_per_digit != 1:
            raise ValueError("the pilot is frozen to one target per digit")
        if self.primary_occurrences_per_digit != 3:
            raise ValueError("the primary study is frozen to three targets per digit")
        if self.pilot_policy != "first_occurrence_per_digit_10":
            raise ValueError("the ten-target pilot policy is frozen")
        if self.primary_policy != "first_three_per_digit_30":
            raise ValueError("the thirty-target primary policy is frozen")
        if not self.reuse_existing_noise:
            raise ValueError("the primary study must reuse the existing noisy batch")
        if self.held_out_test_role != "separate_later_extension":
            raise ValueError("held-out test targets must remain a separate extension")


@dataclass(frozen=True)
class MNISTExperimentSettings:
    experiment: str
    official_revision: str
    seed: int
    dtype_reproduction: str
    dtype_local_rate: str
    device: str
    rank: int
    batch_size: int
    validation_batch_position: int
    noise_std: float
    geometry_sample_count: int
    num_intervals: int
    official_baseline: OfficialBaselineSettings
    rd_companion: OfficialBaselineSettings
    armijo: ArmijoSettings
    warm_start: WarmStartSettings
    newton: NewtonSettings
    part_i: PartISettings
    multi_digit: MultiDigitSettings

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "MNISTExperimentSettings":
        return cls(
            experiment=str(raw["experiment"]),
            official_revision=str(raw["official_revision"]),
            seed=int(raw["seed"]),
            dtype_reproduction=str(raw["dtype_reproduction"]),
            dtype_local_rate=str(raw["dtype_local_rate"]),
            device=str(raw["device"]),
            rank=int(raw["rank"]),
            batch_size=int(raw["batch_size"]),
            validation_batch_position=int(raw["validation_batch_position"]),
            noise_std=float(raw["noise_std"]),
            geometry_sample_count=int(raw["geometry_sample_count"]),
            num_intervals=int(raw["num_intervals"]),
            official_baseline=OfficialBaselineSettings(**raw["official_baseline"]),
            rd_companion=OfficialBaselineSettings(**raw["rd_companion"]),
            armijo=ArmijoSettings(
                c1=float(raw["armijo"]["c1"]),
                alpha_exponents=tuple(int(j) for j in raw["armijo"]["alpha_exponents"]),
            ),
            warm_start=WarmStartSettings(
                residual_checkpoints=tuple(
                    float(value) for value in raw["warm_start"]["residual_checkpoints"]
                ),
                require_two_consecutive_full_pg_steps_for_controller=bool(
                    raw["warm_start"][
                        "require_two_consecutive_full_pg_steps_for_controller"
                    ]
                ),
                probe_contraction_factor=float(
                    raw["warm_start"]["probe_contraction_factor"]
                ),
                max_pg_iter=int(raw["warm_start"]["max_pg_iter"]),
            ),
            newton=NewtonSettings(**raw["newton"]),
            part_i=PartISettings(
                switch_residual=float(raw["part_i"]["switch_residual"]),
                convergence_tolerance=float(raw["part_i"]["convergence_tolerance"]),
                max_warm_start_steps=int(raw["part_i"]["max_warm_start_steps"]),
                max_descent_steps=int(raw["part_i"]["max_descent_steps"]),
                max_newton_steps=int(raw["part_i"]["max_newton_steps"]),
                fixed_step_size=float(raw["part_i"]["fixed_step_size"]),
                escape_radius=float(raw["part_i"]["escape_radius"]),
                default_pairs=tuple(
                    MethodPairSettings(
                        descent=str(pair["descent"]),
                        newton=str(pair["newton"]),
                    )
                    for pair in raw["part_i"]["default_pairs"]
                ),
            ),
            multi_digit=MultiDigitSettings(
                source=str(raw["multi_digit"]["source"]),
                selection_rule=str(raw["multi_digit"]["selection_rule"]),
                pilot_policy=str(raw["multi_digit"]["pilot_policy"]),
                primary_policy=str(raw["multi_digit"]["primary_policy"]),
                digits=tuple(int(value) for value in raw["multi_digit"]["digits"]),
                pilot_occurrences_per_digit=int(
                    raw["multi_digit"]["pilot_occurrences_per_digit"]
                ),
                primary_occurrences_per_digit=int(
                    raw["multi_digit"]["primary_occurrences_per_digit"]
                ),
                reuse_existing_noise=bool(raw["multi_digit"]["reuse_existing_noise"]),
                held_out_test_role=str(raw["multi_digit"]["held_out_test_role"]),
            ),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "MNISTExperimentSettings":
        with Path(path).open(encoding="utf-8") as handle:
            return cls.from_mapping(json.load(handle))

    def __post_init__(self) -> None:
        if self.experiment != "mnist_rank20_denoising":
            raise ValueError("unexpected experiment name")
        if len(self.official_revision) != 40:
            raise ValueError("official_revision must be a full 40-character commit")
        if self.rank <= 0 or self.rank > 784:
            raise ValueError("rank must lie between 1 and 784")
        if self.batch_size <= 0 or self.geometry_sample_count <= 0:
            raise ValueError("batch sizes must be positive")
        if not 0 <= self.validation_batch_position < self.batch_size:
            raise ValueError("validation_batch_position is outside the first batch")
        if self.noise_std < 0.0 or self.num_intervals <= 0:
            raise ValueError("noise_std must be nonnegative and num_intervals positive")
        if self.dtype_reproduction != "float32":
            raise ValueError("official reproduction is frozen to float32")
        if self.dtype_local_rate != "float64":
            raise ValueError("the derivative smoke-test mode is frozen to float64")
        if (
            self.rd_companion.projection_ridge
            != self.official_baseline.projection_ridge
        ):
            raise ValueError("Part 0 baselines must use the same projection ridge")
        if self.part_i.convergence_tolerance != self.newton.common_residual_tolerance:
            raise ValueError("Part I and Newton convergence tolerances must agree")
        if self.part_i.max_newton_steps != self.newton.max_iter:
            raise ValueError("Part I and Newton iteration caps must agree")


__all__ = [
    "ArmijoSettings",
    "DESCENT_POLICIES",
    "MNISTExperimentSettings",
    "MethodPairSettings",
    "MultiDigitSettings",
    "NEWTON_METHODS",
    "NewtonSettings",
    "OfficialBaselineSettings",
    "PartISettings",
    "WarmStartSettings",
]
