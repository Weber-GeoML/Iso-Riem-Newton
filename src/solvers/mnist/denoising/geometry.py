"""Rank-m pullback-chart geometry for the MNIST experiments.

This module deliberately contains no experiment orchestration and no dependency
on the released MNIST checkpoint.  It only assumes that ``diffeomorphism``
provides differentiable ``forward`` and ``inverse`` methods acting batchwise.
That small interface keeps the geometry testable with analytic mock maps.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch


@dataclass(frozen=True)
class IsoExpSettings:
    """Discrete-length settings; residual-certified search is opt-in.

    ``legacy`` preserves the released scale-width search. ``residual`` stops
    at a passing relative chord-length residual and retains that sample.
    Neither mode certifies continuous arc length.
    """

    num_intervals: int = 50
    scale_tolerance: float = 1e-6
    relative_length_tolerance: float = 1e-4
    max_bisections: int = 1000
    max_doublings: int = 64
    max_scale: float = 1e6
    speed_tolerance: float = 0.0
    scalar_search_mode: str = "legacy"

    def __post_init__(self) -> None:
        if not isinstance(self.scalar_search_mode, str) or self.scalar_search_mode not in {
            "legacy", "residual"
        }:
            raise ValueError("scalar_search_mode must be legacy or residual")

        integer_fields = (
            "num_intervals",
            "max_bisections",
            "max_doublings",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        positive_fields = (
            "scale_tolerance",
            "relative_length_tolerance",
            "max_scale",
        )
        for name in positive_fields:
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

        speed_tolerance = float(self.speed_tolerance)
        if not math.isfinite(speed_tolerance) or speed_tolerance < 0.0:
            raise ValueError("speed_tolerance must be finite and nonnegative")


@dataclass(frozen=True)
class IsoExpResult:
    """A chart-stable realization of one official-style iso-exp update."""

    z_next: torch.Tensor
    x_next: torch.Tensor
    lambda_estimate: float
    ambient_step_norm: float
    iso_length_target: float
    iso_length_achieved: float
    iso_length_relative_residual: float
    iso_length_residual_tolerance: float
    num_doublings: int
    num_bisections: int
    bracket_width: float
    latent_subspace_residual: float
    coordinate_off_direction_residual: float

    @property
    def iso_scale_iterations(self) -> int:
        return self.num_doublings + self.num_bisections


class IsoExpFailure(RuntimeError):
    """Iso-exp failure retaining scale-search work already performed."""

    def __init__(
        self,
        message: str,
        *,
        num_doublings: int,
        num_bisections: int,
    ) -> None:
        super().__init__(message)
        self.num_doublings = int(num_doublings)
        self.num_bisections = int(num_bisections)

    @property
    def iso_scale_iterations(self) -> int:
        return self.num_doublings + self.num_bisections


class MNISTPullbackAffineSubspace:
    r"""The rank-m chart ``x(z) = psi(y0 + B z)`` with ``B.T @ B = I``.

    ``ambient_shape`` is the unbatched shape expected by the diffeomorphism.
    For the official MNIST flow it is ``(1, 28, 28)``; vector-valued analytic
    tests can leave it unset and use the inferred shape ``(ambient_dimension,)``.
    """

    def __init__(
        self,
        diffeomorphism: Any,
        y0: torch.Tensor | Sequence[float],
        B: torch.Tensor | Sequence[Sequence[float]],
        *,
        ambient_shape: Sequence[int] | None = None,
        orthogonality_tolerance: float | None = None,
    ) -> None:
        basis = B if isinstance(B, torch.Tensor) else torch.as_tensor(B)
        if basis.ndim != 2 or basis.shape[1] == 0:
            raise ValueError("B must have shape (ambient_dimension, positive_rank)")
        if not (basis.dtype.is_floating_point or basis.dtype.is_complex):
            basis = basis.to(dtype=torch.get_default_dtype())
        if basis.dtype.is_complex:
            raise TypeError("complex-valued charts are not supported")
        if not bool(torch.isfinite(basis).all()):
            raise ValueError("B must contain only finite values")

        base = torch.as_tensor(y0, device=basis.device, dtype=basis.dtype)
        inferred_shape = tuple(int(value) for value in base.shape)
        base = base.reshape(-1)
        if base.numel() != basis.shape[0]:
            raise ValueError("y0 and B must have the same ambient dimension")
        if not bool(torch.isfinite(base).all()):
            raise ValueError("y0 must contain only finite values")

        if ambient_shape is None:
            point_shape = inferred_shape if len(inferred_shape) > 1 else (base.numel(),)
        else:
            point_shape = tuple(int(value) for value in ambient_shape)
        if not point_shape or any(value <= 0 for value in point_shape):
            raise ValueError("ambient_shape must contain positive dimensions")
        if math.prod(point_shape) != base.numel():
            raise ValueError("ambient_shape does not match the ambient dimension")

        rank = int(basis.shape[1])
        identity = torch.eye(rank, device=basis.device, dtype=basis.dtype)
        orthogonality_error = torch.linalg.vector_norm(basis.mT @ basis - identity)
        if orthogonality_tolerance is None:
            tolerance = max(
                1e-10,
                100.0 * torch.finfo(basis.dtype).eps * rank,
            )
        else:
            tolerance = float(orthogonality_tolerance)
            if not math.isfinite(tolerance) or tolerance < 0.0:
                raise ValueError(
                    "orthogonality_tolerance must be finite and nonnegative"
                )
        if float(orthogonality_error) > tolerance:
            raise ValueError(
                "the columns of B must be Euclidean orthonormal "
                f"(error={float(orthogonality_error):.3e}, "
                f"tolerance={tolerance:.3e})"
            )

        self.diffeomorphism = diffeomorphism
        self.y0 = base.detach().clone()
        self.B = basis.detach().clone()
        self.ambient_shape = point_shape
        self.basis_orthogonality_error = float(orthogonality_error)
        self.basis_orthogonality_tolerance = tolerance

    @property
    def ambient_dimension(self) -> int:
        return int(self.B.shape[0])

    @property
    def manifold_dimension(self) -> int:
        return int(self.B.shape[1])

    @property
    def device(self) -> torch.device:
        return self.B.device

    @property
    def dtype(self) -> torch.dtype:
        return self.B.dtype

    def coordinates(
        self, value: torch.Tensor | Sequence[float]
    ) -> torch.Tensor:
        z = torch.as_tensor(value, device=self.device, dtype=self.dtype).reshape(-1)
        if z.numel() != self.manifold_dimension:
            raise ValueError(
                f"coordinates must have {self.manifold_dimension} entries; "
                f"received {z.numel()}"
            )
        return z

    def latent(self, z: torch.Tensor | Sequence[float]) -> torch.Tensor:
        return self.y0 + self.B @ self.coordinates(z)

    def _decode_batch(self, latent_flat: torch.Tensor) -> torch.Tensor:
        if latent_flat.ndim != 2 or latent_flat.shape[1] != self.ambient_dimension:
            raise ValueError("latent batch must have shape (batch, ambient_dimension)")
        batch_size = int(latent_flat.shape[0])
        decoded = self.diffeomorphism.inverse(
            latent_flat.reshape(batch_size, *self.ambient_shape)
        )
        if not isinstance(decoded, torch.Tensor):
            raise TypeError("diffeomorphism.inverse must return a torch.Tensor")
        if decoded.numel() != batch_size * self.ambient_dimension:
            raise ValueError("diffeomorphism.inverse changed the ambient dimension")
        return decoded.reshape(batch_size, self.ambient_dimension)

    def _encode_batch(self, point_flat: torch.Tensor) -> torch.Tensor:
        if point_flat.ndim != 2 or point_flat.shape[1] != self.ambient_dimension:
            raise ValueError("point batch must have shape (batch, ambient_dimension)")
        batch_size = int(point_flat.shape[0])
        encoded = self.diffeomorphism.forward(
            point_flat.reshape(batch_size, *self.ambient_shape)
        )
        if not isinstance(encoded, torch.Tensor):
            raise TypeError("diffeomorphism.forward must return a torch.Tensor")
        if encoded.numel() != batch_size * self.ambient_dimension:
            raise ValueError("diffeomorphism.forward changed the ambient dimension")
        return encoded.reshape(batch_size, self.ambient_dimension)

    def x(self, z: torch.Tensor | Sequence[float]) -> torch.Tensor:
        """Return the flattened chart point while preserving autograd."""

        return self._decode_batch(self.latent(z).unsqueeze(0))[0]

    def x_point(self, z: torch.Tensor | Sequence[float]) -> torch.Tensor:
        """Return the chart point in the diffeomorphism's unbatched shape."""

        return self.x(z).reshape(self.ambient_shape)

    def frame(
        self,
        z: torch.Tensor | Sequence[float],
        *,
        create_graph: bool = False,
    ) -> torch.Tensor:
        r"""Return ``U(z)=D psi_(y0+Bz) B`` without a dense ambient Jacobian."""

        latent = self.latent(z)
        latent_batch = latent.unsqueeze(0).expand(
            self.manifold_dimension, self.ambient_dimension
        ).clone()
        basis_batch = self.B.mT.contiguous()
        _, tangent_batch = torch.autograd.functional.jvp(
            self._decode_batch,
            latent_batch,
            basis_batch,
            create_graph=create_graph,
            strict=True,
        )
        return tangent_batch.mT

    def gram_l2(
        self,
        z: torch.Tensor | Sequence[float],
        *,
        create_graph: bool = False,
    ) -> torch.Tensor:
        U = self.frame(z, create_graph=create_graph)
        return U.mT @ U

    def directional_first_second(
        self,
        z: torch.Tensor | Sequence[float],
        direction: torch.Tensor | Sequence[float],
        *,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Return ``Dx(z)[a]`` and ``D2x(z)[a,a]`` using nested JVPs."""

        value = self.coordinates(z)
        a = self.coordinates(direction)

        def first(argument: torch.Tensor) -> torch.Tensor:
            _, tangent = torch.autograd.functional.jvp(
                self.x,
                argument,
                a,
                create_graph=True,
                strict=True,
            )
            return tangent

        first_value, second_value = torch.autograd.functional.jvp(
            first,
            value,
            a,
            create_graph=create_graph,
            # A vanishing second derivative is valid for an affine decoder.
            strict=False,
        )
        return first_value, second_value

    def iso_correction(
        self,
        z: torch.Tensor | Sequence[float],
        direction: torch.Tensor | Sequence[float],
        *,
        speed_tolerance: float = 0.0,
        create_graph: bool = False,
    ) -> torch.Tensor:
        r"""Return ``<D2x[a,a], Dx[a]> / ||Dx[a]||^2`` and set ``c(0)=0``."""

        if not math.isfinite(float(speed_tolerance)) or speed_tolerance < 0.0:
            raise ValueError("speed_tolerance must be finite and nonnegative")
        a = self.coordinates(direction)
        if float(torch.linalg.vector_norm(a).detach()) == 0.0:
            return torch.zeros((), device=self.device, dtype=self.dtype)
        first, second = self.directional_first_second(
            z, a, create_graph=create_graph
        )
        speed_squared = torch.dot(first, first)
        if (
            not bool(torch.isfinite(speed_squared))
            or float(speed_squared.detach()) <= speed_tolerance
        ):
            raise RuntimeError(
                "the chart is not immersed in the requested direction"
            )
        return torch.dot(second, first) / speed_squared

    def project_point_to_coordinates(
        self, point: torch.Tensor | Sequence[float]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode and orthogonally project one point onto the affine latent plane."""

        value = torch.as_tensor(point, device=self.device, dtype=self.dtype).reshape(
            1, self.ambient_dimension
        )
        latent = self._encode_batch(value)[0]
        displacement = latent - self.y0
        z = self.B.mT @ displacement
        residual = displacement - self.B @ z
        return z, residual

    def discrete_ray_length(
        self,
        z: torch.Tensor | Sequence[float],
        direction: torch.Tensor | Sequence[float],
        scale: float,
        *,
        num_intervals: int = 50,
    ) -> torch.Tensor:
        r"""Return the released chordal L2 length along ``x(z+t a)``."""

        if isinstance(num_intervals, bool) or not isinstance(num_intervals, int):
            raise ValueError("num_intervals must be a positive integer")
        if num_intervals <= 0:
            raise ValueError("num_intervals must be a positive integer")
        scale_value = float(scale)
        if not math.isfinite(scale_value) or scale_value < 0.0:
            raise ValueError("scale must be finite and nonnegative")

        value = self.coordinates(z)
        a = self.coordinates(direction)
        parameters = torch.linspace(
            0.0,
            scale_value,
            num_intervals + 1,
            device=self.device,
            dtype=self.dtype,
        )
        coordinate_path = value.unsqueeze(0) + parameters.unsqueeze(1) * a.unsqueeze(0)
        latent_path = self.y0.unsqueeze(0) + coordinate_path @ self.B.mT
        point_path = self._decode_batch(latent_path)
        increments = point_path[1:] - point_path[:-1]
        return torch.linalg.vector_norm(increments, dim=1).sum()

    def iso_exp(
        self,
        z: torch.Tensor | Sequence[float],
        direction: torch.Tensor | Sequence[float],
        settings: IsoExpSettings | None = None,
        *,
        point_at_z: torch.Tensor | None = None,
        frame_at_z: torch.Tensor | None = None,
    ) -> IsoExpResult:
        r"""Apply the official doubling/bisection rule in stable chart coordinates.

        The target is the ambient L2 norm of the initial tangent ``U(z) a``.
        The endpoint is decoded directly from ``z + lambda a``; it is never
        recovered by re-encoding a numerically drifted ambient endpoint.
        """

        settings = IsoExpSettings() if settings is None else settings
        if not isinstance(settings, IsoExpSettings):
            raise TypeError("settings must be an IsoExpSettings instance")

        value = self.coordinates(z).detach()
        a = self.coordinates(direction).detach()
        if point_at_z is None:
            point = self.x(value).detach()
        else:
            point = torch.as_tensor(point_at_z)
            if point.shape != (self.ambient_dimension,):
                raise ValueError(
                    "point_at_z must have shape (ambient_dimension,)"
                )
            if point.device != self.device or point.dtype != self.dtype:
                raise ValueError("point_at_z must match the chart device and dtype")
            if not bool(torch.isfinite(point).all()):
                raise ValueError("point_at_z must be finite")
            point = point.detach()
        direction_norm = float(torch.linalg.vector_norm(a))
        doublings = 0
        bisections = 0

        def failure(message: str) -> IsoExpFailure:
            return IsoExpFailure(
                message,
                num_doublings=doublings,
                num_bisections=bisections,
            )

        effective_residual_tolerance = max(
            settings.relative_length_tolerance,
            100.0 * torch.finfo(self.dtype).eps,
        )

        if direction_norm == 0.0:
            return IsoExpResult(
                z_next=value.clone(),
                x_next=point.clone(),
                lambda_estimate=0.0,
                ambient_step_norm=0.0,
                iso_length_target=0.0,
                iso_length_achieved=0.0,
                iso_length_relative_residual=0.0,
                iso_length_residual_tolerance=effective_residual_tolerance,
                num_doublings=0,
                num_bisections=0,
                bracket_width=0.0,
                latent_subspace_residual=0.0,
                coordinate_off_direction_residual=0.0,
            )

        if frame_at_z is None:
            with torch.enable_grad():
                frame = self.frame(value, create_graph=False)
        else:
            frame = torch.as_tensor(frame_at_z)
            if frame.shape != (
                self.ambient_dimension,
                self.manifold_dimension,
            ):
                raise ValueError(
                    "frame_at_z must have shape "
                    "(ambient_dimension, manifold_dimension)"
                )
            if frame.device != self.device or frame.dtype != self.dtype:
                raise ValueError("frame_at_z must match the chart device and dtype")
            if not bool(torch.isfinite(frame).all()):
                raise ValueError("frame_at_z must be finite")
            frame = frame.detach()
        tangent = frame @ a
        target_length_tensor = torch.linalg.vector_norm(tangent).detach()
        target_length = float(target_length_tensor)
        if not math.isfinite(target_length):
            raise failure("the iso-exp target length is non-finite")
        if target_length <= settings.speed_tolerance:
            raise failure(
                "the chart is not immersed in the requested iso-exp direction"
            )

        lower = 0.0
        upper = min(1.0, settings.max_scale)
        with torch.no_grad():
            if settings.scalar_search_mode == "residual":
                # Same native chord oracle and tolerance as legacy. A small
                # bracket is diagnostic only; success requires a passing sample.
                best: tuple[float, float, float] | None = None

                def measure(scale: float) -> float:
                    nonlocal best
                    length = float(self.discrete_ray_length(
                        value, a, scale, num_intervals=settings.num_intervals,
                    ))
                    if not math.isfinite(length):
                        raise failure("the iso-exp discrete length is non-finite")
                    residual = abs(length - target_length) / target_length
                    if not math.isfinite(residual):
                        raise failure("the iso-exp length residual is non-finite")
                    if best is None or residual < best[0]:
                        best = (residual, scale, length)
                    return length

                def certified() -> bool:
                    return best is not None and best[0] <= effective_residual_tolerance

                upper_length = measure(upper)
                while not certified() and upper_length < target_length:
                    if doublings >= settings.max_doublings or upper >= settings.max_scale:
                        raise failure(
                            "the iso-exp target length was not bracketed before "
                            "the doubling or maximum-scale limit"
                        )
                    next_upper = min(2.0 * upper, settings.max_scale)
                    if next_upper <= upper:
                        raise failure("the iso-exp scale bracket stopped growing")
                    lower = upper
                    upper = next_upper
                    doublings += 1
                    upper_length = measure(upper)

                while not certified() and bisections < settings.max_bisections:
                    midpoint = 0.5 * (lower + upper)
                    if midpoint == lower or midpoint == upper:
                        raise failure(
                            "the iso-exp length accuracy is unattainable at "
                            f"scalar precision; best residual={best[0]:.9g}"
                        )
                    bisections += 1
                    midpoint_length = measure(midpoint)
                    if midpoint_length < target_length:
                        lower = midpoint
                    else:
                        upper = midpoint

                if not certified():
                    raise failure(
                        "the iso-exp length residual was not certified within "
                        f"the bisection limit; best residual={best[0]:.9g}"
                    )
                assert best is not None
                scale = best[1]
                # Fresh verification is shared with the legacy final predicate.
                # Never replace a passing evaluated scale with a final midpoint.
                achieved_length = float(self.discrete_ray_length(
                    value, a, scale, num_intervals=settings.num_intervals,
                ))
                z_next = value + scale * a
                x_next = self.x(z_next)
            else:
                upper_length_tensor = self.discrete_ray_length(
                    value,
                    a,
                    upper,
                    num_intervals=settings.num_intervals,
                )
                upper_length = float(upper_length_tensor)
                if not math.isfinite(upper_length):
                    raise failure(
                        "the iso-exp path length is non-finite during bracketing"
                    )

                while upper_length < target_length:
                    if doublings >= settings.max_doublings or upper >= settings.max_scale:
                        raise failure(
                            "the iso-exp scale could not be bracketed within the "
                            "configured limits"
                        )
                    next_upper = min(2.0 * upper, settings.max_scale)
                    if next_upper <= upper:
                        raise failure("the iso-exp scale bracket stopped growing")
                    upper = next_upper
                    doublings += 1
                    upper_length_tensor = self.discrete_ray_length(
                        value,
                        a,
                        upper,
                        num_intervals=settings.num_intervals,
                    )
                    upper_length = float(upper_length_tensor)
                    if not math.isfinite(upper_length):
                        raise failure(
                            "the iso-exp path length is non-finite during bracketing"
                        )

                while (
                    upper - lower > settings.scale_tolerance
                    and bisections < settings.max_bisections
                ):
                    midpoint = 0.5 * (lower + upper)
                    bisections += 1
                    midpoint_length_tensor = self.discrete_ray_length(
                        value,
                        a,
                        midpoint,
                        num_intervals=settings.num_intervals,
                    )
                    midpoint_length = float(midpoint_length_tensor)
                    if not math.isfinite(midpoint_length):
                        raise failure(
                            "the iso-exp path length is non-finite during bisection"
                        )
                    if midpoint_length < target_length:
                        lower = midpoint
                    else:
                        upper = midpoint

                if upper - lower > settings.scale_tolerance:
                    raise failure(
                        "the iso-exp bisection limit was reached before the scale "
                        "tolerance"
                    )

                scale = 0.5 * (lower + upper)
                achieved_length_tensor = self.discrete_ray_length(
                    value,
                    a,
                    scale,
                    num_intervals=settings.num_intervals,
                )
                achieved_length = float(achieved_length_tensor)
                z_next = value + scale * a
                x_next = self.x(z_next)

        relative_residual = abs(achieved_length - target_length) / target_length
        if not math.isfinite(relative_residual):
            raise failure("the iso-exp length residual is non-finite")
        if relative_residual > effective_residual_tolerance:
            raise failure(
                "the iso-exp scale failed its discrete-length residual check "
                f"({relative_residual:.3e} > "
                f"{effective_residual_tolerance:.3e})"
            )

        return IsoExpResult(
            z_next=z_next.detach(),
            x_next=x_next.detach(),
            lambda_estimate=scale,
            ambient_step_norm=float(torch.linalg.vector_norm(x_next - point)),
            iso_length_target=target_length,
            iso_length_achieved=achieved_length,
            iso_length_relative_residual=relative_residual,
            iso_length_residual_tolerance=effective_residual_tolerance,
            num_doublings=doublings,
            num_bisections=bisections,
            bracket_width=upper - lower,
            # Both are exact by construction; no ambient endpoint is re-encoded.
            latent_subspace_residual=0.0,
            coordinate_off_direction_residual=0.0,
        )


__all__ = [
    "IsoExpFailure",
    "IsoExpResult",
    "IsoExpSettings",
    "MNISTPullbackAffineSubspace",
]
