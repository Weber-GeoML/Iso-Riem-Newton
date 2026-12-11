"""The fixed identity-observation MNIST denoising objective."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MNISTDenoisingProblem:
    r"""Minimize :math:`\tfrac12\|x-b\|_2^2` on a learned submanifold.

    ``clean`` is optional and is used only for retrospective image-quality
    diagnostics.  It is never consulted by a line search, switch, or stopping
    rule.
    """

    b: torch.Tensor
    clean: torch.Tensor | None = None

    def __post_init__(self) -> None:
        datum = self.b.reshape(-1)
        if not bool(torch.isfinite(datum).all()):
            raise ValueError("the noisy datum contains non-finite values")
        object.__setattr__(self, "b", datum)

        if self.clean is not None:
            clean = self.clean.to(device=datum.device, dtype=datum.dtype).reshape(-1)
            if clean.shape != datum.shape:
                raise ValueError("clean and noisy images must have the same size")
            if not bool(torch.isfinite(clean).all()):
                raise ValueError("the clean image contains non-finite values")
            object.__setattr__(self, "clean", clean)

    @property
    def ambient_dimension(self) -> int:
        return int(self.b.numel())

    def ambient_gradient(self, x: torch.Tensor) -> torch.Tensor:
        value = x.reshape(-1)
        if value.shape != self.b.shape:
            raise ValueError(
                f"x has {value.numel()} entries; expected {self.ambient_dimension}"
            )
        return value - self.b

    def objective(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.ambient_gradient(x)
        return 0.5 * torch.dot(residual, residual)

    def clean_rmse(self, x: torch.Tensor) -> float | None:
        if self.clean is None:
            return None
        difference = x.reshape(-1) - self.clean
        return float(torch.sqrt(torch.mean(difference.square())).detach())

