"""Vault-local derivative compatibility for the released MNIST flow.

The pinned Iso-Riem-Opt checkout remains byte-identical.  The official model is
deep-copied for the rank-20 chart, then only its released ``TanhActivation``
instances receive an instance-bound forward method with a derivative-safe
polynomial basis.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from types import MethodType
from typing import Any

import torch


SAFE_TANH_POWER_COMPATIBILITY_ID = "vault_safe_tanh_power_recurrence_v1"
RELEASED_TANH_ACTIVATION_MODULE = "src.nn.module.activation.tanh"
RELEASED_TANH_ACTIVATION_NAME = "TanhActivation"
RELEASED_MNIST_TANH_ACTIVATIONS = 12
RELEASED_MNIST_TANH_ORDER = 6
_COMPATIBILITY_MARKER = "_irn_safe_tanh_power_compatibility_id"


@dataclass(frozen=True)
class ChartCompatibilityReport:
    """Auditable description of the chart-only derivative compatibility."""

    identifier: str
    activation_count: int
    activation_orders: tuple[int, ...]
    newly_installed: int
    already_installed: int
    official_checkout_modified: bool = False
    forward_values_preserved: bool = True
    derivative_basis: str = "multiplication_recurrence"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _power_basis_with_safe_derivatives(
    value: torch.Tensor,
    order: int,
) -> torch.Tensor:
    """Return released monomial values with recurrence-based derivatives.

    ``torch.autograd.functional.jvp`` differentiates ``u ** 0`` as NaN at
    ``u=0`` and can also produce NaNs in nested derivatives of positive powers.
    The straight-through expression below keeps the released ``torch.pow``
    values bit-for-bit while routing every derivative through multiplication.
    """

    if isinstance(order, bool) or not isinstance(order, int) or order < 0:
        raise ValueError("order must be a nonnegative integer")
    powers = torch.arange(order + 1, device=value.device)
    released = value.unsqueeze(-1) ** powers
    recurrence_terms = [torch.ones_like(value)]
    for _ in range(order):
        recurrence_terms.append(recurrence_terms[-1] * value)
    safe = torch.stack(recurrence_terms, dim=-1)
    return released.detach() + (safe - safe.detach())


def _safe_tanh_activation_forward(module: Any, x: torch.Tensor) -> torch.Tensor:
    """Drop-in forward method for the released ``TanhActivation`` instance."""

    basis = _power_basis_with_safe_derivatives(torch.tanh(x), int(module.order))
    if x.dim() == 2:
        coefficients = module.coefficients
    elif x.dim() == 4:
        if int(x.shape[1]) != int(module.d):
            raise ValueError("activation channel dimension changed")
        coefficients = module.coefficients.view(
            int(module.d), 1, 1, int(module.order) + 1
        )
    else:
        raise ValueError("Input must be 2D (vector) or 4D (image)")
    return torch.sum(coefficients * basis, dim=-1)


def _is_released_tanh_activation(module: Any) -> bool:
    cls = type(module)
    return (
        cls.__module__ == RELEASED_TANH_ACTIVATION_MODULE
        and cls.__name__ == RELEASED_TANH_ACTIVATION_NAME
        and hasattr(module, "coefficients")
        and hasattr(module, "d")
        and hasattr(module, "order")
    )


def install_safe_tanh_power_compatibility(
    diffeomorphism: Any,
    *,
    expected_activation_count: int = RELEASED_MNIST_TANH_ACTIVATIONS,
    expected_order: int = RELEASED_MNIST_TANH_ORDER,
) -> ChartCompatibilityReport:
    """Install the safe forward method on matching instances, idempotently."""

    if not hasattr(diffeomorphism, "modules"):
        raise TypeError("the released diffeomorphism must be a torch module")
    matched: list[Any] = [
        module
        for module in diffeomorphism.modules()
        if _is_released_tanh_activation(module)
    ]
    if len(matched) != expected_activation_count:
        raise RuntimeError(
            "released MNIST activation count changed "
            f"({len(matched)} != {expected_activation_count})"
        )
    orders = tuple(int(module.order) for module in matched)
    if any(order != expected_order for order in orders):
        raise RuntimeError(
            "released MNIST activation order changed "
            f"({orders!r}; expected only {expected_order})"
        )

    installed = 0
    already_installed = 0
    for module in matched:
        marker = getattr(module, _COMPATIBILITY_MARKER, None)
        if marker == SAFE_TANH_POWER_COMPATIBILITY_ID:
            already_installed += 1
            continue
        if marker is not None:
            raise RuntimeError(f"unexpected activation compatibility marker {marker!r}")
        module.forward = MethodType(_safe_tanh_activation_forward, module)
        setattr(
            module,
            _COMPATIBILITY_MARKER,
            SAFE_TANH_POWER_COMPATIBILITY_ID,
        )
        installed += 1

    return ChartCompatibilityReport(
        identifier=SAFE_TANH_POWER_COMPATIBILITY_ID,
        activation_count=len(matched),
        activation_orders=orders,
        newly_installed=installed,
        already_installed=already_installed,
    )


def clone_chart_diffeomorphism(
    official_diffeomorphism: Any,
) -> tuple[Any, ChartCompatibilityReport]:
    """Return a chart-only compatible clone of the raw official model."""

    chart_diffeomorphism = copy.deepcopy(official_diffeomorphism)
    report = install_safe_tanh_power_compatibility(chart_diffeomorphism)
    return chart_diffeomorphism, report


__all__ = [
    "ChartCompatibilityReport",
    "RELEASED_MNIST_TANH_ACTIVATIONS",
    "RELEASED_MNIST_TANH_ORDER",
    "SAFE_TANH_POWER_COMPATIBILITY_ID",
    "clone_chart_diffeomorphism",
    "install_safe_tanh_power_compatibility",
]
