"""Centralized runtime adapters enabling unmodified DModel `dev` under Miles RL."""

from __future__ import annotations

from .deepseek_v4_adapter import install_canonical_deepseek_v4_adapter
from .dev_compat import install_dmodel_dev_compat
from .streaming_ep import install_streaming_ep_bounded_rows
from .triton_mhc import install_triton_mhc_int64_offsets

_INSTALLED = False


def apply_dmodel_dev_patches() -> None:
    """Idempotently install all Miles-owned compatibility adapters for DModel `dev`."""
    global _INSTALLED
    if _INSTALLED:
        return
    install_dmodel_dev_compat()
    install_canonical_deepseek_v4_adapter()
    install_streaming_ep_bounded_rows()
    install_triton_mhc_int64_offsets()
    _INSTALLED = True


__all__ = ["apply_dmodel_dev_patches"]
