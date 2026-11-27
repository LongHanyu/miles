"""Promote Triton mHC row offsets to int64 on DModel `dev` for long packed RL batches."""

from __future__ import annotations

import logging
from triton.runtime.jit import JITFunction

logger = logging.getLogger(__name__)

_PATCHED_KERNELS = (
    "_proj_rms_fwd_kernel",
    "_reduce_compute_h_fwd_kernel",
    "_compute_h_bwd_kernel",
    "_proj_bwd_input_kernel",
    "_proj_bwd_weight_kernel",
    "_h_aggregate_fwd_kernel",
    "_h_aggregate_bwd_hidden_kernel",
    "_h_aggregate_bwd_pre_kernel",
    "_h_post_bda_fwd_kernel",
    "_h_post_bda_bwd_streams_kernel",
    "_h_post_bda_bwd_weights_kernel",
)

_REPLACEMENTS = (
    (
        "row_offsets = row_block * BLOCK_M + tl.arange(0, BLOCK_M)",
        "row_offsets = (row_block * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)",
    ),
    (
        "row_offsets = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)",
        "row_offsets = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)",
    ),
    (
        "row_offsets = block_id * BLOCK_M + tl.arange(0, BLOCK_M)",
        "row_offsets = (block_id * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)",
    ),
    (
        "row_offsets = row_start + tl.arange(0, BLOCK_M)",
        "row_offsets = (row_start + tl.arange(0, BLOCK_M)).to(tl.int64)",
    ),
    (
        "row = tl.program_id(0)",
        "row = tl.program_id(0).to(tl.int64)",
    ),
)


def install_triton_mhc_int64_offsets() -> None:
    """Re-exec DModel's triton_mhc kernels with int64 row offsets if `dev` still uses int32."""
    try:
        import dmodel.models.layers.kernel.triton_mhc as mhc_mod
    except ImportError:
        return

    if getattr(mhc_mod, "_miles_int64_offsets_patched", False):
        return

    for name in _PATCHED_KERNELS:
        kernel = getattr(mhc_mod, name)
        jit = kernel if isinstance(kernel, JITFunction) else kernel.fn
        source = jit.src
        for old, new in _REPLACEMENTS:
            if old in source:
                jit._unsafe_update_src(source.replace(old, new))
                break
    mhc_mod._miles_int64_offsets_patched = True
