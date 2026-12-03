"""Small compatibility shims bridging DModel `dev` with Miles' runtime environment."""

from __future__ import annotations

import fcntl
import inspect
import logging
import os
import sys
import threading

logger = logging.getLogger(__name__)
_EXTENSION_BUILD_LOCKS: dict[str, threading.Lock] = {}
_EXTENSION_LOCKS_GUARD = threading.Lock()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_EXTENSION_BUILD_LOCKS.clear)


def _patch_compiled_autograd_import() -> None:
    """Restore `_fsdp_common.compiled_autograd_enabled` on newer PyTorch if DModel `dev` expects it."""
    import torch.distributed.fsdp._fully_shard._fsdp_common as fsdp_common

    if hasattr(fsdp_common, "compiled_autograd_enabled"):
        return

    def _compiled_autograd_enabled() -> bool:
        from torch._dynamo import compiled_autograd

        return bool(compiled_autograd.compiled_autograd_enabled)

    fsdp_common.compiled_autograd_enabled = _compiled_autograd_enabled


def _patch_strided_shard_offset_mode() -> None:
    """Bridge `_StridedShard._local_shard_size_and_offset(return_first_offset=False)` on newer PyTorch."""
    try:
        from torch.distributed.tensor.placement_types import _StridedShard, _StridedShardOffsetMode
    except ImportError:
        return

    sig = inspect.signature(_StridedShard._local_shard_size_and_offset)
    if "return_first_offset" in sig.parameters or getattr(_StridedShard, "_miles_offset_compat", False):
        return

    orig = _StridedShard._local_shard_size_and_offset

    def _compat(self, *args, **kwargs):
        if "return_first_offset" in kwargs:
            return_first = kwargs.pop("return_first_offset")
            if not return_first and "offset_mode" not in kwargs:
                kwargs["offset_mode"] = _StridedShardOffsetMode.ALL
        return orig(self, *args, **kwargs)

    _StridedShard._local_shard_size_and_offset = _compat
    _StridedShard._miles_offset_compat = True


def _patch_extension_loader_lockf() -> None:
    """Serialize cross-node CUDA extension builds with threading.Lock + fcntl.lockf."""
    import dmodel.kernels.cuda.extension.loader as ext_loader

    if getattr(ext_loader, "_miles_lockf_patched", False) or hasattr(ext_loader, "_build_locks"):
        return

    orig_load = ext_loader.load

    def _load_with_lockf(spec, *, mode=None):
        effective_mode = mode or os.environ.get("DMODEL_CUDA_BUILD_MODE", "auto")
        if effective_mode == "prebuilt" or (effective_mode == "auto" and not ext_loader._build_inputs_available(spec)):
            return orig_load(spec, mode=mode)
        # Distinct specializations share spec.name. Match the native manifest
        # identity so those builds can proceed concurrently across ranks.
        _, key = ext_loader.build_identity(spec)
        cache = ext_loader.cache_directory()
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"{spec.name}_{key}.miles-build.lock"
        with _EXTENSION_LOCKS_GUARD:
            thread_lock = _EXTENSION_BUILD_LOCKS.setdefault(str(path), threading.Lock())
        with thread_lock, path.open("a") as handle:
            fcntl.lockf(handle, fcntl.LOCK_EX)
            return orig_load(spec, mode=mode)

    # Kernel modules may already have captured the public load function.
    # Later imports get the wrapped function from these same export modules.
    for name, module in tuple(sys.modules.items()):
        if module is not None and name.startswith("dmodel.") and vars(module).get("load") is orig_load:
            module.load = _load_with_lockf
    ext_loader._miles_lockf_patched = True


def install_dmodel_dev_compat() -> None:
    _patch_compiled_autograd_import()
    _patch_strided_shard_offset_mode()
    _patch_extension_loader_lockf()
