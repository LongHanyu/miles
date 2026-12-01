"""Wrap DModel's native optimizer builder with Miles-owned CPU-state offload."""

from __future__ import annotations

from types import FunctionType, SimpleNamespace
from typing import Any

import torch
from dmodel.training.optimizer import create_optimizer_and_scheduler as _native_create_optimizer_and_scheduler
from dmodel.training.optimizer.muon import MuonWithStackedExperts
from torch.distributed.tensor import DTensor

from .muon_offload import GPUOptimizerOffload
from .offload import OffloadAdamW


class _StagedMuon(MuonWithStackedExperts):
    """Subclass of DModel's native Muon adding staged bucket updates and offload dispatch."""

    offload_policy = None
    _staged_coefficient_type: str | None = None

    def _coefficient_type_for(self, param: Any) -> Any:
        if self._staged_coefficient_type is not None:
            return self._staged_coefficient_type
        return super()._coefficient_type_for(param)

    @torch.no_grad()
    def step_staged_bucket(self, group, params, grads, buffers):
        previous_coeff = self._staged_coefficient_type
        self._staged_coefficient_type = group["coefficient_type"]
        try:
            if params[0].ndim == 2:
                self._step_2d(group, params, grads, buffers)
            else:
                self._step_3d(group, list(zip(params, grads, buffers, strict=True)))
        finally:
            self._staged_coefficient_type = previous_coeff
            self._2d_plan_cache.clear()
            self._owner_execution_plans.clear()
            self._owner_arenas.clear()
            self._packed_tables.clear()
            self._writeback_pointer_tables.clear()
            self.owner_workspace_bytes = 0

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        if self.offload_policy is not None:
            return self.offload_policy.step(closure)
        return super().step(closure)


def _offload_factory():
    # Supply offload-aware leaf constructors before PyTorch wraps step() for hooks and LR tracking.
    native = _native_create_optimizer_and_scheduler
    constructors = {
        "optim": SimpleNamespace(AdamW=OffloadAdamW),
        "MuonWithStackedExperts": _StagedMuon,
    }
    return FunctionType(native.__code__, native.__globals__ | constructors, native.__name__, native.__defaults__)


def _patch_muon_fallback_redistribute() -> None:
    """Ensure DTensor fallback updates match parameter placements on DModel dev."""
    import dmodel.training.optimizer.muon as muon_mod

    if getattr(muon_mod, "_miles_dtensor_fallback_patched", False):
        return
    orig_ns = muon_mod._ns_orthogonalize

    def _ns_with_placement(G, *args, **kwargs):
        out = orig_ns(G, *args, **kwargs)
        if isinstance(G, DTensor) and isinstance(out, DTensor) and out.placements != G.placements:
            out = out.redistribute(device_mesh=G.device_mesh, placements=G.placements)
        return out

    muon_mod._ns_orthogonalize = _ns_with_placement
    muon_mod._miles_dtensor_fallback_patched = True


def create_dmodel_optimizer_and_scheduler(
    model,
    config,
    foreach: bool = False,
    parallelism_config=None,
    total_steps: int | None = None,
    *,
    cpu_state_bucket_bytes: int | None = None,
    muon_prefetch: bool = False,
):
    """Create DModel optimizer/scheduler and attach Miles CPU-state offload when requested."""
    _patch_muon_fallback_redistribute()
    factory = _native_create_optimizer_and_scheduler if cpu_state_bucket_bytes is None else _offload_factory()
    optimizer, scheduler = factory(
        model=model,
        config=config,
        foreach=foreach,
        parallelism_config=parallelism_config,
        total_steps=total_steps,
    )
    if cpu_state_bucket_bytes is not None:
        GPUOptimizerOffload(
            optimizer,
            max_bucket_bytes=cpu_state_bucket_bytes,
            muon_prefetch=muon_prefetch,
        ).install()
    return optimizer, scheduler
