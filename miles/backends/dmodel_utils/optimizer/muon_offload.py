"""Bounded CUDA updates using DModel's native Muon and AdamW mathematics."""

from __future__ import annotations

from math import ceil, prod

import torch
from dmodel.training.optimizer.combined import CombinedOptimizer
from dmodel.training.optimizer.muon import MuonWithStackedExperts, _matrix_dim_shard_info_3d
from torch.distributed.tensor import DTensor, Shard

from .muon_prefetch import aligned_offset, prefetch_muon_buckets
from .offload import GPUAdamWOffload, GPUStateTransfer, _local, host_zeros_like


def _max_local_numel(parameter: torch.Tensor) -> int:
    """Identical bucket boundaries on every rank, including uneven row shards."""
    shape = list(parameter.shape)
    if isinstance(parameter, DTensor):
        for dimension, placement in enumerate(parameter.placements):
            if isinstance(placement, Shard):
                shape[placement.dim] = ceil(shape[placement.dim] / parameter.device_mesh.size(dimension))
    return prod(shape)


def _staged_element_bytes(targets) -> int:
    return sum(t.element_size() for t in targets if _local(t).device.type == "cpu")


class GPUMuonOffload(GPUStateTransfer):
    """Keep native CPU momentum and stage bounded buckets onto CUDA per update."""

    def __init__(self, optimizer: MuonWithStackedExperts, max_bucket_bytes: int = 512 << 20, *, prefetch: bool = False):
        super().__init__(max_bucket_bytes)
        self.optimizer = optimizer
        self.prefetch = prefetch
        self.slot_bytes = max_bucket_bytes // 2 if prefetch else max_bucket_bytes
        self.transfer_streams = {}

    def initialize_host_state(self, group, parameter):
        state = self.optimizer.state[parameter]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = host_zeros_like(parameter, pin_memory=self.prefetch)

    def _momentum(self, parameter):
        state = self.optimizer.state[parameter]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = host_zeros_like(parameter.grad, pin_memory=self.prefetch)
        buffer = state["momentum_buffer"]
        if self.prefetch and _local(buffer).numel() and not _local(buffer).is_pinned():
            pinned = host_zeros_like(buffer, pin_memory=True)
            _local(pinned).copy_(_local(buffer))
            state["momentum_buffer"] = pinned
            buffer = pinned
        return buffer

    def _update_staged(self, group, staged):
        params, grads, buffers = staged[::3], staged[1::3], staged[2::3]
        self.optimizer.step_staged_bucket(group, params, grads, buffers)
        return params, buffers

    def _update_bucket(self, group, targets):
        staged = self._stage([value for triple in targets for value in triple])
        shadows, buffers = self._update_staged(group, staged)
        for (parameter, _grad, buffer), shadow, updated in zip(targets, shadows, buffers, strict=True):
            self._writeback(parameter, shadow)
            self._writeback(buffer, updated)

    def _dense_buckets(self, group, parameters, emit):
        targets, size = [], 0
        for parameter in parameters:
            buffer = self._momentum(parameter)
            triple = (parameter, parameter.grad, buffer)
            required = _max_local_numel(parameter) * _staged_element_bytes(triple)
            if required > self.max_bucket_bytes:
                raise ValueError(f"Dense matrix shard exceeds GPU staging bucket: {required}")
            if self.prefetch:
                size = aligned_offset(size)
            if targets and size + required > self.slot_bytes:
                emit(group, targets)
                targets, size = [], 0
            targets.append(triple)
            size += required
        if targets:
            emit(group, targets)

    def _expert_buckets(self, group, parameter, emit):
        buffer = self._momentum(parameter)
        if _matrix_dim_shard_info_3d(parameter) is not None:
            targets = (parameter, parameter.grad, buffer)
            required = _max_local_numel(parameter) * _staged_element_bytes(targets)
            if required > self.max_bucket_bytes:
                raise ValueError(f"Matrix-sharded expert stack exceeds GPU staging bucket: {required}")
            emit(group, [targets])
            return
        local = tuple(_local(t) for t in (parameter, parameter.grad, buffer))
        rows, cols = parameter.shape[-2:]
        per_expert = rows * cols * _staged_element_bytes(local)
        fused = (
            local[1].dtype == local[2].dtype == torch.float32
            and local[1].is_contiguous()
            and local[2].is_contiguous()
        )
        work_dtype = torch.promote_types(local[1].dtype, local[2].dtype)
        workspace_count = self.optimizer._3d_chunk_size((1, rows, cols), work_dtype, fused=fused)
        count = min(max(1, self.slot_bytes // max(1, per_expert)), workspace_count)
        for start in range(0, local[0].shape[0], count):
            end = min(start + count, local[0].shape[0])
            emit(group, [tuple(t[start:end] for t in local)])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        buckets = []
        emit = (lambda group, targets: buckets.append((group, targets))) if self.prefetch else self._update_bucket
        for group in self.optimizer.param_groups:
            active = [p for p in group["params"] if p.grad is not None]
            self._dense_buckets(group, [p for p in active if p.ndim == 2], emit)
            for parameter in active:
                if parameter.ndim == 3:
                    self._expert_buckets(group, parameter, emit)
        if self.prefetch:
            prefetch_muon_buckets(self, buckets)
        return loss


class GPUOptimizerOffload:
    """Install matching offload policies on native optimizer leaves."""

    def __init__(self, optimizer, *, max_bucket_bytes: int, muon_prefetch: bool = False):
        self.optimizer = optimizer
        if isinstance(optimizer, CombinedOptimizer):
            leaves = optimizer.inner_optimizers()
            self.policies = {
                "adamw": GPUAdamWOffload(leaves["adamw"], max_bucket_bytes),
                "muon": GPUMuonOffload(leaves["muon"], max_bucket_bytes, prefetch=muon_prefetch),
            }
        else:
            self.policies = {"adamw": GPUAdamWOffload(optimizer, max_bucket_bytes)}

    def install(self):
        for policy in self.policies.values():
            for group in policy.optimizer.param_groups:
                for parameter in group["params"]:
                    if _local(parameter).is_cuda:
                        policy.initialize_host_state(group, parameter)
            policy.install()
        if isinstance(self.optimizer, CombinedOptimizer):
            self.optimizer.offload_policy = self
        return self
