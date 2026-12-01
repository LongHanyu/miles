"""Overlap pinned CPU Muon momentum transfers with native CUDA updates."""

from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor

from .offload import _local


@dataclass
class _MomentumSlice:
    value: torch.Tensor
    cpu: torch.Tensor
    offset: int
    size: int

    def gpu_view(self, storage):
        return storage.narrow(0, self.offset, self.size).view(self.cpu.dtype).view(self.cpu.shape)


def aligned_offset(end):
    return (end + 255) // 256 * 256


def _layout(targets):
    entries = []
    end = 0
    for parameter, grad, buffer in targets:
        cpu = _local(buffer)
        # An empty shard owns no CPU storage to register with CUDA.
        accessible = cpu.device.type == "cpu" and cpu.is_contiguous() and (cpu.numel() == 0 or cpu.is_pinned())
        if not (_local(parameter).is_cuda and _local(grad).is_cuda and accessible):
            raise ValueError("Muon prefetch requires resident CUDA shards and contiguous pinned CPU momentum")
        offset = aligned_offset(end)
        size = cpu.numel() * cpu.element_size()
        entries.append(_MomentumSlice(buffer, cpu, offset, size))
        end = offset + size
    return entries, end


class _MomentumSlot:
    def __init__(self, capacity, device):
        self.storage = torch.empty(capacity, device=device, dtype=torch.uint8)
        self.written = None

    def prefetch(self, entries, transfer):
        buffers = []
        with torch.cuda.stream(transfer):
            if self.written is not None:
                transfer.wait_event(self.written)
            for entry in entries:
                view = entry.gpu_view(self.storage)
                view.copy_(entry.cpu, non_blocking=True)
                if isinstance(entry.value, DTensor):
                    view = DTensor(view, entry.value._spec, requires_grad=False)
                buffers.append(view)
            self.ready = transfer.record_event()
        self.buffers = buffers

    def writeback(self, entries, transfer, compute):
        transfer.wait_stream(compute)
        with torch.cuda.stream(transfer):
            for entry in entries:
                entry.cpu.copy_(entry.gpu_view(self.storage), non_blocking=True)
            self.written = transfer.record_event()


def prefetch_muon_buckets(policy, buckets):
    plan = [(group, targets, *_layout(targets)) for group, targets in buckets]
    if not plan:
        return
    capacity = max(size for _, _, _, size in plan)
    if capacity * 2 > policy.max_bucket_bytes:
        # Alignment and two in-flight buckets must fit the same staging budget.
        for group, targets in buckets:
            policy._update_bucket(group, targets)
        return

    device = torch.cuda.current_device()
    compute = torch.cuda.current_stream(device)
    if device not in policy.transfer_streams:
        policy.transfer_streams[device] = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
    h2d, d2h = policy.transfer_streams[device]
    slots = [_MomentumSlot(capacity, device) for _ in range(2)]
    h2d.wait_stream(compute)
    try:
        slots[0].prefetch(plan[0][2], h2d)
        for index, (group, targets, entries, _) in enumerate(plan):
            slot = slots[index % 2]
            if index + 1 < len(plan):
                slots[(index + 1) % 2].prefetch(plan[index + 1][2], h2d)
            compute.wait_event(slot.ready)
            staged = []
            for (parameter, grad, _), buffer in zip(targets, slot.buffers, strict=True):
                staged.extend((parameter.detach(), grad.detach(), buffer))
            shadows, _ = policy._update_staged(group, staged)
            for (parameter, _, _), shadow in zip(targets, shadows, strict=True):
                policy._writeback(parameter, shadow)
            slot.writeback(entries, d2h, compute)
    finally:
        # Wait even if a later bucket fails before its completion event is recorded.
        # Parameters, staging storage, and CPU checkpoint state can then be released.
        h2d.synchronize()
        d2h.synchronize()
