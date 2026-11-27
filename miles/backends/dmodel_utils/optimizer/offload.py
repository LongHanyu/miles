"""Bounded CUDA updates with CPU-resident optimizer state."""

from __future__ import annotations

import torch
from torch.distributed.tensor import DTensor
from torch.optim.adamw import adamw


def _local(value: torch.Tensor) -> torch.Tensor:
    return value.to_local() if isinstance(value, DTensor) else value


def host_zeros_like(value, *, pin_memory: bool = False):
    storage = torch.zeros_like(_local(value), device="cpu", memory_format=torch.preserve_format, pin_memory=pin_memory)
    if isinstance(value, DTensor):
        # from_local on a CUDA mesh moves the shard to CUDA; keep its checkpoint spec.
        return DTensor(storage, value._spec, requires_grad=False)
    return storage


class GPUStateTransfer:
    """Synchronous copies keep persistent CPU storage valid between buckets."""

    def __init__(self, max_bucket_bytes: int = 512 << 20):
        if max_bucket_bytes <= 0:
            raise ValueError("GPU update bucket bytes must be positive")
        self.max_bucket_bytes = max_bucket_bytes

    def install(self):
        self.optimizer.offload_policy = self
        return self

    def _stage(self, values: list[torch.Tensor]) -> list[torch.Tensor]:
        size = sum(_local(v).nbytes for v in values if _local(v).device.type == "cpu")
        if size > self.max_bucket_bytes:
            raise ValueError(f"GPU update staging needs {size} bytes, above bucket {self.max_bucket_bytes}")
        device = torch.device("cuda", torch.cuda.current_device())
        return [value.detach().to(device) for value in values]

    def _writeback(self, target: torch.Tensor, staged: torch.Tensor) -> None:
        if _local(target).is_cuda:
            if not _local(target).is_set_to(_local(staged)):
                _local(target).copy_(_local(staged))
            return
        _local(target).copy_(_local(staged), non_blocking=False)


class OffloadAdamW(torch.optim.AdamW):
    """AdamW with optional CPU moments and bounded CUDA updates."""

    offload_policy = None

    def step(self, closure=None):
        if self.offload_policy is None:
            return super().step(closure)
        return self.offload_policy.step(closure)


class GPUAdamWOffload(GPUStateTransfer):
    """Run one native AdamW parameter update on CUDA, then write it back."""

    def __init__(self, optimizer: torch.optim.Optimizer, max_bucket_bytes: int = 512 << 20):
        super().__init__(max_bucket_bytes)
        self.optimizer = optimizer

    def initialize_host_state(self, group, parameter):
        state = self.optimizer.state[parameter]
        if not state:
            dtype = torch.float64 if torch.get_default_dtype() == torch.float64 else torch.float32
            state["step"] = torch.zeros((), device="cpu", dtype=dtype)
            state["exp_avg"] = host_zeros_like(parameter)
            state["exp_avg_sq"] = host_zeros_like(parameter)
            if group.get("amsgrad"):
                state["max_exp_avg_sq"] = host_zeros_like(parameter)

    @staticmethod
    def _update(group, tensors, step, foreach):
        parameter, grad, first, second, *maximum = tensors
        beta1, beta2 = group["betas"]
        adamw(
            [parameter], [grad], [first], [second], maximum, [step],
            foreach=foreach, amsgrad=group["amsgrad"], beta1=beta1, beta2=beta2,
            lr=group["lr"], weight_decay=group["weight_decay"], eps=group["eps"],
            maximize=group["maximize"], fused=False, capturable=False, differentiable=False,
        )

    def _parameter_step(self, group, parameter):
        self.initialize_host_state(group, parameter)
        persistent = self.optimizer.state[parameter]
        names = ["exp_avg", "exp_avg_sq"] + (["max_exp_avg_sq"] if group["amsgrad"] else [])
        values = [parameter, parameter.grad, *(persistent[name] for name in names)]
        step = persistent["step"]
        local_parameter = _local(parameter)
        if local_parameter.numel() == 0:
            step.add_(1)
            return

        size = sum(_local(v).nbytes for v in values if _local(v).device.type == "cpu")
        foreach = group["foreach"]
        if size > self.max_bucket_bytes:
            flats = [_local(v).view(-1) for v in values]
            cpu_elem_bytes = sum(v.element_size() for v in flats if v.device.type == "cpu")
            width = max(1, self.max_bucket_bytes // cpu_elem_bytes)
            chunks = (
                [v[start : start + width] for v in flats]
                for start in range(0, local_parameter.numel(), width)
            )
            if isinstance(parameter, DTensor) and foreach is None:
                foreach = False
        else:
            chunks = (values,)

        next_step = None
        for targets in chunks:
            staged = self._stage(targets)
            next_step = step.clone()
            self._update(group, staged, next_step, foreach)
            self._writeback(targets[0], staged[0])
            for target, updated in zip(targets[2:], staged[2:], strict=True):
                self._writeback(target, updated)
        if next_step is not None:
            step.copy_(next_step)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    self._parameter_step(group, parameter)
        return loss
