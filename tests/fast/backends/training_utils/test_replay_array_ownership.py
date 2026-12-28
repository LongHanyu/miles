from types import SimpleNamespace

import numpy as np
import pytest
import torch

from miles.backends.training_utils.data import rollout


def test_copied_numpy_tensor_is_writable_and_does_not_alias_source() -> None:
    source = np.arange(12, dtype=np.int32).reshape(3, 4)
    source.setflags(write=False)

    tensor = rollout._copied_numpy_tensor(source)

    tensor[0, 0] = 99
    assert tensor[0, 0].item() == 99
    assert source[0, 0] == 0


@pytest.mark.parametrize(
    "backend,store,shared", [("dmodel", "ray", True), ("dmodel", "mooncake", False), ("megatron", "ray", False)]
)
def test_only_dmodel_reads_shared_ray_replay(monkeypatch, backend, store, shared):
    args = SimpleNamespace(
        train_backend=backend,
        object_store_backend=store,
        enable_witness=False,
        qkv_format="thd",
        num_layers=1,
        moe_router_topk=1,
    )
    source = np.array([[[1]]], dtype=np.int32)
    source.flags.writeable = False
    data = {"tokens": [[1, 2]], "loss_masks": [[1]], "rollout_routed_experts": [source]}
    state = SimpleNamespace(effective_dp=SimpleNamespace(rank=0, size=1))
    monkeypatch.setattr("miles.utils.data.process_rollout_data", lambda *a, **kw: (data, object()))
    monkeypatch.setattr(rollout, "get_parallel_state", lambda: state)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")

    batch, _ = rollout.get_rollout_data(args, object())
    (record,) = batch["rollout_routed_experts"]
    assert np.shares_memory(source, np.asarray(record)) == shared
    assert isinstance(record, np.ndarray if shared else torch.Tensor)
