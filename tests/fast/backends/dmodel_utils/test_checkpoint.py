"""Unit tests for the DModel checkpoint adapter reusing fsdp_utils.checkpoint."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from miles.backends.dmodel_utils import checkpoint
from miles.backends.fsdp_utils import checkpoint as fsdp_checkpoint


def test_dmodel_optimizer_state_uses_flattened_dmodel_api(monkeypatch):
    calls: list[tuple[str, object]] = []
    state_mod = ModuleType("dmodel.training.optimizer.state")

    def materialize_optimizer_state(opt):
        calls.append(("materialize", opt))

    def get_flattened_optimizer_state_dict(model, opt):
        calls.append(("get", (model, opt)))
        return {"w": "v"}

    def set_flattened_optimizer_state_dict(model, opt, state):
        calls.append(("set", (model, opt, state)))

    state_mod.materialize_optimizer_state = materialize_optimizer_state
    state_mod.get_flattened_optimizer_state_dict = get_flattened_optimizer_state_dict
    state_mod.set_flattened_optimizer_state_dict = set_flattened_optimizer_state_dict
    monkeypatch.setitem(sys.modules, "dmodel.training.optimizer.state", state_mod)

    model, opt = object(), object()
    wrapper = checkpoint._DModelOptimizerState(model, opt)
    assert wrapper.state_dict() == {"optim": {"w": "v"}}
    wrapper.load_state_dict({"optim": {"w": "v2"}})
    assert calls == [
        ("materialize", opt),
        ("get", (model, opt)),
        ("set", (model, opt, {"w": "v2"})),
    ]


def test_checkpoint_delegates_to_fsdp_checkpoint(monkeypatch, tmp_path):
    recorded: list[tuple[str, tuple, dict]] = []

    def fake_load(*args, **kwargs):
        recorded.append(("load", args, kwargs))
        return {"iteration": 3}

    def fake_finalize(*args, **kwargs):
        recorded.append(("finalize", args, kwargs))

    def fake_save(*args, **kwargs):
        recorded.append(("save", args, kwargs))

    monkeypatch.setattr(fsdp_checkpoint, "load", fake_load)
    monkeypatch.setattr(fsdp_checkpoint, "finalize_load", fake_finalize)
    monkeypatch.setattr(fsdp_checkpoint, "save", fake_save)

    directory = tmp_path / "iter_0000003"
    directory.mkdir()
    (directory / "meta.json").write_text('{"iteration": 3}')
    monkeypatch.setattr(checkpoint.dist, "get_rank", lambda: 0)
    actor = SimpleNamespace(args=SimpleNamespace(load=tmp_path, ckpt_step=3, no_save_rng=True))
    payload = checkpoint.load(actor)
    checkpoint.finalize_load(actor, payload)
    checkpoint.save(actor, 2)

    assert payload == {"iteration": 3}
    assert recorded == [
        ("load", (actor,), {"optimizer_state_cls": checkpoint._DModelOptimizerState, "strict": True}),
        ("finalize", (actor, payload), {}),
        ("save", (actor, 2), {"optimizer_state_cls": checkpoint._DModelOptimizerState}),
    ]

def test_legacy_checkpoint_loads_unwrapped_model_optimizer_and_scheduler(monkeypatch, tmp_path):
    import json

    import torch
    import torch.distributed.checkpoint as dcp

    directory = tmp_path / "iter_0000005"
    directory.mkdir()
    (tmp_path / checkpoint.CHECKPOINT_TRACKER_FILENAME).write_text("5")
    (directory / "meta.json").write_text(json.dumps({"format": "miles-dmodel-v1", "global_step": 5}))
    model = torch.nn.Linear(2, 1)
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    dcp.save({"model": expected}, checkpoint_id=directory / "model")
    dcp.save({"optimizer": {"moment": torch.tensor(7.)}}, checkpoint_id=directory / "optimizer")
    dcp.save({"lr_scheduler": {"last_epoch": 5}}, checkpoint_id=directory / "lr_scheduler")
    with torch.no_grad():
        model.weight.zero_()
    optimizer = {"moment": torch.tensor(0.)}
    scheduler = {"last_epoch": 0}
    monkeypatch.setattr(checkpoint, "get_gloo_group", lambda: None)
    monkeypatch.setattr(checkpoint.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(checkpoint._DModelOptimizerState, "state_dict", lambda self: {"optim": optimizer})
    monkeypatch.setattr(checkpoint._DModelOptimizerState, "load_state_dict", lambda self, data: optimizer.update(data["optim"]))
    actor = SimpleNamespace(args=SimpleNamespace(load=tmp_path, no_load_rng=True), model=model, optimizer=optimizer,
                            lr_scheduler=SimpleNamespace(state_dict=scheduler.copy, load_state_dict=scheduler.update))
    assert checkpoint.load(actor)["iteration"] == 5
    assert torch.equal(model.weight, expected["weight"])
    assert optimizer["moment"].item() == 7 and scheduler["last_epoch"] == 5
