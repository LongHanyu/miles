"""CPU-only check against Megatron Core's router, including recomputation."""

from types import SimpleNamespace

import pytest
import torch

RouterReplay = pytest.importorskip("megatron.core.transformer.moe.router_replay").RouterReplay
from miles.backends.megatron_utils.native_r2 import native_replay


@pytest.mark.parametrize("experts, freq", [(256, 1), (512, [1, 1, 1])])
def test_native_replay_uses_scored_indices_and_current_logits(monkeypatch, experts, freq):
    monkeypatch.setattr(RouterReplay, "global_router_replay_instances", [])
    layers = [RouterReplay() for _ in range(3)]
    args = SimpleNamespace(
        num_experts=experts,
        num_layers=3,
        moe_layer_freq=freq,
        moe_enable_routing_replay=True,
        use_rollout_routing_replay=False,
        use_routing_replay=False,
        pipeline_model_parallel_size=1,
        ppo_epochs=1,
        recompute_granularity="full",
    )
    iterator = SimpleNamespace(offset=0)
    with native_replay(args, [iterator], 0):
        replay = iterator.scored_routes
        batches = []
        for i in (1, 2):
            iterator.offset = i
            tokens = torch.arange(i * 12)
            scores = torch.arange(experts, dtype=torch.float32).repeat(len(tokens), 1)
            with replay.record(iterator, tokens):
                indices = [
                    layer.get_replay_topk(scores, 4, default_compute_topk=lambda x, k, **kw: x.topk(k))[1]
                    for layer in layers
                ]
            batches.append((i, tokens, -scores, indices))

        def check(scores, indices):
            for layer, expected in zip(layers, indices, strict=True):
                values, actual = layer.get_replay_topk(scores, 4)
                assert actual.equal(expected)
                assert values.equal(scores.gather(1, expected))

        for i, tokens, scores, indices in batches:
            iterator.offset = i
            with replay.replay(iterator, tokens):
                check(scores, indices)
            check(scores, indices)
    assert not hasattr(iterator, "scored_routes")
    assert all(not layer.replay_backward_list for layer in layers)
    args.use_rollout_routing_replay = True
    with pytest.raises(RuntimeError, match="disabled"):
        with native_replay(args, [iterator], 1):
            pass
