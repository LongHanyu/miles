"""Drive Megatron Core's native router replay for a single-stage actor update."""

import logging
from collections import deque
from contextlib import contextmanager

import torch

logger = logging.getLogger(__name__)


class ScoredRoutes:
    def __init__(self, args):
        from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction
        from miles.utils.replay_base import routing_replay_manager

        self.router = RouterReplay
        self.actions = RouterReplayAction

        if args.use_rollout_routing_replay or args.use_routing_replay or routing_replay_manager.enabled:
            raise RuntimeError("Miles replay must be disabled for native Megatron replay")
        if getattr(args, "skip_actor_forward_only", False) or not getattr(
            args, "compute_advantages_and_returns", True
        ):
            raise ValueError("Native replay requires actor scoring before training")
        if (args.pipeline_model_parallel_size, args.ppo_epochs, args.recompute_granularity) != (1, 1, "full"):
            raise ValueError("Native replay requires PP1, a single optimizer pass and full recomputation")
        self.layers = self.router.global_router_replay_instances
        freq = args.moe_layer_freq
        expected = len(range(0, args.num_layers, freq)) if isinstance(freq, int) else sum(freq)
        if len(self.layers) != expected or not self.layers:
            raise RuntimeError(f"Unexpected native router count: {len(self.layers)}")
        self.queue = deque()
        self.dtype = torch.uint8 if args.num_experts <= 256 else torch.int32
        self.microbatches = 0
        self.rows = 0

    def check_recompute(self):
        if any(layer.replay_backward_list for layer in self.layers):
            raise RuntimeError("Native router recomputation did not consume the previous microbatch")

    @contextmanager
    def record(self, iterator, tokens):
        self.router.set_global_router_replay_action(self.actions.RECORD)
        try:
            yield
            indices = self.router.get_recorded_data()
            if any(index is None for index in indices):
                raise RuntimeError("Megatron did not record all MoE layers")
            routes = torch.stack(indices).to(self.dtype)
            self.queue.append((iterator.offset, tokens.detach().clone(), routes))
            self.microbatches += 1
            self.rows += routes.shape[1]
        finally:
            self.router.clear_global_router_replay_action()
            self.router.clear_global_indices()

    @contextmanager
    def replay(self, iterator, tokens):
        self.check_recompute()
        offset, expected, routes = self.queue.popleft()
        if offset != iterator.offset or not torch.equal(expected, tokens):
            raise RuntimeError("Actor scoring and training used different token batches")
        self.router.set_replay_data(list(routes.long().unbind()))
        self.router.set_global_router_replay_action(self.actions.REPLAY_FORWARD)
        yield
        self.router.set_global_router_replay_action(self.actions.REPLAY_BACKWARD)


@contextmanager
def native_replay(args, iterators, rollout_id):
    if not getattr(args, "moe_enable_routing_replay", False):
        yield
        return
    (iterator,) = iterators
    state = iterator.scored_routes = ScoredRoutes(args)
    try:
        yield
        state.check_recompute()
        if state.queue or not state.microbatches:
            raise RuntimeError("Recorded and replayed microbatch counts differ")
        logger.info(
            "Native R2 complete step=%d layers=%d microbatches=%d local_rows=%d",
            rollout_id + 1,
            len(state.layers),
            state.microbatches,
            state.rows,
        )
    finally:
        state.router.clear_global_router_replay_action()
        state.router.clear_global_indices()
        del iterator.scored_routes
