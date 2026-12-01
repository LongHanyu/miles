"""Publication transitions with a fixture native rollout boundary, no inference."""

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import pytest


@dataclass(frozen=True)
class Generator:
    expected_weight_version: str
    client: object


class Fleet:
    pass


@pytest.fixture
def fixture(monkeypatch):
    pytest.importorskip("ava_core")
    from miles.rollout.agent_fleet import FleetOnlineRolloutFn, InferenceRolloutFn

    class Native:
        def __init__(self, input):
            self.state = SimpleNamespace(args=input.args, generate_fn_semaphore=getattr(input, "semaphore", None))

        async def _call_train(self, input):
            if not hasattr(self.state, "avacore"):
                self.state.avacore = Fleet()
                self.state.avacore.generate_fn = Generator(self.state.args.fleet_weight_version, object())
            input.seen.append(self.state.args.fleet_weight_version)
            return input.seen[-1]

    monkeypatch.setattr(InferenceRolloutFn, "__init__", Native.__init__)
    monkeypatch.setattr(InferenceRolloutFn, "_call_train", Native._call_train)
    args = SimpleNamespace(
        avacore_config={"generate": {"kind": "agent_fleet", "expected_weight_version": "0", "client": {"kind": "sglang"}}}
    )
    input = SimpleNamespace(args=args, seen=[])
    return FleetOnlineRolloutFn, input


def test_three_publications_keep_client_and_do_not_relabel_data(fixture):
    cls, input = fixture
    before = deepcopy(input.args.avacore_config)
    rollout = cls(input)
    for version in (1, 2, 3):
        rollout.set_weight_version(version)
        assert asyncio.run(rollout._call_train(input)) == str(version)
        if version == 1:
            client = rollout.state.avacore.generate_fn.client
        assert rollout.state.avacore.generate_fn.client is client
    assert input.seen == ["1", "2", "3"] and input.args.avacore_config == before


def test_shared_gateway_preserves_native_concurrency(fixture):
    cls, input = fixture
    input.args.avacore_config["generate"]["proxy_api_base"] = "http://proxy.invalid/v1"
    native_semaphore = asyncio.Semaphore(8)
    input.semaphore = native_semaphore
    rollout = cls(input)
    assert rollout.state.generate_fn_semaphore is native_semaphore
