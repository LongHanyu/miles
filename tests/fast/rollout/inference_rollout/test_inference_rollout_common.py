from unittest.mock import MagicMock, patch

import miles.rollout.inference_rollout.inference_rollout_common as inference_rollout_common
from miles.rollout.base_types import RolloutFnConstructorInput
from miles.rollout.inference_rollout.inference_rollout_common import InferenceRolloutFn


def test_inference_rollout_fn_exposes_the_constructor_input(monkeypatch) -> None:
    """The base class promises constructor_input, so the framework's own subclasses must set it too."""
    monkeypatch.setattr(inference_rollout_common, "GenerateState", lambda args: MagicMock())
    constructor_input = RolloutFnConstructorInput(args=MagicMock(), data_source=MagicMock())

    fn = InferenceRolloutFn(constructor_input)

    assert fn.constructor_input is constructor_input


def test_only_explicit_async_budgets_override_engine_capacity(monkeypatch):
    for name in ("load_tokenizer", "load_processor", "compute_sampling_params"):
        monkeypatch.setattr(inference_rollout_common, name, MagicMock())
    args = MagicMock(
        sglang_server_concurrency=256,
        rollout_num_gpus=8,
        rollout_num_gpus_per_engine=4,
        custom_generate_function_path=None,
    )
    with patch.object(inference_rollout_common.asyncio, "Semaphore") as semaphore:
        for mode, budget, expected in [(True, 1000, 1000), (True, 64, 64), (True, None, 512), (False, 1000, 512)]:
            args.fully_async, args.async_max_concurrent_samples = mode, budget
            inference_rollout_common.GenerateState(args)
            semaphore.assert_called_with(expected)
