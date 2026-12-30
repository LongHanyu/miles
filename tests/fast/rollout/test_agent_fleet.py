from argparse import Namespace
from copy import deepcopy

import pytest

pytest.importorskip("ava_core")
from miles.utils.types import Sample, WeightVersionsPerCall

from miles.rollout.agent_fleet import _assemble_episode
from miles.ray.rollout.episode_conversion import convert_episodes


def branch_samples():
    original = Sample(index=6, group_index=3, rollout_id=8, metadata={"swe_rebench_instance_id": "task-001"})
    samples = []
    for tail, mask, logprobs in [
        ([31], [1, 1, 0, 1], [-0.1, -0.2, 0, -0.3]),
        ([41, 42], [0, 0, 0, 1, 1], [-0.1, -0.2, 0, -0.4, -0.5]),
    ]:
        samples.append(
            Sample(
                index=6,
                group_index=3,
                rollout_id=8,
                tokens=[10, 11, 20, 21, 30, *tail],
                response_length=len(mask),
                loss_mask=mask,
                rollout_log_probs=logprobs,
                reward=0.25,
                status=Sample.Status.COMPLETED,
                weight_versions=[
                    WeightVersionsPerCall.from_dicts([{"version": "7", "abs_start": start, "abs_end": end}])
                    for start, end in [(2, 4), (5, 5 + len(tail))]
                ],
            )
        )
    receipt = {
        "source": "fresh_agent_fleet",
        "identity": {"index": 6, "group_index": 3, "rollout_id": 8},
        "expected_weight_version": "7",
        "reward": 0.25,
    }
    return original, samples, receipt


def test_episode_preserves_exact_tokens_masks_logprobs_groups_and_versions():
    original, samples, receipt = branch_samples()
    before = deepcopy(samples)
    episode = _assemble_episode(original, samples, receipt)
    assert (episode.index, episode.group_index, episode.rollout_id, episode.reward) == (6, 3, 8, 0.25)
    assert episode.tokens is samples[0].tokens
    assert episode.loss_mask is samples[0].loss_mask
    assert episode.branches == samples[1:] and episode.branches[0] is samples[1]
    assert Sample.from_dict(episode.to_dict()) == episode
    assert samples == before and not original.branches


def test_episode_conversion_preserves_group_denominator_and_windows():
    episodes = []
    for index, reward in enumerate((0.0, 1.0)):
        original, samples, receipt = branch_samples()
        original.index = index
        original.rollout_id = index
        for sample in samples:
            sample.index = index
            sample.rollout_id = index
            sample.reward = reward
        receipt["identity"]["index"] = index
        receipt["identity"]["rollout_id"] = index
        receipt["reward"] = reward
        episodes.append(_assemble_episode(original, samples, receipt))

    args = Namespace(
        advantage_estimator="grpo",
        train_backend="dmodel",
        use_dynamic_global_batch_size=True,
        global_batch_size=2,
        rollout_batch_size=1,
        n_samples_per_prompt=2,
        rewards_normalization=True,
        grpo_std_normalization=True,
        quantile_k=None,
        reward_key=None,
        rollout_top_logprobs_num=0,
        multi_lora_n_adapters=0,
        agent_fleet_segment_max_tokens=4,
    )
    data = convert_episodes(args, episodes)
    assert sum(data["rollout_mask_sums"]) == 10
    assert all(len(tokens) <= 4 for tokens in data["tokens"])
    assert sum(data["sample_weights"]) == pytest.approx(data["dynamic_global_batch_size"])
    assert data["raw_reward"] == [0.0, 1.0]
    assert all(span["version"] == "7" for calls in data["weight_versions"] for call in calls for span in call)


@pytest.mark.parametrize("score", [0, 1])
def test_graded_timeout_preserves_score_and_marks_episode_truncated(score):
    original, samples, receipt = branch_samples()
    episode = _assemble_episode(original, samples, dict(receipt, reward=score, agent_stop_reason="agent_timeout"))
    assert episode.status == Sample.Status.TRUNCATED and episode.reward == score
    assert episode.tokens is samples[0].tokens and episode.loss_mask is samples[0].loss_mask


@pytest.mark.asyncio
async def test_unconfirmed_relay_aborts_only_its_sample(monkeypatch):
    from unittest.mock import AsyncMock

    from miles.rollout import agent_fleet
    from miles.rollout.base_types import GenerateFnInput

    sample, _, _ = branch_samples()
    trial = GenerateFnInput(state=Namespace(avacore=True), sample=sample, sampling_params={}, evaluation=False)
    unknown = agent_fleet.FleetTrialUnknown("lost receipt")
    generate = AsyncMock(side_effect=unknown)
    monkeypatch.setattr(agent_fleet, "native_generate", generate)
    with pytest.raises(agent_fleet.FatalRolloutError):
        await agent_fleet.generate(trial)
    unknown.abort_sample = True
    generate.reset_mock()
    result = await agent_fleet.generate(trial)
    generate.assert_awaited_once()
    assert result.samples.status == Sample.Status.ABORTED
    assert result.samples.reward is None
