"""Fully asynchronous rollout generation.

A persistent background worker keeps up to ``rollout_batch_size`` prompt groups in
flight at all times; each training step only drains already-completed groups from the
data buffer (see ``fully_async_data_buffer.py``). Rollout production and training
consumption run in parallel, so per-iteration wall time moves from
``rollout_time + train_time`` toward ``max(rollout_time, train_time)``.

Selected by ``train_async.py --fully-async``, which requires the class-based
rollout API (the default; incompatible with ``MILES_USE_LEGACY_ROLLOUT_V1=1``).

Evaluation targets whatever ``GenerateState`` ``RolloutManager`` passes via
``RolloutFnEvalInput.generate_state`` (see ``miles/rollout/checkpoint_eval.py``
for how the dedicated-fleet state is built). When unset, eval shares the
rollout engines, pausing producer submissions for the duration of the
(blocking) eval.
"""

import asyncio
import logging
from collections import Counter, deque
from dataclasses import replace

from miles.backends.megatron_utils.megatron_config import resolve_megatron_config
from miles.rollout.base_types import (
    BaseRolloutFn,
    RolloutFnConstructorInput,
    RolloutFnEvalInput,
    RolloutFnEvalOutput,
    RolloutFnInput,
    RolloutFnOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
    RolloutSampleError,
)
from miles.rollout.filter_hub.base_types import iter_samples
from miles.rollout.fully_async_data_buffer import (
    DataBuffer,
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultDataBuffer,
    DefaultMultiDataBuffer,
    Group,
    add_data_buffer_arguments,
    first_sample,
)
from miles.rollout.generate_utils.sample_utils import reward_log_summary, sample_text_preview
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm_group
from miles.rollout.inference_rollout.inference_rollout_eval import run_eval_datasets
from miles.rollout.submission_scheduler import make_submission_scheduler
from miles.utils.function_registry import load_function
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

NO_PROGRESS_WARN_SECS = 30.0


class FullyAsyncRolloutFn(BaseRolloutFn):
    """Continuous rollout generation decoupled from training steps.

    The worker runs as a long-lived task on the shared rollout event loop, created
    lazily on the first train call. Which finished groups reach training is the
    data buffer's call (see ``fully_async_data_buffer.py``); this class assembles
    what it hands back into a batch.
    """

    add_arguments = staticmethod(add_data_buffer_arguments)

    def __init__(self, input: RolloutFnConstructorInput):
        super().__init__(input)
        self.args = input.args
        self.data_source = input.data_source
        self.state = GenerateState(input.args)
        # default to sample level backfill for fully async rollout
        self._scheduler = make_submission_scheduler(input.args, default="sample")
        assert input.args.async_unused_samples_handler in ("retry", "drop", "refill")
        self._refill_enabled = input.args.async_unused_samples_handler == "refill"
        self._repairs = deque()
        self._deferred = []
        self._refill_counts = Counter()
        if self._refill_enabled and (
            input.args.max_weight_staleness is None
            or input.args.custom_async_data_buffer_path
            or input.args.group_rm
            or resolve_megatron_config(input.args).is_multi_policy
        ):
            raise ValueError("refill needs a single policy, bounded staleness, individual rewards and the default buffer")
        # applied to every group we do not train on; "drop" discards instead of recycling
        self._handle_unused = (
            self._recycle if input.args.async_unused_samples_handler == "retry" else (lambda prompt_group: None)
        )
        self._sample_filter = load_function(input.args.rollout_sample_filter_path)
        self._worker: asyncio.Task | None = None
        self._eval_prompt_dataset_cache: dict = {}
        self._producer_resumed = asyncio.Event()
        self._producer_resumed.set()
        self._output: DataBuffer | None = None
        self._published_versions: dict[str | None, int] = {}

    def set_weight_version(self, version: int, trainer_model_id: str | None = None) -> None:
        if self._deferred and version != self._published_versions.get(trainer_model_id):
            self._repairs.extend(self._deferred)
            self._deferred.clear()
        self._published_versions[trainer_model_id] = version
        if self._output is not None:
            self._output.report_pool("weight_published", current_version=version, trainer_model_id=trainer_model_id)

    async def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        if input.evaluation:
            return await self._call_eval(input)
        if self._worker is None:
            default_buffer_cls = (
                DefaultMultiDataBuffer if resolve_megatron_config(self.args).is_multi_policy else DefaultDataBuffer
            )
            buffer_cls = load_function(self.args.custom_async_data_buffer_path) or default_buffer_cls
            self._output = buffer_cls(
                DataBufferConstructorInput(
                    args=self.args,
                    unused_handler_fn=self._handle_unused,
                    refill=self._refill_partial if self._refill_enabled else None,
                )
            )
            for model_id, version in self._published_versions.items():
                self._output.report_pool("weight_published", current_version=version, trainer_model_id=model_id)
            self._worker = asyncio.create_task(self._worker_loop())
            logger.info("Started fully-async rollout worker")
        return await self._drain(input)

    async def dispose(self) -> None:
        if (worker := self._worker) is None:
            return
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_end_worker(worker), worker.get_loop()))

    async def _call_eval(self, input: RolloutFnEvalInput) -> RolloutFnOutput:
        if input.generate_state is not None:
            results = await run_eval_datasets(input.generate_state, self._eval_prompt_dataset_cache)
            return RolloutFnEvalOutput(data=results)

        logger.info("Pausing fully-async producer submissions for shared-engine eval")
        self._producer_resumed.clear()
        try:
            results = await run_eval_datasets(self.state, self._eval_prompt_dataset_cache)
        finally:
            self._producer_resumed.set()
            logger.info("Resumed fully-async producer submissions after eval")
        return RolloutFnEvalOutput(data=results)

    # -------------------------- producer --------------------------

    def _max_in_flight_groups(self) -> int:
        if (x := self.args.async_max_concurrent_samples) is not None:
            # Whole groups are submitted, so the sample budget floors to a group count.
            return max(1, x // self.args.n_samples_per_prompt)
        return self.args.rollout_batch_size

    def _fresh(self, member, version: int | None) -> bool:
        # Branches from one trial share a reward. Expire the slot as a unit.
        versions = [
            part.oldest_weight_version for sample in iter_samples([member]) for part in (sample, *sample.branches)
        ]
        if not versions or None in versions:
            raise ValueError("refill requires a policy version for every trajectory")
        return version is None or version - min(versions) <= self.args.max_weight_staleness

    def _refill_partial(self, entry: DataBufferInput, version: int | None) -> bool:
        retained = {}
        failed = 0
        for idx, member in enumerate(entry.group):
            if any(s.status == Sample.Status.PENDING for s in iter_samples([member])):
                failed += 1
            elif self._fresh(member, version):
                retained[idx] = member
        missing = len(entry.group) - len(retained)
        if not missing:
            return False
        self._refill_counts["failed_slots"] += failed
        self._refill_counts["expired_slots"] += missing - failed
        if retained:
            # After exhausting immediate retries, wait for a new policy before
            # trying again. Late completions never block other ready groups.
            queue = self._deferred if failed else self._repairs
            queue.append((entry.prompt_group, retained))
        else:
            self._refill_counts["empty_groups"] += 1
        logger.info(
            "Partial group %s retained %d/%d, failed=%d",
            first_sample(entry.prompt_group).group_index,
            len(retained),
            len(entry.group),
            failed,
        )
        return True

    def _submit_one_group(self) -> tuple[asyncio.Task, list[Sample]]:
        while self._repairs:
            prompt_group, saved = self._repairs.popleft()
            version = next(iter(self._published_versions.values()), None)
            retained = {idx: member for idx, member in saved.items() if self._fresh(member, version)}
            self._refill_counts["expired_slots"] += len(saved) - len(retained)
            if not retained:
                self._refill_counts["empty_groups"] += 1
                continue
            for idx, sample in enumerate(prompt_group):
                if idx not in retained:
                    sample.reset_for_retry()
                    sample.status = Sample.Status.PENDING
            self._refill_counts["reused_slots"] += len(retained)
            self._refill_counts["resubmitted_slots"] += len(prompt_group) - len(retained)
            break
        else:
            [prompt_group] = self.data_source.get_samples(1)
            retained = {} if self._refill_enabled else None
        # Retained slots release their scheduler credits without a model call.
        self._scheduler.on_submit([prompt_group])
        return asyncio.create_task(self._generate_group(prompt_group, retained)), prompt_group

    async def _generate_group(self, prompt_group: list[Sample], retained=None) -> DataBufferInput:
        result = await generate_and_rm_group(
            self.state,
            prompt_group,
            sampling_params=self.state.sampling_params.copy(),
            evaluation=False,
            sample_done_callback=self._scheduler.sample_done_callback,
            **({"retained": retained} if retained is not None else {}),
        )
        return DataBufferInput(prompt_group=prompt_group, group=result)

    async def _worker_loop(self) -> None:
        active: dict[asyncio.Task, list[Sample]] = {}
        while True:
            await self._producer_resumed.wait()
            while self._scheduler.has_capacity(pending_groups=len(active), group_budget=self._max_in_flight_groups()):
                task, prompt_group = self._submit_one_group()
                active[task] = prompt_group
            done, _ = await self._scheduler.wait_for_progress(set(active))
            for task in done:
                entry = self._collect_group_result(task, active.pop(task))
                await self._output.put(entry)

    def _collect_group_result(self, task: asyncio.Task, prompt_group: list[Sample]) -> DataBufferInput:
        reason = "cancelled"
        if not task.cancelled():
            try:
                return task.result()
            except RolloutSampleError as exc:
                reason = f"failed after sample retries: {exc}"

        logger.warning(
            "Rollout group was %s; marking samples aborted: indices=%s",
            reason,
            [sample.index for sample in prompt_group],
        )
        return DataBufferInput(
            prompt_group=prompt_group,
            group=[replace(sample, status=Sample.Status.ABORTED) for sample in prompt_group],
        )

    # -------------------------- consumer --------------------------

    async def _next_group(self, *, current_version: int | None, trainer_model_id: str | None) -> DataBufferInput:
        queue_get = asyncio.create_task(
            self._output.get(current_version=current_version, trainer_model_id=trainer_model_id)
        )
        try:
            while True:
                done, _ = await asyncio.wait(
                    {queue_get, self._worker},
                    return_when=asyncio.FIRST_COMPLETED,
                    timeout=NO_PROGRESS_WARN_SECS,
                )
                # Checked before the queue: the worker loop never returns normally, so a
                # dead worker fails the step now instead of after its backlog drains.
                if self._worker in done:
                    if self._worker.cancelled():
                        raise RuntimeError("fully-async rollout was disposed while a step waited for groups")
                    self._worker.result()
                    raise RuntimeError("fully-async rollout worker exited without an exception")
                if queue_get in done:
                    return queue_get.result()
                logger.warning(f"No completed rollout groups for {NO_PROGRESS_WARN_SECS}s")
        finally:
            if not queue_get.done():
                queue_get.cancel()

    async def _drain(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        args = self.args
        assert args.rollout_global_dataset

        target_data_size = args.rollout_batch_size
        data: list[Group] = []
        do_print = True

        while len(data) < target_data_size:
            entry = await self._next_group(
                current_version=input.weight_version, trainer_model_id=input.trainer_model_id
            )
            assert len(entry.group) == args.n_samples_per_prompt

            if do_print:
                sample = first_sample(entry.group)
                logger.info(
                    "First rollout sample: text_preview=%s, label=%s, reward_summary=%s",
                    sample_text_preview(sample),
                    str(sample.label)[:100],
                    reward_log_summary(sample.reward),
                )
                do_print = False

            data.append(entry.group)

        sample = first_sample(data[-1])
        logger.info(
            "Finish rollout: text_preview=%s, label=%s, reward_summary=%s",
            sample_text_preview(sample),
            str(sample.label)[:100],
            reward_log_summary(sample.reward),
        )

        data.sort(key=lambda group: first_sample(group).index)

        if self._sample_filter is not None:
            self._sample_filter(args, data)

        self._output.report_pool("batch_ready", rollout_id=input.rollout_id, trainer_model_id=input.trainer_model_id)
        metrics = self._output.get_metrics(input.trainer_model_id)
        if self._refill_enabled:
            metrics.update({f"rollout/refill/{k}": n for k, n in self._refill_counts.items()})
            metrics["rollout/refill/pending_groups"] = len(self._repairs) + len(self._deferred)
            self._refill_counts.clear()
        return RolloutFnTrainOutput(samples=data, metrics=metrics)

    def _recycle(self, prompt_group: list[Sample]) -> None:
        for sample in prompt_group:
            sample.reset_for_retry()
        self.data_source.add_samples([prompt_group])


async def _end_worker(worker: asyncio.Task) -> None:
    worker.cancel()
    await asyncio.wait({worker})
