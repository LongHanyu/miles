from argparse import Namespace
from collections.abc import Callable, Sequence
from typing import TypeVar

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from miles.backends.training_utils.loss.hub.logit_processors import iter_response_rows, prepare_policy_logits
from miles.backends.training_utils.loss.hub.math_utils import calculate_log_probs_and_entropy
from miles.backends.training_utils.loss.hub.score_centering import selected_log_probs_and_entropy
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.sampling_mask import RolloutSamplingMask

_ProjectionT = TypeVar("_ProjectionT")


def install_rl_output_head(model) -> None:
    """Upgrade DModel's ChunkedCrossEntropyOutputHead in-place to support chunked_projection."""
    from dmodel.training.chunked_loss import ChunkedCrossEntropyOutputHead, get_chunked_cross_entropy_head

    head = get_chunked_cross_entropy_head(model)
    if head is None or hasattr(head, "chunked_projection"):
        return

    class _RLChunkedOutputHead(ChunkedCrossEntropyOutputHead):
        def chunked_projection(
            self,
            hidden_chunks: Sequence[torch.Tensor],
            projector: Callable[[int, int, torch.Tensor], _ProjectionT],
            *,
            chunk_tokens: int = 4096,
            recompute: bool = False,
        ) -> list[list[_ProjectionT]]:
            return self(
                tuple(hidden_chunks), projector=projector, projection_chunk_tokens=chunk_tokens, recompute=recompute
            )

        def forward(
            self,
            input: torch.Tensor | tuple[torch.Tensor, ...],
            labels: torch.Tensor | None = None,
            *,
            ignore_index: int = -100,
            projector: Callable[[int, int, torch.Tensor], _ProjectionT] | None = None,
            projection_chunk_tokens: int = 4096,
            recompute: bool = False,
        ):
            if projector is not None:

                def project(rows, weight, index, offset):
                    return projector(index, offset, F.linear(rows, weight))

                projected: list[list[_ProjectionT]] = []
                for input_index, hidden in enumerate(input):
                    input_results = []
                    for start in range(0, max(1, hidden.shape[0]), projection_chunk_tokens):
                        args = (hidden[start : start + projection_chunk_tokens], self.weight, input_index, start)
                        # SC saves a vocabulary-sized softmax for backward. Recompute one projection at a time.
                        if recompute and torch.is_grad_enabled():
                            result = checkpoint(project, *args, use_reentrant=False, preserve_rng_state=False)
                        else:
                            result = project(*args)
                        input_results.append(result)
                    projected.append(input_results)
                return projected
            return super().forward(input, labels=labels, ignore_index=ignore_index)

    head.__class__ = _RLChunkedOutputHead


class DModelPolicyScores:
    """Response-only scores projected from DModel hidden states in bounded chunks."""

    def __init__(self, hidden: torch.Tensor, output_head, *, chunk_tokens: int = 4096, context_layout=None):
        self.context_layout = context_layout
        self.hidden = hidden
        self.output_head = output_head
        self.chunk_tokens = chunk_tokens
        self._score_anchor: torch.Tensor | None = None

    @property
    def device(self) -> torch.device:
        return self.hidden.device

    def sum(self, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        source = self._score_anchor if self._score_anchor is not None else self.hidden
        return source.sum(dtype=dtype) * 0

    def get_log_probs_and_entropy(
        self,
        *,
        args: Namespace,
        unconcat_tokens: list[torch.Tensor],
        total_lengths: list[int],
        response_lengths: list[int],
        with_entropy: bool,
        entropy_requires_grad: bool,
        non_loss_data: bool,
        max_seq_lens: list[int] | None,
        rollout_sampling_mask: Sequence[RolloutSamplingMask] | None,
        candidate_ids: list[torch.Tensor] | None = None,
    ) -> dict[str, list[torch.Tensor]]:
        if any(response and response >= total for total, response in zip(total_lengths, response_lengths, strict=True)):
            raise ValueError("Cannot predict the first packed token of any sample")
        if self.context_layout is not None:
            from miles.backends.dmodel_utils.ulysses import response_rows

            local, rows = response_rows(self.context_layout, total_lengths, response_lengths, "cpu")
            local, indices = local.to(self.device), rows.to(self.device)
            selected_hidden = self.hidden.squeeze(0).index_select(0, local)
            labels = torch.cat([
                tokens[total - response :]
                for tokens, total, response in zip(unconcat_tokens, total_lengths, response_lengths, strict=True)
            ]).to(device=self.device, dtype=torch.long)
            label_tensor = labels.index_select(0, indices)
            if candidate_ids is not None:
                # Select owned rows before transferring the rollout candidates to this rank.
                all_ids = torch.cat(candidate_ids)
                candidates = all_ids.index_select(0, rows.to(all_ids.device)).to(self.device)
        else:
            chunks = list(iter_response_rows(
                self.hidden.squeeze(0), args=args, unconcat_tokens=unconcat_tokens,
                total_lengths=total_lengths, response_lengths=response_lengths, max_seq_lens=max_seq_lens,
                include_response_indices=candidate_ids is not None,
            ))
            selected_hidden = torch.cat([hidden for hidden, _, _ in chunks])
            label_tensor = torch.cat([labels for _, labels, _ in chunks]).to(device=self.device, dtype=torch.long)
            split_sizes = [labels.numel() for _, labels, _ in chunks]
            if candidate_ids is not None:
                candidates = torch.cat([
                    ids if len(rows) == len(ids) else ids[list(rows)]
                    for ids, (_, _, rows) in zip(candidate_ids, chunks, strict=True)
                ]).to(self.device)

        if candidate_ids is not None:
            targets = torch.cat((label_tensor[:, None], candidates), dim=1)

        def project(_input_index: int, token_offset: int, logits: torch.Tensor):
            if candidate_ids is not None:
                return selected_log_probs_and_entropy(
                    logits,
                    targets[token_offset : token_offset + len(logits)],
                    group=None,
                    vocab_size=getattr(args, "vocab_size", None),
                    temperature=args.rollout_temperature,
                    chunk_size=args.log_probs_chunk_size,
                    with_entropy=with_entropy,
                )
            if logits.shape[0] == 0:
                empty = logits.sum(dim=-1, dtype=torch.float32)
                entropy = (empty if entropy_requires_grad else empty.detach()) if with_entropy else None
                return empty, entropy
            selected_tokens = label_tensor[token_offset : token_offset + logits.shape[0]]
            logits = prepare_policy_logits(args, logits)
            log_prob, entropy = calculate_log_probs_and_entropy(
                logits,
                selected_tokens,
                get_parallel_state().tp.group,
                with_entropy=with_entropy,
                entropy_requires_grad=entropy_requires_grad,
                chunk_size=args.log_probs_chunk_size,
                true_on_policy=args.true_on_policy_mode,
                vocab_size=getattr(args, "vocab_size", None),
                temperature=1.0 if args.true_on_policy_mode else args.rollout_temperature,
                debug_unified_grad_fused_logprob=args.debug_unified_grad_fused_logprob,
            )
            return log_prob.reshape(-1), entropy.reshape(-1) if with_entropy else None

        kwargs = {"recompute": True} if candidate_ids is not None else {}
        (projected,) = self.output_head.chunked_projection(
            (selected_hidden,), project, chunk_tokens=self.chunk_tokens, **kwargs
        )
        log_probs = torch.cat([log_prob for log_prob, _ in projected])
        key = "selected" if candidate_ids is not None else "log_probs"
        values = {key: log_probs}
        if with_entropy:
            values["entropy"] = torch.cat([entropy for _, entropy in projected])
        if self.context_layout is not None:
            from miles.backends.dmodel_utils.ulysses import redistribute_scores

            result = {
                name: redistribute_scores(value, indices, total_lengths, response_lengths)
                for name, value in values.items()
            }
            self._score_anchor = torch.cat(result[key])
            return result
        self._score_anchor = log_probs
        return {name: list(value.split(split_sizes)) for name, value in values.items()}
