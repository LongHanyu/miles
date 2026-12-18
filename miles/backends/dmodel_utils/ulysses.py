"""Align native whole-pack Ulysses ownership with Miles per-response GRPO shards."""

import torch
from torch.distributed.nn.functional import all_reduce

from miles.backends.training_utils.data.context_parallel import slice_log_prob_with_cp
from miles.backends.training_utils.parallel import get_parallel_state


def response_rows(layout, total_lengths, response_lengths, device):
    """Map next-token prediction rows to concatenated response indices on this rank."""
    # Index arithmetic runs on the host so selecting the variable-length
    # response region does not synchronize the training stream.
    mapping = torch.full((layout.global_sequence_length,), -1, dtype=torch.long, device="cpu")
    sample_start = response_start = 0
    for total, response in zip(total_lengths, response_lengths, strict=True):
        if response:
            end = sample_start + total - 1
            mapping[end - response : end] = torch.arange(response_start, response_start + response, device="cpu")
        sample_start += total
        response_start += response
    shard = layout.shard(mapping, sequence_dim=0)
    local = torch.where(shard >= 0)[0]
    return local.to(device), shard[local].to(device)


def redistribute_scores(values, indices, total_lengths, response_lengths):
    """Exchange per-token scores, retaining the backward path to their native owners."""
    group = get_parallel_state().cp.group
    packed = values.new_zeros((sum(response_lengths), *values.shape[1:])).index_copy(0, indices, values)
    full = all_reduce(packed, group=group)
    return [
        slice_log_prob_with_cp(part, total, response)
        for part, total, response in zip(full.split(response_lengths), total_lengths, response_lengths, strict=True)
    ]
