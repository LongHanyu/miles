"""DModel DCP checkpointing reusing Miles' FSDP checkpoint lifecycle."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict

from torch.distributed.checkpoint.stateful import Stateful

from miles.backends.fsdp_utils import checkpoint as fsdp_checkpoint
from miles.backends.training_utils.checkpoint.tracker import CHECKPOINT_TRACKER_FILENAME
from miles.utils.distributed_utils import get_gloo_group


class _DModelOptimizerState(Stateful):
    """Stateful wrapper for DModel's flattened/combined optimizer state."""

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer

    def state_dict(self):
        from dmodel.training.optimizer.state import (
            get_flattened_optimizer_state_dict,
            materialize_optimizer_state,
        )

        materialize_optimizer_state(self.optimizer)
        return {"optim": get_flattened_optimizer_state_dict(self.model, self.optimizer)}

    def load_state_dict(self, state_dict):
        from dmodel.training.optimizer.state import set_flattened_optimizer_state_dict

        set_flattened_optimizer_state_dict(self.model, self.optimizer, state_dict["optim"])


def load(actor: Any) -> dict[str, Any] | None:
    if not actor.args.load:
        return None
    root = Path(actor.args.load)
    step = getattr(actor.args, "ckpt_step", None)
    if step is None:
        step = int((root / CHECKPOINT_TRACKER_FILENAME).read_text())
    directory = root / f"iter_{step:07d}"
    metadata = json.loads((directory / "meta.json").read_text())
    if metadata.get("format") == "miles-dmodel-v1":
        # The original writer stored raw state dictionaries without the FSDP wrapper keys.
        group = get_gloo_group()
        model = {"model": get_model_state_dict(actor.model)}
        dcp.load(model, checkpoint_id=directory / "model", process_group=group)
        set_model_state_dict(actor.model, model["model"])
        del model
        if not getattr(actor.args, "no_load_optim", False):
            wrapper = _DModelOptimizerState(actor.model, actor.optimizer)
            optim = {"optimizer": wrapper.state_dict()["optim"]}
            dcp.load(optim, checkpoint_id=directory / "optimizer", process_group=group)
            wrapper.load_state_dict({"optim": optim["optimizer"]})
            if actor.lr_scheduler is not None:
                state = {"lr_scheduler": actor.lr_scheduler.state_dict()}
                dcp.load(state, checkpoint_id=directory / "lr_scheduler", process_group=group)
                actor.lr_scheduler.load_state_dict(state["lr_scheduler"])
        payload = {"metadata": metadata, "iteration": step}
    else:
        payload = fsdp_checkpoint.load(actor, optimizer_state_cls=_DModelOptimizerState, strict=True)
    rng_file = directory / f"rng_rank_{dist.get_rank():05d}.pt"
    if not getattr(actor.args, "no_load_rng", False) and (metadata.get("format") == "miles-dmodel-v1" or rng_file.exists()):
        rng = torch.load(rng_file, map_location="cpu", weights_only=False)
        if (rng["rank"], rng["world_size"]) != (dist.get_rank(), dist.get_world_size()):
            raise ValueError(f"Checkpoint RNG topology mismatch in {rng_file}")
        payload["rng"] = rng["state"]
    return payload


def finalize_load(actor: Any, checkpoint_payload: dict[str, Any] | None) -> None:
    rng = (checkpoint_payload or {}).get("rng") or {}
    if "python" in rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
    fsdp_checkpoint.finalize_load(actor, checkpoint_payload)


def save(actor: Any, iteration: int) -> None:
    if not getattr(actor.args, "no_save_rng", False):
        rank = dist.get_rank()
        directory = Path(actor.args.save) / f"iter_{iteration + 1:07d}"
        directory.mkdir(parents=True, exist_ok=True)
        rng = {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
               "python": random.getstate(), "numpy": np.random.get_state()}
        torch.save({"rank": rank, "world_size": dist.get_world_size(), "state": rng},
                   directory / f"rng_rank_{rank:05d}.pt")
    fsdp_checkpoint.save(actor, iteration, optimizer_state_cls=_DModelOptimizerState)
