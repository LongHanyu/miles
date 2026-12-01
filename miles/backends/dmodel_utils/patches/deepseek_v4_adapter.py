"""Register canonical Transformers HF key support for DeepSeek-V4 Flash on DModel `dev`."""

from __future__ import annotations

import logging
import re
from dataclasses import replace

import torch
from dmodel.models.deepseek_v4_flash.state_dict_adapter import DeepSeekV4FlashStateDictAdapter
from dmodel.models.registry import get_family, register

logger = logging.getLogger(__name__)

_STANDARD_PROJECTION_TO_NATIVE = {
    "gate_proj": "w1",
    "down_proj": "w2",
    "up_proj": "w3",
}


class CanonicalDeepSeekV4FlashStateDictAdapter(DeepSeekV4FlashStateDictAdapter):
    """Accept both DModel's compact V4 names and public Transformers HF names."""

    @staticmethod
    def _canonical_hf_key(hf_key: str) -> str:
        direct = {
            "model.embed_tokens.weight": "embed.weight",
            "lm_head.weight": "head.weight",
            "model.norm.weight": "norm.weight",
        }
        if hf_key in direct:
            return direct[hf_key]

        key = hf_key.removeprefix("model.")
        if not (key.startswith("layers.") or key.startswith("mtp.")):
            return key

        key = key.replace(".self_attn.", ".attn.")
        key = key.replace(".input_layernorm.", ".attn_norm.")
        key = key.replace(".post_attention_layernorm.", ".ffn_norm.")
        key = re.sub(
            r"\.mlp\.experts\.(\d+)\.(gate_proj|down_proj|up_proj)\.(weight|scale)$",
            lambda match: (
                f".ffn.experts.{match.group(1)}."
                f"{_STANDARD_PROJECTION_TO_NATIVE[match.group(2)]}."
                f"{match.group(3)}"
            ),
            key,
        )
        key = re.sub(
            r"\.mlp\.shared_experts\.(gate_proj|down_proj|up_proj)\.(weight|scale)$",
            lambda match: (
                f".ffn.shared_experts."
                f"{_STANDARD_PROJECTION_TO_NATIVE[match.group(1)]}."
                f"{match.group(2)}"
            ),
            key,
        )
        key = key.replace(".mlp.gate.e_score_correction_bias", ".ffn.gate.bias")
        key = key.replace(".mlp.topk.tid2eid", ".ffn.gate.tid2eid")
        key = key.replace(".mlp.gate.", ".ffn.gate.")
        return key

    def hf_key_to_dmodel(self, hf_key: str) -> str | None:
        return super().hf_key_to_dmodel(self._canonical_hf_key(hf_key))

    def hf_expert_info(self, hf_key: str) -> tuple[int, int, str, bool] | None:
        return super().hf_expert_info(self._canonical_hf_key(hf_key))

    def transform_hf_tensor(self, hf_key: str, tensor: torch.Tensor) -> torch.Tensor:
        return super().transform_hf_tensor(self._canonical_hf_key(hf_key), tensor)

    def _should_keep_source_dtype(self, hf_key: str) -> bool:
        return super()._should_keep_source_dtype(self._canonical_hf_key(hf_key))


def install_canonical_deepseek_v4_adapter() -> None:
    """Upgrade the registered deepseek_v4_flash adapter if DModel `dev` lacks canonical HF keys."""
    if hasattr(DeepSeekV4FlashStateDictAdapter, "_canonical_hf_key"):
        return
    try:
        family = get_family("deepseek_v4_flash")
    except KeyError:
        return
    if family.adapter_cls is CanonicalDeepSeekV4FlashStateDictAdapter:
        return
    register("deepseek_v4_flash", replace(family, adapter_cls=CanonicalDeepSeekV4FlashStateDictAdapter))
    logger.info("Installed Miles CanonicalDeepSeekV4FlashStateDictAdapter for DModel dev")
