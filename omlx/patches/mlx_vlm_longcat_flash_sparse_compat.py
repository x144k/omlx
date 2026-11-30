# SPDX-License-Identifier: Apache-2.0
"""Load LongCat-Flash-Lite-Sparse checkpoints with mlx-vlm's longcat_flash_sparse.

Their config declares ``longcat_flash_lite_sparse``. A checkpoint re-saved by
transformers 5 also names the n-gram fields ``ngram_vocab_size_ratio`` /
``emb_*`` instead of ``oe_*`` and moves ``rope_theta`` and the yarn settings
into ``rope_parameters``. mlx-vlm's ``ModelConfig`` drops those keys, which
turns the n-gram embedding and yarn RoPE off.
"""

from __future__ import annotations

import mlx_vlm.utils as vlm_utils
from mlx_vlm.models.longcat_flash_sparse import ModelConfig

_MODEL_TYPE = "longcat_flash_lite_sparse"
_NGRAM_FIELDS = {
    "ngram_vocab_size_ratio": "oe_vocab_size_ratio",
    "emb_neighbor_num": "oe_neighbor_num",
    "emb_split_num": "oe_split_num",
}

_APPLIED = False


def apply_mlx_vlm_longcat_flash_sparse_compat_patch() -> bool:
    """Register the model type and its config names; True on first install."""
    global _APPLIED
    if _APPLIED:
        return False

    vlm_utils.MODEL_REMAPPING[_MODEL_TYPE] = "longcat_flash_sparse"
    model_from_dict = ModelConfig.from_dict.__func__

    def model_config_from_dict(cls, params):
        return model_from_dict(cls, _with_oe_fields(params))

    ModelConfig.from_dict = classmethod(model_config_from_dict)
    _APPLIED = True
    return True


def _with_oe_fields(params: dict) -> dict:
    params = dict(params)
    for name, field in _NGRAM_FIELDS.items():
        if name in params:
            params.setdefault(field, params[name])
    rope = params.get("rope_parameters")
    if rope is not None and params.get("rope_scaling") is None:
        params["rope_scaling"] = rope
        params["rope_theta"] = rope["rope_theta"]
    return params


__all__ = ["apply_mlx_vlm_longcat_flash_sparse_compat_patch"]
