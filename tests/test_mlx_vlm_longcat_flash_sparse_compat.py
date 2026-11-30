# SPDX-License-Identifier: Apache-2.0
"""Tests for the LongCat-Flash-Lite-Sparse mlx-vlm compatibility layer."""

from __future__ import annotations

from mlx_vlm.utils import get_model_and_args

from omlx.patches.mlx_vlm_longcat_flash_sparse_compat import (
    apply_mlx_vlm_longcat_flash_sparse_compat_patch,
)


def test_transformers5_config_keeps_ngram_embedding_and_yarn_rope():
    apply_mlx_vlm_longcat_flash_sparse_compat_patch()
    rope_parameters = {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 120,
        "mscale": 1,
        "mscale_all_dim": 1,
        "original_max_position_embeddings": 8192,
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
    }
    config = {
        "model_type": "longcat_flash_lite_sparse",
        "architectures": ["LongcatFlashSparseForCausalLM"],
        "ngram_vocab_size_ratio": 78,
        "emb_neighbor_num": 4,
        "emb_split_num": 4,
        "rope_parameters": rope_parameters,
    }

    module, model_type = get_model_and_args(config)
    args = module.ModelConfig.from_dict(config)

    assert model_type == "longcat_flash_sparse"
    assert module.__name__ == "mlx_vlm.models.longcat_flash_sparse"
    assert args.oe_vocab_size_ratio == 78
    assert args.oe_neighbor_num == 4
    assert args.oe_split_num == 4
    assert args.rope_scaling == rope_parameters
    assert args.rope_theta == 1000000.0
