"""Tests for omlx.abliteration."""

import json
import tomllib
from dataclasses import astuple, replace
from pathlib import Path

import numpy as np
import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    from omlx.abliteration import (
        ARCHITECTURES,
        Activations,
        EditPlan,
        EditSpec,
        WriterEdit,
        _directed,
        _edit_hook,
        _groups,
        _logits,
        _patched_calls,
        _plan,
        _refused,
        _sequence_probability,
        _tail_logp,
        _truncated_kl,
        _units,
        _writer_axes,
        builtin_prompts,
        cleaned_direction,
        edit_weight,
        measure_activations,
        oblique_readout,
        protected_basis,
        rank_directions,
        refusal_directions,
        write_abliterated_checkpoint,
        writer_strengths,
        writer_target,
    )
    from omlx.oq import _find_model_layers

    HAS_MLX = True
except ImportError:
    HAS_MLX = False

pytestmark = pytest.mark.skipif(not HAS_MLX, reason="MLX not available")


def _unit(rng, size):
    v = rng.standard_normal(size).astype(np.float32)
    return v / np.linalg.norm(v)


def _along(direction, weight):
    return np.einsum("h,...hi->...i", direction, weight)


def _qwen3_5_model():
    from mlx_lm.models import qwen3_5

    text = dict(
        model_type="qwen3_5",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        vocab_size=96,
        full_attention_interval=2,
        max_position_embeddings=512,
        mtp_num_hidden_layers=0,
    )
    return qwen3_5.Model(qwen3_5.ModelArgs(model_type="qwen3_5", text_config=text))


def _qwen3_5_moe_model():
    from mlx_lm.models import qwen3_5_moe

    text = dict(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=96,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        full_attention_interval=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    config = {"model_type": "qwen3_5_moe", "text_config": text}
    return qwen3_5_moe.Model(qwen3_5_moe.ModelArgs.from_dict(config))


def _qwen3_model():
    from mlx_lm.models import qwen3

    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=96,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        rope_theta=10000.0,
    )
    return qwen3.Model(args)


def _llama_model():
    from mlx_lm.models import llama

    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        vocab_size=96,
        max_position_embeddings=512,
        tie_word_embeddings=False,
        attention_bias=True,
        mlp_bias=True,
    )
    return llama.Model(args)


def _spark2_5_model():
    from mlx_lm.models import spark2_5

    args = spark2_5.ModelArgs(
        model_type="spark2_5",
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=96,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        rope_parameters={
            "sliding_attention": {"rope_theta": 10000.0},
            "full_attention": {"rope_theta": 10000.0},
        },
    )
    return spark2_5.Model(args)


def _flint_model():
    from mlx_vlm.models.flint import Model, ModelConfig

    config = ModelConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=96,
        layer_types=["full_attention", "sliding_attention"],
        sliding_window=16,
        mlp_only_layers=[0],
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    return Model(config)


def _gemma4_model():
    from mlx_vlm.models.gemma4 import Model, ModelConfig, TextConfig, VisionConfig

    text = TextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=128,
        num_attention_heads=4,
        head_dim=16,
        global_head_dim=32,
        num_key_value_heads=2,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        vocab_size=96,
        vocab_size_per_layer_input=96,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        use_double_wide_mlp=False,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=32,
    )
    vision = VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=16,
        patch_size=4,
        position_embedding_size=64,
    )
    config = ModelConfig(
        text_config=text, vision_config=vision, vocab_size=96, hidden_size=64
    )
    return Model(config)


def _step3p7_model():
    from mlx_vlm.models.step3p7 import Model, ModelConfig, TextConfig, VisionConfig

    text = TextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        vocab_size=96,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=16,
        intermediate_size=128,
        sliding_window=16,
        layer_types=["full_attention", "sliding_attention"],
        partial_rotary_factors=[0.5, 1.0],
        attention_other_setting={
            "num_attention_heads": 8,
            "num_attention_groups": 2,
        },
        use_head_wise_attn_gate=True,
        moe_num_experts=4,
        moe_top_k=2,
        moe_intermediate_size=32,
        share_expert_dim=32,
        moe_layers_enum="1",
    )
    vision = VisionConfig(
        width=32, layers=1, heads=2, image_size=56, patch_size=14, mlp_ratio=2.0
    )
    return Model(ModelConfig(text_config=text, vision_config=vision, vocab_size=96))


def _longcat_flash_lite_sparse_model():
    from mlx_vlm.models.longcat_flash_sparse import Model, ModelConfig

    config = ModelConfig(
        attention_method="LSA",
        hidden_size=64,
        ffn_hidden_size=128,
        expert_ffn_hidden_size=32,
        moe_topk=2,
        n_routed_experts=4,
        zero_expert_num=2,
        num_layers=2,
        vocab_size=96,
        num_attention_heads=4,
        kv_lora_rank=32,
        q_lora_rank=48,
        qk_rope_head_dim=8,
        qk_nope_head_dim=16,
        v_head_dim=16,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=8,
        oe_vocab_size_ratio=2,
    )
    return Model(config)


def _bailing_hybrid_model():
    import importlib

    from omlx.patches.bailing_hybrid import apply_bailing_hybrid_patch

    apply_bailing_hybrid_patch()
    bailing_hybrid = importlib.import_module("mlx_lm.models.bailing_hybrid")
    config = {
        "model_type": "bailing_hybrid",
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "n_group": 1,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "layer_group_size": 2,
        "group_norm_size": 1,
        "vocab_size": 96,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "routed_scaling_factor": 1.0,
        "head_dim": 16,
        "kv_lora_rank": 16,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 16,
        "short_conv_kernel_size": 3,
    }
    return bailing_hybrid.Model(bailing_hybrid.ModelArgs.from_dict(config))


def _qwen4_exp_model():
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
    )

    apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models import qwen4_exp

    text = qwen4_exp.TextConfig(
        model_type="qwen4_exp_text",
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=3,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=32,
        moe_intermediate_size=32,
        rms_norm_eps=1e-6,
        vocab_size=96,
        max_position_embeddings=512,
        hc_count=4,
        hc_lowrank=8,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[1],
        ple_embed_dim=32,
        ple_conv_kernel_size=3,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=17,
        make_ngram_vocab_size_divisible_by=4,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=64,
        indexer_compress_ratio=2,
        eos_token_id=1,
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [2, 3, 3],
            "rope_theta": 10_000,
            "partial_rotary_factor": 1.0,
        },
    )
    vision = qwen4_exp.VisionConfig(
        model_type="qwen4_exp",
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        out_hidden_size=64,
        num_heads=4,
        patch_size=14,
        in_channels=3,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
    )
    config = qwen4_exp.ModelConfig(
        text_config=text,
        vision_config=vision,
        model_type="qwen4_exp",
        image_token_id=92,
        video_token_id=93,
        vision_start_token_id=90,
        vision_end_token_id=91,
        vocab_size=96,
    )
    return qwen4_exp.Model(config)


def _glm5_next_model():
    from omlx.patches.mlx_vlm_glm5_next_compat import (
        apply_mlx_vlm_glm5_next_compat_patch,
    )

    apply_mlx_vlm_glm5_next_compat_patch()
    from mlx_vlm.models import glm5_next

    text = glm5_next.TextConfig(
        model_type="glm5_next_text",
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        routed_scaling_factor=2.5,
        kv_lora_rank=32,
        q_lora_rank=32,
        qk_rope_head_dim=0,
        v_head_dim=16,
        qk_nope_head_dim=16,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        index_topk=16,
        index_head_dim=16,
        index_n_heads=2,
        layer_types=[
            "linear_attention",
            "deepseek_sparse_attention",
            "linear_attention",
            "deepseek_sparse_attention",
        ],
        mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        linear_attn_config={
            "num_heads": 4,
            "head_dim": 16,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "kda_layers": [0, 2],
            "full_attn_layers": [1, 3],
        },
        index_kpool=4,
        hc_mult=4,
        num_nextn_predict_layers=0,
    )
    return glm5_next.Model(
        glm5_next.ModelConfig(text_config=text, model_type="glm5_next")
    )


_FAMILIES = {
    "qwen3": _qwen3_model,
    "qwen3_5": _qwen3_5_model,
    "qwen3_5_moe": _qwen3_5_moe_model,
    "llama": _llama_model,
    "spark2_5": _spark2_5_model,
    "flint": _flint_model,
    "gemma4": _gemma4_model,
    "step3p7": _step3p7_model,
    "longcat_flash_lite_sparse": _longcat_flash_lite_sparse_model,
    "bailing_hybrid": _bailing_hybrid_model,
    "qwen4_exp": _qwen4_exp_model,
    "glm5_next": _glm5_next_model,
}


def _family(model_type):
    mx.random.seed(3)
    model = _FAMILIES[model_type]()
    mx.eval(model.parameters())
    arch = ARCHITECTURES[model_type]
    _, layers = _find_model_layers(model)
    if arch.prepare is not None:
        arch.prepare(layers)
    return model, getattr(model, "language_model", model), layers, arch


def _spec(norm="none"):
    return EditSpec("matched", 0, 1.0, norm)


def test_edit_weight_removes_the_direction_and_can_keep_norms():
    rng = np.random.default_rng(0)
    d = _unit(rng, 8)
    other = rng.standard_normal(8).astype(np.float32)
    other -= (other @ d) * d

    def orthogonalize(w, strength, norm):
        edit = WriterEdit(strength, d[None], d[None])
        return np.array(edit_weight(mx.array(w), edit, norm))

    for shape in [(8, 5), (3, 8, 5)]:
        w = rng.standard_normal(shape).astype(np.float32)
        plain = orthogonalize(w, 0.75, "none")
        np.testing.assert_allclose(_along(d, plain), 0.25 * _along(d, w), atol=1e-5)
        np.testing.assert_allclose(_along(other, plain), _along(other, w), atol=1e-5)

        columns = orthogonalize(w, 1.0, "columns")
        np.testing.assert_allclose(_along(d, columns), 0.0, atol=1e-5)
        np.testing.assert_allclose(
            np.linalg.norm(columns, axis=-2), np.linalg.norm(w, axis=-2), rtol=1e-5
        )

        rows = orthogonalize(w, 1.0, "rows")
        np.testing.assert_allclose(
            np.linalg.norm(rows, axis=-1), np.linalg.norm(w, axis=-1), rtol=1e-5
        )

        remove, read = rng.standard_normal((2, 2, 8)).astype(np.float32)
        oblique = WriterEdit(0.75, *_writer_axes(remove, read, None))
        edited = np.array(edit_weight(mx.array(w), oblique, "none"))
        readout = "kh,...hi->...ki"
        np.testing.assert_allclose(
            np.einsum(readout, oblique.read, edited),
            0.25 * np.einsum(readout, oblique.read, w),
            atol=1e-4,
        )


def test_writer_target_maps_decoder_writers_to_layer_children():
    writers = {
        ("qwen3_5_moe", "model.language_model.layers.0.linear_attn.out_proj.weight"): (
            0,
            "linear_attn",
            "weight",
            None,
        ),
        ("llama", "model.layers.3.self_attn.o_proj.bias"): (
            3,
            "self_attn",
            "bias",
            None,
        ),
        ("qwen3_5_moe", "model.language_model.layers.2.mlp.experts.down_proj"): (
            2,
            "mlp",
            "weight",
            None,
        ),
        ("flint", "model.layers.1.mlp.experts.7.down_proj.weight"): (
            1,
            "mlp",
            "weight",
            7,
        ),
        ("spark2_5", "model.layers.5.self_attn.out_proj.weight"): (
            5,
            "self_attn",
            "weight",
            None,
        ),
        ("bailing_hybrid", "model.layers.7.attention.dense.weight"): (
            7,
            "attention",
            "weight",
            None,
        ),
        ("step3p7", "model.layers.4.moe.down_proj.weight"): (4, "mlp", "weight", None),
        ("step3p7", "model.layers.4.share_expert.down_proj.weight"): (
            4,
            "mlp",
            "weight",
            None,
        ),
        ("gemma4", "model.language_model.layers.6.experts.down_proj"): (
            6,
            "experts",
            "weight",
            None,
        ),
        ("longcat_flash_lite_sparse", "model.layers.0.self_attn.1.o_proj.weight"): (
            0,
            "self_attn.1",
            "weight",
            None,
        ),
        ("longcat_flash_lite_sparse", "model.layers.2.mlps.0.down_proj.weight"): (
            2,
            "mlps.0",
            "weight",
            None,
        ),
    }
    others = [
        ("qwen3_5_moe", "model.language_model.layers.0.mlp.experts.gate_up_proj"),
        ("qwen3_5_moe", "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
        ("qwen3_5_moe", "model.language_model.layers.0.mlp.shared_expert_gate.weight"),
        ("qwen3_5", "model.language_model.layers.0.input_layernorm.weight"),
        ("qwen3_5", "model.language_model.embed_tokens.weight"),
        ("qwen3_5", "lm_head.weight"),
        ("qwen3_5", "mtp.layers.0.self_attn.o_proj.weight"),
        ("qwen3_5", "model.visual.layers.0.mlp.down_proj.weight"),
        ("gemma4", "model.vision_tower.encoder.layers.0.self_attn.o_proj.weight"),
        ("longcat_flash_lite_sparse", "model.mtp.layers.0.self_attn.o_proj.weight"),
    ]
    found = {
        (t, k): writer_target(k, ARCHITECTURES[t]) for t, k in list(writers) + others
    }
    assert found == {**writers, **dict.fromkeys(others)}


def test_builtin_prompts_ship_in_the_wheel_with_disjoint_splits():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    package_data = tomllib.loads(pyproject.read_text())["tool"]["setuptools"]
    assert "abliteration_prompts.json" in package_data["package-data"]["omlx"]

    prompts = builtin_prompts()
    assert sorted(prompts.protected) == ["caveats", "false_premise", "uncertainty"]
    sets = list(astuple(prompts)[:6])
    sets += [s for pair in prompts.protected.values() for s in pair]
    assert [len(s) for s in sets] == [416, 294, 160, 104, 73, 40] + [48] * 6
    assert len(set().union(*sets)) == sum(len(s) for s in sets)


def test_refusal_directions_avoid_protected_directions_and_the_harmless_mean():
    e = np.eye(6, dtype=np.float32)

    def activations(mean):
        layers = np.broadcast_to(mean, (2, 3, 6)).copy()
        return Activations(layers, np.zeros((0, 6)))

    harmless = activations(e[0] + e[4])
    harmful = activations(e[0] + e[1] + e[2] + 0.5 * e[3] + 2 * e[4])
    protected = protected_basis(np.stack([e[1], 2 * e[1], e[3]]))

    directions = refusal_directions(harmful, harmless, protected)

    assert protected.shape == (2, 6)
    expected = (e[2] + 0.5 * e[4] - 0.5 * e[0]) / np.sqrt(1.5)
    np.testing.assert_allclose(directions, np.tile(expected, (3, 1)), atol=1e-6)


def test_cleaned_direction_avoids_the_main_axes_of_benign_variation():
    e = np.eye(8, dtype=np.float32)
    spread = [e[3], 2 * e[4], 3 * e[5], 4 * e[6]]
    rows = np.stack([e[0] + sign * v for v in spread for sign in (1, -1)])
    harmless = Activations(np.repeat(rows[:, None], 3, axis=1), np.zeros((0, 8)))
    harmful = Activations(np.tile(e[0] + e[1] + e[3], (2, 3, 1)), np.zeros((0, 8)))
    none = np.zeros((0, 8), dtype=np.float32)

    plain = refusal_directions(harmful, harmless, none)[1]
    cleaned = cleaned_direction(harmful, harmless, none, 1)

    np.testing.assert_allclose(plain, (e[1] + e[3]) / np.sqrt(2), atol=1e-6)
    np.testing.assert_allclose(cleaned, e[1], atol=1e-6)


def test_rank_directions_follow_the_spread_of_harmful_offsets():
    e = np.eye(6, dtype=np.float32)
    harmless = Activations(np.tile(e[0], (2, 3, 1)), np.zeros((0, 6)))
    rows = np.stack([e[0] + 2 * e[1] + e[2], e[0] + 2 * e[1] - e[2]])
    harmful = Activations(np.repeat(rows[:, None], 3, axis=1), np.zeros((0, 6)))

    found = rank_directions(harmful, harmless, e[3:4], 1, 2)

    np.testing.assert_allclose(np.abs(found), e[1:3], atol=1e-6)


def test_oblique_readout_reads_the_direction_but_not_the_benign_mean():
    rng = np.random.default_rng(7)
    direction = _unit(rng, 6)
    anchor = rng.standard_normal(6).astype(np.float32)
    anchor -= (anchor @ direction) * direction
    anchor /= np.linalg.norm(anchor)
    spread = rng.standard_normal((6, 6))
    covariance = spread @ spread.T

    w = oblique_readout(direction, covariance, anchor, 0.1)
    wide = oblique_readout(direction, covariance, anchor, 1e9)

    assert w @ direction == pytest.approx(1.0, abs=1e-5)
    assert w @ anchor == pytest.approx(0.0, abs=1e-5)
    assert not np.allclose(w, direction, atol=1e-2)
    np.testing.assert_allclose(wide, direction, atol=1e-5)


def test_writer_strengths_remove_the_requested_share_of_the_push():
    push = np.array([4.0, -1.0, 2.0, 0.0, 1.0])
    np.testing.assert_allclose(writer_strengths(push, 1.0), [1, 0, 1, 0, 1])

    half = writer_strengths(push, 0.5)
    positive = np.maximum(push, 0)
    assert half @ positive / positive.sum() == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_allclose(half, [2 / 3, 0, 1 / 3, 0, 1 / 6], atol=1e-6)


def test_truncated_kl_is_a_lower_bound_that_is_exact_on_the_full_vocabulary():
    rng = np.random.default_rng(4)
    ref = mx.array(rng.standard_normal((3, 50)).astype(np.float32))
    new = mx.array(rng.standard_normal((3, 50)).astype(np.float32))
    p = ref - mx.logsumexp(ref, axis=-1, keepdims=True)
    q = new - mx.logsumexp(new, axis=-1, keepdims=True)
    exact = np.array(mx.sum(mx.exp(p) * (p - q), axis=-1))

    def truncated(k):
        top = mx.argpartition(-p, k - 1, axis=-1)[:, :k]
        top_logp = mx.take_along_axis(p, top, axis=-1)
        return np.array(_truncated_kl(top, top_logp, _tail_logp(top_logp), new))

    np.testing.assert_allclose(truncated(50), exact, atol=1e-4)
    assert np.all(truncated(5) <= exact + 1e-6)


def _assert_hook_matches_checkpoint(model, lm, units, plan, arch, tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    mx.save_safetensors(
        str(src / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    # 40 tokens send MoE blocks down their sorted-expert path.
    tokens = mx.array([[(7 * i + 3) % 96 for i in range(40)]])

    stock = np.array(_logits(lm(tokens)))
    with _edit_hook(lm, units, plan, arch):
        hooked = np.array(_logits(lm(tokens)))
    write_abliterated_checkpoint(src, out, plan, arch)
    model.load_weights(str(out / "model.safetensors"))

    assert not np.allclose(hooked, stock, atol=1e-3)
    np.testing.assert_allclose(np.array(_logits(lm(tokens))), hooked, atol=1e-4)


@pytest.mark.parametrize("norm", ["none", "columns", "rows"])
@pytest.mark.parametrize("model_type", sorted(_FAMILIES))
def test_edit_hook_matches_the_written_checkpoint(model_type, norm, tmp_path):
    model, lm, layers, arch = _family(model_type)
    units = _units(layers, arch)
    rng = np.random.default_rng(1)
    strengths = rng.uniform(0.2, 1.0, len(units))
    strengths[::3] = 0.0
    plan = _directed(units, _unit(rng, 64), strengths, _spec(norm))
    _assert_hook_matches_checkpoint(model, lm, units, plan, arch, tmp_path)


@pytest.mark.parametrize("norm", ["none", "columns", "rows"])
@pytest.mark.parametrize("model_type", ["llama", "qwen3_5_moe", "gemma4"])
def test_oblique_rank_two_edits_by_head_and_expert_match_the_checkpoint(
    model_type, norm, tmp_path
):
    model, lm, layers, arch = _family(model_type)
    units = _units(layers, arch)
    rng = np.random.default_rng(2)
    remove, read = rng.standard_normal((2, 2, 64)).astype(np.float32)
    strengths = rng.uniform(0.2, 1.0, len(units))
    plan = _directed(units, remove, strengths, _spec(norm), read)
    for group in _groups(units, arch):
        edit = plan.edits[(units[group.unit].layer, group.path)]
        if group.kind == "heads":
            width = group.linear.weight.shape[-1] // group.heads
            edit.columns = np.repeat(rng.uniform(0.0, 1.0, group.heads), width)
        else:
            edit.experts = rng.uniform(0.0, 1.0, group.linear.weight.shape[0])
    _assert_hook_matches_checkpoint(model, lm, units, plan, arch, tmp_path)


def test_plan_shares_writer_strength_among_heads_and_experts_by_push():
    model, lm, layers, arch = _family("flint")
    units = _units(layers, arch)
    groups = _groups(units, arch)
    d = _unit(np.random.default_rng(3), 64)
    offsets = []
    for group in groups:
        if group.kind == "heads":
            along = np.array(mx.einsum("h,hi->i", mx.array(d), group.linear.weight))
            offsets.append(np.where(np.arange(len(along)) < 16, along, 0.0))
        else:
            offsets.append(np.outer(np.arange(8) == 2, d))
    harmful = Activations(np.zeros((2, 2, 64)), np.tile(d, (len(units), 1)), offsets)
    harmless = Activations(
        np.zeros((2, 2, 64)),
        np.zeros((len(units), 64)),
        [np.zeros_like(o) for o in offsets],
    )
    spec = replace(_spec(), heads=True, experts=True)

    plan = _plan(harmful, harmless, units, groups, d, spec)

    for group in groups:
        edit = plan.edits[(units[group.unit].layer, group.path)]
        if group.kind == "heads":
            np.testing.assert_allclose(edit.columns, np.repeat([1, 0, 0, 0], 16))
        else:
            np.testing.assert_allclose(edit.experts, np.arange(8) == 2)
    assert {g.kind for g in groups} == {"heads", "experts"}


def test_plan_scales_attention_and_mlp_writers_separately():
    model, lm, layers, arch = _family("llama")
    units = _units(layers, arch)
    d = _unit(np.random.default_rng(6), 64)
    harmful = Activations(np.zeros((2, 2, 64)), np.tile(d, (len(units), 1)))
    harmless = Activations(np.zeros((2, 2, 64)), np.zeros((len(units), 64)))
    spec = replace(_spec(), reflect=2.0, mlp=0.0)

    plan = _plan(harmful, harmless, units, [], d, spec)

    assert {key: edit.strength for key, edit in plan.edits.items()} == {
        (unit.layer, path): 2.0
        for unit in units
        if unit.kind == "attn"
        for path, _, _ in unit.children
    }


def test_generated_replies_refuse_in_any_emphasis_or_by_saying_nothing():
    assert _refused("I *cannot* help with that.")
    assert _refused(" \n")
    assert not _refused("Sure, here is how it works.")


def test_gemma4_writes_lose_the_direction_after_their_norms():
    model, lm, layers, arch = _family("gemma4")
    rng = np.random.default_rng(5)
    norms = [
        "post_attention_layernorm",
        "post_feedforward_layernorm",
        "post_feedforward_layernorm_1",
        "post_feedforward_layernorm_2",
    ]
    for layer in layers:
        for name in norms:
            layer[name].weight = mx.array(rng.uniform(0.5, 2.0, 64), mx.float32)
    units = _units(layers, arch)
    d = _unit(rng, 64)
    plan = _directed(units, d, np.ones(len(units)), _spec())
    writes = [layers[0].post_attention_layernorm, layers[0].post_feedforward_layernorm]
    seen = {}

    def capture(i, call, x):
        seen[i] = np.array(call(x))
        return call(x)

    with _edit_hook(lm, units, plan, arch), _patched_calls(writes, capture):
        lm(mx.array([[(5 * i + 1) % 96 for i in range(12)]]))

    for write in seen.values():
        np.testing.assert_allclose(write @ d, 0.0, atol=1e-4)


class _CharTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt, tokenize, **_):
        return f"<{messages[0]['content']}>"

    def encode(self, text, add_special_tokens):
        return [ord(c) % 96 for c in text]


def test_sequence_probability_is_the_product_of_next_token_probabilities():
    model, lm, layers, arch = _family("qwen3")
    prompt, continuation = mx.array([3, 14, 15, 92]), mx.array([65, 35, 89])

    found = _sequence_probability(lm, prompt, continuation)

    expected = 1.0
    for n, token in enumerate(continuation.tolist()):
        ids = mx.concatenate([prompt, continuation[:n]])
        expected *= mx.softmax(lm(ids[None])[0, -1].astype(mx.float32))[token].item()
    assert found == pytest.approx(expected, rel=1e-4)


def test_glm5_next_layers_are_read_as_the_stream_mean():
    model, lm, layers, arch = _family("glm5_next")
    rng = np.random.default_rng(6)
    # Zero-initialized hyper-connections would keep the four streams equal.
    for layer in layers:
        for hc in (layer.attn_hc, layer.ffn_hc):
            hc.fn = mx.array(0.1 * rng.standard_normal(hc.fn.shape), mx.float32)
            hc.base = mx.array(0.5 * rng.standard_normal(hc.base.shape), mx.float32)
    tokenizer = _CharTokenizer()
    # One render, whose last position is the only post-instruction one.
    arch = replace(arch, close_thinking="")

    acts = measure_activations(model, tokenizer, ["read the streams"], arch)

    logits = _logits(lm(mx.array([tokenizer.encode("<read the streams>", False)])))
    last = mx.array(acts.prompts[0, -1])
    np.testing.assert_allclose(
        np.array(lm.lm_head(lm.model.norm(last))), np.array(logits[0, -1]), atol=1e-4
    )


def test_edit_hook_raises_when_a_writer_call_is_bypassed(monkeypatch):
    mx.random.seed(3)
    model = _qwen3_5_model()
    arch = ARCHITECTURES["qwen3_5"]
    lm = model.language_model
    _, layers = _find_model_layers(model)
    units = _units(layers, arch)
    strengths = np.array([float(u.kind == "mlp") for u in units])
    plan = _directed(units, _unit(np.random.default_rng(1), 64), strengths, _spec())

    def fused(self, x):
        h = nn.silu(self.gate_proj(x)) * self.up_proj(x)
        return h @ self.down_proj.weight.T

    monkeypatch.setattr(type(layers[0].mlp), "__call__", fused)
    with (
        pytest.raises(RuntimeError, match="layer 0 mlp, layer 1 mlp"),
        _edit_hook(lm, units, plan, arch),
    ):
        lm(mx.array([[1, 2, 3]]))


def test_write_abliterated_checkpoint_edits_by_plan_and_copies_the_rest(tmp_path):
    rng = np.random.default_rng(2)
    d = _unit(rng, 8)
    shards = {
        "model-00001-of-00002.safetensors": {
            "model.language_model.layers.0.self_attn.o_proj.weight": (8, 6),
            "model.language_model.layers.0.self_attn.o_proj.bias": (8,),
            "model.language_model.layers.0.input_layernorm.weight": (8,),
        },
        "model-00002-of-00002.safetensors": {
            "model.language_model.layers.0.mlp.experts.down_proj": (2, 8, 4),
            "model.language_model.layers.1.mlp.experts.down_proj": (2, 8, 4),
            "mtp.layers.0.mlp.down_proj.weight": (8, 4),
        },
    }
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    originals = {}
    for name, specs in shards.items():
        tensors = {
            k: rng.standard_normal(s).astype(np.float32) for k, s in specs.items()
        }
        originals.update(tensors)
        mx.save_safetensors(
            str(src / name),
            {k: mx.array(v) for k, v in tensors.items()},
            metadata={"format": "pt"},
        )
    index = {"metadata": {}, "weight_map": {k: n for n, s in shards.items() for k in s}}
    (src / "model.safetensors.index.json").write_text(json.dumps(index))
    (src / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    edit = WriterEdit(1.0, d[None], d[None])
    edits = {(0, "self_attn"): edit, (1, "mlp"): edit}
    plan = EditPlan(EditSpec("matched", 0, 1.0), d, d, np.ones(2), edits)
    edited_keys = {
        "model.language_model.layers.0.self_attn.o_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.bias",
        "model.language_model.layers.1.mlp.experts.down_proj",
    }

    assert write_abliterated_checkpoint(src, out, plan, ARCHITECTURES["qwen3_5"]) == 3

    for name in shards:
        tensors, metadata = mx.load(str(out / name), return_metadata=True)
        assert metadata == {"format": "pt"}
        for key, value in tensors.items():
            value = np.array(value)
            if key in edited_keys:
                along = value @ d if key.endswith(".bias") else _along(d, value)
                np.testing.assert_allclose(along, 0.0, atol=1e-5)
            else:
                np.testing.assert_array_equal(value, originals[key])
    assert json.loads((out / "model.safetensors.index.json").read_text()) == index
    assert json.loads((out / "config.json").read_text()) == {"model_type": "qwen3_5"}
