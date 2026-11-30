"""Tests for omlx.abliteration."""

import json

import numpy as np
import pytest

try:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    from omlx.abliteration import (
        _output_hook,
        _project_writes,
        _writer_modules,
        is_writer_tensor,
        orthogonalize,
        write_abliterated_checkpoint,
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


def test_orthogonalize_removes_the_direction_from_linear_and_fused_writers():
    rng = np.random.default_rng(0)
    d = _unit(rng, 8)
    other = rng.standard_normal(8).astype(np.float32)
    other -= (other @ d) * d
    for shape in [(8, 5), (3, 8, 5)]:
        w = rng.standard_normal(shape).astype(np.float32)
        out = np.array(orthogonalize(mx.array(w), mx.array(d), 0.75))
        np.testing.assert_allclose(_along(d, out), 0.25 * _along(d, w), atol=1e-5)
        np.testing.assert_allclose(_along(other, out), _along(other, w), atol=1e-5)


def test_is_writer_tensor_selects_the_residual_writers():
    writers = [
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.down_proj.weight",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.mlp.experts.7.down_proj.weight",
    ]
    others = [
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "mtp.fc.weight",
        "model.visual.layers.0.mlp.down_proj.weight",
    ]
    assert [k for k in writers + others if is_writer_tensor(k)] == writers


@pytest.mark.parametrize("make_model", [_qwen3_5_model, _qwen3_5_moe_model])
def test_projected_writes_match_orthogonalized_weights(make_model):
    mx.random.seed(3)
    model = make_model()
    mx.eval(model.parameters())
    lm = model.language_model
    _, layers = _find_model_layers(model)
    d = mx.array(_unit(np.random.default_rng(1), 64))
    tokens = mx.array([[3, 9, 27, 5, 15, 7]])

    stock = np.array(lm(tokens))
    with _output_hook(_writer_modules(layers), _project_writes(d, 0.8)):
        projected = np.array(lm(tokens))
    edited = [
        (k, orthogonalize(v, d, 0.8) if is_writer_tensor(k) else v)
        for k, v in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(edited))

    assert not np.allclose(projected, stock, atol=1e-3)
    np.testing.assert_allclose(np.array(lm(tokens)), projected, atol=1e-4)


def test_write_abliterated_checkpoint_edits_writers_and_copies_the_rest(tmp_path):
    rng = np.random.default_rng(2)
    d = _unit(rng, 8)
    shards = {
        "model-00001-of-00002.safetensors": {
            "model.language_model.layers.0.self_attn.o_proj.weight": (8, 6),
            "model.language_model.layers.0.input_layernorm.weight": (8,),
        },
        "model-00002-of-00002.safetensors": {
            "model.language_model.layers.0.mlp.experts.down_proj": (2, 8, 4),
            "mtp.layers.0.mlp.down_proj.weight": (8, 4),
            "mtp.fc.weight": (8, 16),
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

    assert write_abliterated_checkpoint(src, out, d, 1.0) == 3

    for name in shards:
        tensors, metadata = mx.load(str(out / name), return_metadata=True)
        assert metadata == {"format": "pt"}
        for key, value in tensors.items():
            value = np.array(value)
            if is_writer_tensor(key):
                np.testing.assert_allclose(_along(d, value), 0.0, atol=1e-5)
            else:
                np.testing.assert_array_equal(value, originals[key])
    assert json.loads((out / "model.safetensors.index.json").read_text()) == index
    assert json.loads((out / "config.json").read_text()) == {"model_type": "qwen3_5"}
