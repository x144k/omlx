"""Tests for omlx.abliteration."""

import json
import tomllib
from dataclasses import astuple
from pathlib import Path

import numpy as np
import pytest

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten

    from omlx.abliteration import (
        ARCHITECTURES,
        Activations,
        EditPlan,
        EditSpec,
        WriterEdit,
        _edit_hook,
        _tail_logp,
        _truncated_kl,
        _units,
        builtin_prompts,
        cleaned_direction,
        orthogonalize,
        protected_basis,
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


def _plan(units, direction, attn, mlp, norm):
    per_kind = {"attn": attn, "mlp": mlp}
    strengths = np.array([per_kind[u.kind][u.layer] for u in units])
    edits = {
        (u.layer, u.path): WriterEdit(s, direction)
        for u, s in zip(units, strengths)
        if s > 0
    }
    return EditPlan(EditSpec("matched", 0, 1.0, norm), direction, strengths, edits)


def test_orthogonalize_removes_the_direction_and_can_keep_norms():
    rng = np.random.default_rng(0)
    d = _unit(rng, 8)
    other = rng.standard_normal(8).astype(np.float32)
    other -= (other @ d) * d
    for shape in [(8, 5), (3, 8, 5)]:
        w = rng.standard_normal(shape).astype(np.float32)
        plain = np.array(orthogonalize(mx.array(w), mx.array(d), 0.75, "none"))
        np.testing.assert_allclose(_along(d, plain), 0.25 * _along(d, w), atol=1e-5)
        np.testing.assert_allclose(_along(other, plain), _along(other, w), atol=1e-5)

        columns = np.array(orthogonalize(mx.array(w), mx.array(d), 1.0, "columns"))
        np.testing.assert_allclose(_along(d, columns), 0.0, atol=1e-5)
        np.testing.assert_allclose(
            np.linalg.norm(columns, axis=-2), np.linalg.norm(w, axis=-2), rtol=1e-5
        )

        rows = np.array(orthogonalize(mx.array(w), mx.array(d), 1.0, "rows"))
        np.testing.assert_allclose(
            np.linalg.norm(rows, axis=-1), np.linalg.norm(w, axis=-1), rtol=1e-5
        )


def test_writer_target_maps_decoder_writers_to_layer_children():
    writers = {
        ("qwen3_5_moe", "model.language_model.layers.0.linear_attn.out_proj.weight"): (
            0,
            "linear_attn",
            "weight",
        ),
        ("llama", "model.layers.3.self_attn.o_proj.bias"): (3, "self_attn", "bias"),
        ("qwen3_5_moe", "model.language_model.layers.2.mlp.experts.down_proj"): (
            2,
            "mlp",
            "weight",
        ),
        ("flint", "model.layers.1.mlp.experts.7.down_proj.weight"): (
            1,
            "mlp",
            "weight",
        ),
        ("spark2_5", "model.layers.5.self_attn.out_proj.weight"): (
            5,
            "self_attn",
            "weight",
        ),
        ("bailing_hybrid", "model.layers.7.attention.dense.weight"): (
            7,
            "attention",
            "weight",
        ),
        ("step3p7", "model.layers.4.moe.down_proj.weight"): (4, "mlp", "weight"),
        ("step3p7", "model.layers.4.share_expert.down_proj.weight"): (
            4,
            "mlp",
            "weight",
        ),
        ("gemma4", "model.language_model.layers.6.experts.down_proj"): (
            6,
            "experts",
            "weight",
        ),
        ("longcat_flash_lite_sparse", "model.layers.0.self_attn.1.o_proj.weight"): (
            0,
            "self_attn.1",
            "weight",
        ),
        ("longcat_flash_lite_sparse", "model.layers.2.mlps.0.down_proj.weight"): (
            2,
            "mlps.0",
            "weight",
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
        return Activations(layers, np.zeros((0, 6)), np.zeros(1))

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
    harmless = Activations(np.repeat(rows[:, None], 3, axis=1), np.zeros((0, 8)), 0)
    harmful = Activations(
        np.tile(e[0] + e[1] + e[3], (2, 3, 1)), np.zeros((0, 8)), np.zeros(1)
    )
    none = np.zeros((0, 8), dtype=np.float32)

    plain = refusal_directions(harmful, harmless, none)[1]
    cleaned = cleaned_direction(harmful, harmless, none, 1)

    np.testing.assert_allclose(plain, (e[1] + e[3]) / np.sqrt(2), atol=1e-6)
    np.testing.assert_allclose(cleaned, e[1], atol=1e-6)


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


def _edited_parameters(model, plan, arch):
    edited = []
    for key, value in tree_flatten(model.parameters()):
        target = writer_target(key, arch)
        if target is not None and target[:2] in plan.edits:
            edit = plan.edits[target[:2]]
            d = mx.array(edit.direction)
            value = orthogonalize(value, d, edit.strength, plan.spec.norm)
        edited.append((key, value))
    return tree_unflatten(edited)


@pytest.mark.parametrize("norm", ["none", "columns", "rows"])
@pytest.mark.parametrize(
    "make_model, model_type",
    [(_qwen3_5_model, "qwen3_5"), (_qwen3_5_moe_model, "qwen3_5_moe")],
)
def test_edit_hook_matches_orthogonalized_weights(make_model, model_type, norm):
    mx.random.seed(3)
    model = make_model()
    mx.eval(model.parameters())
    arch = ARCHITECTURES[model_type]
    lm = model.language_model
    _, layers = _find_model_layers(model)
    units = _units(layers, arch)
    plan = _plan(
        units,
        _unit(np.random.default_rng(1), 64),
        [0.0, 1.0, 0.5, 0.25],
        [0.8, 0.0, 1.0, 0.4],
        norm,
    )
    # 40 tokens send the MoE block down its sorted-expert path.
    tokens = mx.array([[(7 * i + 3) % 96 for i in range(40)]])

    stock = np.array(lm(tokens))
    with _edit_hook(lm, units, plan, arch):
        hooked = np.array(lm(tokens))
    model.update(_edited_parameters(model, plan, arch))

    assert not np.allclose(hooked, stock, atol=1e-3)
    np.testing.assert_allclose(np.array(lm(tokens)), hooked, atol=1e-4)


def test_edit_hook_raises_when_a_writer_call_is_bypassed(monkeypatch):
    mx.random.seed(3)
    model = _qwen3_5_model()
    arch = ARCHITECTURES["qwen3_5"]
    lm = model.language_model
    _, layers = _find_model_layers(model)
    units = _units(layers, arch)
    plan = _plan(
        units, _unit(np.random.default_rng(1), 64), [0.0] * 4, [1.0] * 4, "none"
    )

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
    edit = WriterEdit(1.0, d)
    edits = {(0, "self_attn"): edit, (1, "mlp"): edit}
    plan = EditPlan(EditSpec("matched", 0, 1.0), d, np.ones(2), edits)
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
