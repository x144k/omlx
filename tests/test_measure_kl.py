# SPDX-License-Identifier: Apache-2.0
"""Tests for scripts/measure_kl.py."""

import contextlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from omlx.admin.benchmark import _load_bench_corpus
from scripts import measure_kl
from scripts.measure_kl import CORPORA, compare, top_k_reference

_REF = [[0.5, 0.3, 0.15, 0.05], [0.7, 0.1, 0.1, 0.1]]
_QUANT = [[0.3, 0.4, 0.2, 0.1], [0.7, 0.1, 0.1, 0.1]]


def _score(k: int):
    ids, top, rest = top_k_reference(mx.log(mx.array(_REF)), k)
    kl, same, delta_p = compare(mx.log(mx.array(_QUANT)), ids, top, rest)
    return kl.tolist(), same.tolist(), delta_p.tolist()


def test_compare_buckets_the_mass_outside_the_reference_top_k():
    kl, same, delta_p = _score(2)

    bucketed = (
        0.5 * math.log(0.5 / 0.3)
        + 0.3 * math.log(0.3 / 0.4)
        + 0.2 * math.log(0.2 / 0.3)
    )
    assert kl == pytest.approx([bucketed, 0.0], abs=1e-6)
    assert same == [False, True]
    assert delta_p == pytest.approx([-0.2, 0.0], abs=1e-6)


def test_compare_matches_full_kl_when_one_token_is_outside_the_top_k():
    kl, _, _ = _score(3)

    full = sum(p * math.log(p / q) for p, q in zip(_REF[0], _QUANT[0]))
    assert kl == pytest.approx([full, 0.0], abs=1e-6)


def test_bench_corpora_are_held_out_from_calibration_data():
    package = Path(__file__).parents[1] / "omlx"
    calibration = "\n".join(
        text
        for name in (
            "oq_calibration_data.json",
            "oqe_calibration_data.json",
            "oqe_refine_calibration_data.json",
        )
        for texts in json.loads((package / name).read_text(encoding="utf-8")).values()
        for text in texts
    )
    for corpus in CORPORA:
        text = _load_bench_corpus(corpus)
        probes = [text[i : i + 80] for i in range(0, len(text) - 80, len(text) // 200)]
        assert [probe for probe in probes if probe in calibration] == []


def test_load_sends_qwen4_moe_through_the_vlm_path(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    language_model, tokenizer = object(), object()
    monkeypatch.setattr(
        measure_kl, "maybe_apply_pre_load_patches", lambda *a, **k: None
    )
    monkeypatch.setattr(
        measure_kl,
        "_force_qwen4_exp_sanitize_on_load",
        lambda path: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        measure_kl,
        "vlm_load",
        lambda path, lazy: (
            SimpleNamespace(language_model=language_model),
            SimpleNamespace(tokenizer=tokenizer),
        ),
    )
    monkeypatch.setattr(measure_kl, "load_text_model", lambda path: ("text", "text"))

    assert measure_kl.load(tmp_path) == (language_model, tokenizer)
