#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Next-token KL divergence of a quantized model against its original model.

Reference mode runs the original model over evenly spaced windows of the
bundled benchmark corpora and stores, for every position, its top-k token IDs
and log-probs and the log of the probability mass outside them. Compare mode
runs a quantized model on the same token IDs and reports KL(P_ref || P_quant)
per position, top-1 agreement, and the change in the probability that the
quantized model gives the reference's top token.

The KL covers the reference top k plus one bucket for the rest of the
vocabulary. It is a lower bound on the full-vocabulary KL and reaches it as
the reference mass outside the top k goes to zero.

Windows follow the oQe model cards: each corpus is tokenized once without
special tokens, and window i of N starts at i * ((n_tokens - length) // (N - 1)).
Every position of a window is scored in one forward pass without a KV cache.

    python scripts/measure_kl.py /path/to/original --ref-dir ref --mode reference
    python scripts/measure_kl.py /path/to/quantized --ref-dir ref --mode compare \\
        --out quantized.json

--dtype casts the model's floating-point weights, so its activations run in
that dtype. Scoring a model cast this way against a reference from the same
model shows how far rounding alone moves the logits. A quantized model whose
KL is at that floor cannot be told apart from the original by this test.

    python scripts/measure_kl.py /path/to/quantized --ref-dir ref-q --mode reference
    python scripts/measure_kl.py /path/to/quantized --ref-dir ref-q --mode compare \\
        --dtype float16 --out floor.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm.utils import load as vlm_load

from omlx.admin.benchmark import _load_bench_corpus
from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
from omlx.model_settings import is_qwen4_exp_model_type
from omlx.utils.model_loading import load_text_model, maybe_apply_pre_load_patches

CORPORA = ("code_python", "novel_en")


def windows(tokenizer, corpus: str, count: int, length: int) -> np.ndarray:
    ids = tokenizer.encode(_load_bench_corpus(corpus), add_special_tokens=False)
    stride = (len(ids) - length) // (count - 1)
    return np.array([ids[i * stride : i * stride + length] for i in range(count)])


def load(path: Path):
    """Load like the server: Qwen4-Exp goes through the VLM engine's path."""
    config = json.loads((path / "config.json").read_text())
    if not is_qwen4_exp_model_type(config.get("model_type")):
        return load_text_model(str(path))
    maybe_apply_pre_load_patches(str(path), for_vlm=True)
    with _force_qwen4_exp_sanitize_on_load(path):
        model, processor = vlm_load(str(path), lazy=True)
    return model.language_model, processor.tokenizer


def log_probs(model, row: np.ndarray) -> mx.array:
    logits = model(mx.array(row)[None])
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = getattr(logits, "logits", logits)
    logits = logits[0].astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def _rest_log_mass(logp: mx.array, ids: mx.array) -> mx.array:
    rest = mx.put_along_axis(logp, ids, mx.array(-mx.inf, logp.dtype), axis=-1)
    return mx.logsumexp(rest, axis=-1)


def top_k_reference(logp: mx.array, k: int) -> tuple[mx.array, mx.array, mx.array]:
    """Return the top-k token IDs and log-probs of each row, highest first.

    The third array holds the log of each row's probability mass outside them.
    """
    ids = mx.argpartition(logp, kth=logp.shape[-1] - k, axis=-1)[:, -k:]
    top = mx.take_along_axis(logp, ids, axis=-1)
    order = mx.argsort(-top, axis=-1)
    ids = mx.take_along_axis(ids, order, axis=-1)
    return ids, mx.take_along_axis(top, order, axis=-1), _rest_log_mass(logp, ids)


def compare(
    logq: mx.array, ids: mx.array, ref_top: mx.array, ref_rest: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    """Score quantized log-probs against a top-k reference row by row.

    Returns KL(P_ref || P_quant) over the reference top k plus the remaining
    mass, whether both models pick the same top token, and
    P_quant(t) - P_ref(t) for the reference top token t.
    """
    top = mx.take_along_axis(logq, ids, axis=-1)
    kl = mx.sum(mx.exp(ref_top) * (ref_top - top), axis=-1) + mx.exp(ref_rest) * (
        ref_rest - _rest_log_mass(logq, ids)
    )
    same = mx.argmax(logq, axis=-1) == ids[:, 0]
    return kl, same, mx.exp(top[:, 0]) - mx.exp(ref_top[:, 0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--ref-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("reference", "compare"), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument(
        "--top-k",
        type=int,
        default=1024,
        help="reference log-probs stored per position (reference mode)",
    )
    parser.add_argument("--dtype", choices=("float16", "float32"))
    args = parser.parse_args()

    start = time.time()
    model, tokenizer = load(args.model)
    if args.dtype:
        model.set_dtype(getattr(mx, args.dtype))
    print(f"loaded {args.model.name} in {time.time() - start:.0f}s", flush=True)
    args.ref_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.ref_dir / "reference.json"
    results = {
        "model": str(args.model),
        "dtype": args.dtype,
        "count": args.count,
        "length": args.length,
    }
    if args.mode == "reference":
        meta = {"model": str(args.model), "dtype": args.dtype, "top_k": args.top_k}
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    else:
        results["reference"] = json.loads(meta_path.read_text())
    for corpus in CORPORA:
        rows = windows(tokenizer, corpus, args.count, args.length)
        token_path = args.ref_dir / f"{corpus}_tokens.npy"
        if args.mode == "reference":
            np.save(token_path, rows)
        elif not np.array_equal(np.load(token_path), rows):
            raise SystemExit(f"{corpus}: tokenization differs from the reference")
        kls, agree, delta_p = [], [], []
        for i, row in enumerate(rows):
            logp = log_probs(model, row)
            ref_path = args.ref_dir / f"{corpus}_{i:02d}.npz"
            if args.mode == "reference":
                if args.top_k >= logp.shape[-1]:
                    raise SystemExit(
                        f"--top-k must be below the vocabulary size {logp.shape[-1]}"
                    )
                ids, top, rest = top_k_reference(logp, args.top_k)
                mx.eval(ids, top, rest)
                np.savez(
                    ref_path, ids=np.array(ids), top=np.array(top), rest=np.array(rest)
                )
                continue
            ref = np.load(ref_path)
            kl, same, dp = compare(
                logp, mx.array(ref["ids"]), mx.array(ref["top"]), mx.array(ref["rest"])
            )
            mx.eval(kl, same, dp)
            kls.append(np.array(kl))
            agree.append(np.array(same))
            delta_p.append(np.array(dp))
        if args.mode == "compare":
            kl = np.concatenate(kls)
            results[corpus] = {
                "tokens": int(kl.size),
                "mean_kl": float(kl.mean()),
                "median_kl": float(np.median(kl)),
                "p99_kl": float(np.percentile(kl, 99)),
                "top1_agreement": float(np.concatenate(agree).mean()),
                "mean_delta_p": float(np.concatenate(delta_p).mean()),
            }
            print(corpus, json.dumps(results[corpus]), flush=True)
        else:
            print(
                f"{corpus}: stored {len(rows)} x {args.length} reference rows",
                flush=True,
            )
    results["seconds"] = round(time.time() - start)
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
