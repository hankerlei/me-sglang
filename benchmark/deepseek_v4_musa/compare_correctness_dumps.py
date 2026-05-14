#!/usr/bin/env python3
"""Compare two bench_one_batch --correctness-test dump files."""

from __future__ import annotations

import argparse
from typing import Any

import torch


def _load(path: str) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def _tensor_diff(name: str, ref: torch.Tensor | None, cand: torch.Tensor | None) -> str:
    if ref is None and cand is None:
        return f"{name}: missing in both dumps"
    if ref is None or cand is None:
        return f"{name}: missing mismatch ref={ref is None} cand={cand is None}"
    if tuple(ref.shape) != tuple(cand.shape):
        return f"{name}: shape mismatch ref={tuple(ref.shape)} cand={tuple(cand.shape)}"
    diff = (ref.float() - cand.float()).abs()
    ref_top1 = ref.float().argmax(dim=-1).tolist()
    cand_top1 = cand.float().argmax(dim=-1).tolist()
    return (
        f"{name}: shape={tuple(ref.shape)} max_abs={diff.max().item():.6g} "
        f"mean_abs={diff.mean().item():.6g} top1_match={ref_top1 == cand_top1}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--require-logits-allclose", action="store_true")
    parser.add_argument("--logits-atol", type=float, default=1e-2)
    parser.add_argument("--logits-rtol", type=float, default=1e-2)
    args = parser.parse_args()

    ref = _load(args.ref)
    cand = _load(args.candidate)
    ok = True

    for key in ("input_ids", "cut_len", "output_len"):
        match = ref.get(key) == cand.get(key)
        print(f"{key}: match={match}")
        ok = ok and match

    output_match = ref.get("output_ids") == cand.get("output_ids")
    text_match = ref.get("output_texts") == cand.get("output_texts")
    print(f"output_ids: match={output_match}")
    print(f"output_texts: match={text_match}")
    ok = ok and output_match and text_match

    for name in ("prefill_first_half_logits", "prefill_final_logits"):
        ref_tensor = ref.get(name)
        cand_tensor = cand.get(name)
        print(_tensor_diff(name, ref_tensor, cand_tensor))
        if args.require_logits_allclose and ref_tensor is not None and cand_tensor is not None:
            ok = ok and torch.allclose(
                ref_tensor.float(),
                cand_tensor.float(),
                atol=args.logits_atol,
                rtol=args.logits_rtol,
            )

    ref_decode_ids = ref.get("decode_next_token_ids", [])
    cand_decode_ids = cand.get("decode_next_token_ids", [])
    decode_ids_match = ref_decode_ids == cand_decode_ids
    print(f"decode_next_token_ids: match={decode_ids_match}")
    ok = ok and decode_ids_match

    ref_decode_logits = ref.get("decode_logits", [])
    cand_decode_logits = cand.get("decode_logits", [])
    print(
        "decode_logits_steps: "
        f"ref={len(ref_decode_logits)} candidate={len(cand_decode_logits)}"
    )
    for step, (ref_tensor, cand_tensor) in enumerate(
        zip(ref_decode_logits, cand_decode_logits)
    ):
        print(_tensor_diff(f"decode_logits[{step}]", ref_tensor, cand_tensor))
        if args.require_logits_allclose:
            ok = ok and torch.allclose(
                ref_tensor.float(),
                cand_tensor.float(),
                atol=args.logits_atol,
                rtol=args.logits_rtol,
            )

    print(f"RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
