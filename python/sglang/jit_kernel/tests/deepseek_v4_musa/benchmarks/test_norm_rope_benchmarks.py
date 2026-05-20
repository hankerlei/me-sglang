# Migrated from the former monolithic DeepSeekV4 MUSA test file.

from __future__ import annotations

import importlib.util

import inspect
import logging

import os

import re

import sys

import time

import types

from dataclasses import dataclass

from typing import Callable

import pytest

import torch

from ..utils import MUSA_OPS, REPO_ROOT, get_musa_device

@dataclass(frozen=True)
class _BenchResult:
    name: str
    kernel_ms: float
    torch_ms: float
    bytes_rw: int
    kernel_host_ms: float | None = None
    torch_host_ms: float | None = None

    @property
    def kernel_gbps(self) -> float:
        return self.bytes_rw / (self.kernel_ms * 1.0e-3) / 1.0e9

    @property
    def torch_gbps(self) -> float:
        return self.bytes_rw / (self.torch_ms * 1.0e-3) / 1.0e9

    @property
    def speedup(self) -> float:
        return self.torch_ms / self.kernel_ms

def _require_benchmark_env() -> None:
    if os.environ.get("SGLANG_RUN_DEEPSEEK_V4_MUSA_BENCHMARK") != "1":
        pytest.skip("set SGLANG_RUN_DEEPSEEK_V4_MUSA_BENCHMARK=1 to run DeepSeek V4 MUSA benchmarks")
    pytest.importorskip("tilelang")
    logging.getLogger("tilelang.cache.kernel_cache").setLevel(logging.ERROR)
    get_musa_device()

def _sync() -> None:
    getattr(torch, "musa").synchronize()

def _bench_ms(fn: Callable[[], object], *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync()
    return (time.perf_counter() - start) * 1.0e3 / iters

def _bench_device_ms(fn: Callable[[], object], *, warmup: int = 5, iters: int = 20) -> float:
    musa = getattr(torch, "musa")
    for _ in range(warmup):
        fn()
    _sync()
    events = []
    for _ in range(iters):
        start = musa.Event(enable_timing=True)
        end = musa.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        events.append((start, end))
    _sync()
    return sum(start.elapsed_time(end) for start, end in events) / iters

def _time_once(fn: Callable[[], object]) -> tuple[object, float]:
    _sync()
    start = time.perf_counter()
    result = fn()
    _sync()
    return result, (time.perf_counter() - start) * 1.0e3

def _num_bytes(*tensors: torch.Tensor) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)

def _source_evidence(fn: Callable[..., object]) -> dict[str, int]:
    source = inspect.getsource(inspect.unwrap(fn))
    return {
        "for_count": len(re.findall(r"\bfor\s+", source)),
        "serial": source.count("T.serial"),
        "parallel": source.count("T.Parallel"),
        "unroll": source.count("T.unroll"),
        "vectorized": source.count("T.vectorized"),
        "reduce_sum": source.count("T.reduce_sum"),
        "thread_binding": source.count("T.get_thread_binding"),
        "tx0": len(re.findall(r"tx\s*==\s*0", source)),
        "scalar_denominator": source.count("denominator[0]"),
        "positions_storage": source.count("positions_storage"),
        "positions_base_offset": source.count("positions_base_offset"),
        "positions_stride": source.count("positions_stride"),
        "strided_tensor": source.count("T.StridedTensor"),
        "positions_index": source.count("positions[token_id]"),
        "contiguous": source.count("contiguous"),
        "cache_u8_store": source.count("cache_u8["),
        "cache_fp8_store": source.count("cache_fp8["),
        "cache_bf16_store": source.count("cache_bf16[") + source.count("cache_bf16x2[") + source.count("cache_u32["),
        "tile_id_zero": source.count("tile_id == 0"),
    }

def _report_source_evidence(name: str, evidence: dict[str, int]) -> None:
    formatted = " ".join(f"{key}={value}" for key, value in evidence.items())
    print(f"SOURCE {name}: {formatted}")

def _compress_prefill_bytes_rw(
    kv_score_input: torch.Tensor,
    indices: torch.Tensor,
    num_tokens: int,
    compress_rows: list[tuple[int, int, int, int]],
    write_rows: list[tuple[int, int, int, int]],
    head_dim: int,
    compress_ratio: int,
) -> int:
    float_bytes = kv_score_input.element_size()
    int32_bytes = indices.element_size()
    out_zero_bytes = num_tokens * head_dim * float_bytes
    write_cols = head_dim * (4 if compress_ratio == 4 else 2)
    write_bytes = len(write_rows) * (3 * int32_bytes + int32_bytes + write_cols * float_bytes * 2)
    slots = 8 if compress_ratio == 4 else 128
    reduce_bytes = 0
    for _ragged_id, _batch_id, _position, _window_len in compress_rows:
        row_plan_bytes = 4 * int32_bytes + int32_bytes
        kv_score_bytes = slots * 2 * head_dim * float_bytes
        ape_bytes = slots * head_dim * float_bytes
        out_bytes = head_dim * float_bytes
        reduce_bytes += row_plan_bytes + kv_score_bytes + ape_bytes + out_bytes
    return out_zero_bytes + write_bytes + reduce_bytes

def _report(result: _BenchResult) -> None:
    host_text = ""
    if result.kernel_host_ms is not None:
        host_text += f" kernel_host={result.kernel_host_ms:.4f} ms"
    if result.torch_host_ms is not None:
        host_text += f" torch_host={result.torch_host_ms:.4f} ms"
    print(
        f"BENCH {result.name}: "
        f"kernel_device_event={result.kernel_ms:.4f} ms "
        f"torch_device_event={result.torch_ms:.4f} ms "
        f"device_event_speedup={result.speedup:.2f}x "
        f"kernel_bw={result.kernel_gbps:.2f} GB/s "
        f"torch_bw={result.torch_gbps:.2f} GB/s "
        f"bytes_rw={result.bytes_rw}"
        f"{host_text}"
    )

def _record(
    name: str,
    kernel_fn: Callable[[], object],
    torch_fn: Callable[[], object],
    bytes_rw: int,
    *,
    warmup: int = 5,
    iters: int = 20,
) -> _BenchResult:
    result = _BenchResult(
        name=name,
        kernel_ms=_bench_device_ms(kernel_fn, warmup=warmup, iters=iters),
        torch_ms=_bench_device_ms(torch_fn, warmup=warmup, iters=iters),
        bytes_rw=bytes_rw,
        kernel_host_ms=_bench_ms(kernel_fn, warmup=warmup, iters=iters),
        torch_host_ms=_bench_ms(torch_fn, warmup=warmup, iters=iters),
    )
    _report(result)
    return result

def _record_kernel_only(
    name: str,
    kernel_fn: Callable[[], object],
    bytes_rw: int,
    *,
    warmup: int = 5,
    iters: int = 20,
    ref_check_ms: float | None = None,
) -> _BenchResult:
    kernel_ms = _bench_device_ms(kernel_fn, warmup=warmup, iters=iters)
    host_ms = _bench_ms(kernel_fn, warmup=warmup, iters=iters)
    kernel_gbps = bytes_rw / (kernel_ms * 1.0e-3) / 1.0e9
    ref_text = "" if ref_check_ms is None else f" ref_check={ref_check_ms:.4f} ms"
    print(
        f"BENCH {name}: "
        f"kernel_device_event={kernel_ms:.4f} ms "
        f"kernel_host={host_ms:.4f} ms "
        f"kernel_bw={kernel_gbps:.2f} GB/s "
        f"bytes_rw={bytes_rw}"
        f"{ref_text}"
    )
    return _BenchResult(
        name=name,
        kernel_ms=kernel_ms,
        torch_ms=float("nan"),
        bytes_rw=bytes_rw,
        kernel_host_ms=host_ms,
    )

def _rmsnorm_ref(q: torch.Tensor, eps: float) -> torch.Tensor:
    return (q.float() * torch.rsqrt(q.float().pow(2).mean(dim=-1, keepdim=True) + eps)).to(q.dtype)

def _weighted_rmsnorm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, eps)

def _parse_weighted_rmsnorm_serving_cases() -> list[tuple[str, int, int]]:
    raw = os.environ.get(
        "SGLANG_DEEPSEEK_V4_MUSA_RMSNORM_SERVING_CASES",
        (
            "b1_i128,b4_i128,b8_i128,b16_i128,b32_i128,"
            "b16_i512,b16_i1024,b1_i4096,b1_i8192,b4_i4096,"
            "b4_i8192,b8_i4096"
        ),
    )
    cases: list[tuple[str, int, int]] = []
    for item in raw.split(","):
        label = item.strip().lower()
        if not label:
            continue
        batch = 0
        input_len = 0
        for part in label.split("_"):
            if part.startswith("b"):
                batch = int(part[1:])
            elif part.startswith("i"):
                input_len = int(part[1:])
        if batch <= 0 or input_len <= 0:
            raise ValueError(
                "SGLANG_DEEPSEEK_V4_MUSA_RMSNORM_SERVING_CASES entries must "
                f"use labels like 'b16_i128', got {item!r}"
            )
        cases.append((label, batch, input_len))
    return cases

def _fused_rope_ref(x: torch.Tensor, freqs: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    x_pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    cos = freqs.real[positions]
    sin = freqs.imag[positions]
    while cos.dim() < x_pairs.dim() - 1:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    out = torch.empty_like(x_pairs)
    out[..., 0] = x_pairs[..., 0] * cos - x_pairs[..., 1] * sin
    out[..., 1] = x_pairs[..., 0] * sin + x_pairs[..., 1] * cos
    return out.flatten(-2).to(x.dtype)

def _hadamard_ref(x: torch.Tensor, scale: float) -> torch.Tensor:
    out = x.float().clone()
    step = 1
    while step < out.shape[-1]:
        reshaped = out.reshape(*out.shape[:-1], -1, step * 2)
        left = reshaped[..., :step].clone()
        right = reshaped[..., step : step * 2].clone()
        reshaped[..., :step] = left + right
        reshaped[..., step : step * 2] = left - right
        step *= 2
    return out.mul_(scale).to(x.dtype)

def _rope_hadamard_ref(
    q: torch.Tensor,
    freqs: torch.Tensor,
    positions: torch.Tensor,
    scale: float = 128.0 ** -0.5,
) -> torch.Tensor:
    rotated = q.float().clone()
    rotated[..., -64:] = _fused_rope_ref(q[..., -64:], freqs, positions).float()
    return _hadamard_ref(rotated, scale).to(q.dtype)

def _hadamard_decomposed_run(x: torch.Tensor, scale: float) -> torch.Tensor:
    try:
        from sgl_kernel import hadamard_transform
    except ModuleNotFoundError:
        return _hadamard_ref(x, scale)
    return hadamard_transform(x, scale=scale)

def _fused_norm_rope_ref(
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    freqs: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    normalized = (kv.float() * torch.rsqrt(kv.float().pow(2).mean(dim=-1, keepdim=True) + eps)) * weight.float()
    rope_dim = freqs.shape[-1] * 2
    rope_part = normalized if kv.shape[-1] == rope_dim else normalized[..., -rope_dim:]
    rope_pairs = rope_part.reshape(*rope_part.shape[:-1], -1, 2)
    cos = freqs.real[positions]
    sin = freqs.imag[positions]
    while cos.dim() < rope_pairs.dim() - 1:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    rotated = torch.empty_like(rope_pairs)
    rotated[..., 0] = rope_pairs[..., 0] * cos - rope_pairs[..., 1] * sin
    rotated[..., 1] = rope_pairs[..., 0] * sin + rope_pairs[..., 1] * cos
    rotated = rotated.flatten(-2)
    if kv.shape[-1] == rope_dim:
        normalized = rotated
    else:
        normalized[..., -rope_dim:] = rotated
    return normalized.to(kv.dtype)

def _hash_topk_ref(
    router_logits: torch.Tensor,
    input_ids: torch.Tensor,
    tid2eid: torch.Tensor,
    num_fused_shared_experts: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    routed_ids = tid2eid[input_ids].to(torch.int64)
    routed_scores = torch.nn.functional.softplus(router_logits).sqrt().gather(1, routed_ids.long())
    routed_scores = routed_scores / routed_scores.sum(dim=-1, keepdim=True)
    if num_fused_shared_experts == 0:
        return routed_scores.to(torch.float32), routed_ids
    shared_ids = torch.arange(
        router_logits.shape[1],
        router_logits.shape[1] + num_fused_shared_experts,
        device=router_logits.device,
        dtype=torch.int64,
    ).expand(router_logits.shape[0], -1)
    shared_weights = torch.full(
        (router_logits.shape[0], num_fused_shared_experts),
        1.0 / routed_scaling_factor,
        device=router_logits.device,
        dtype=torch.float32,
    )
    return torch.cat([routed_scores.to(torch.float32), shared_weights], dim=1), torch.cat([routed_ids, shared_ids], dim=1)

def _mask_topk_ref(topk_ids: torch.Tensor, num_token_non_padded: torch.Tensor) -> torch.Tensor:
    out = topk_ids.clone()
    row_ids = torch.arange(out.shape[0], device=out.device).view(-1, 1)
    valid_rows = num_token_non_padded.to(device=out.device, dtype=row_ids.dtype).view(1, 1)
    out.masked_fill_(row_ids >= valid_rows, -1)
    return out

def _topk_transform_ref(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    page_size: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    page_bits = (page_size - 1).bit_length() if page_size > 1 else 0
    page_mask = page_size - 1
    batch_size, max_seq_len = scores.shape
    positions = torch.arange(max_seq_len, device=scores.device).unsqueeze(0)
    valid_mask = positions < seq_lens.view(-1, 1)
    masked_scores = scores.masked_fill(~valid_mask, float("-inf"))
    actual_k = min(topk, max_seq_len)
    _, raw_indices = torch.topk(masked_scores, k=actual_k, dim=1, largest=True, sorted=False)
    raw_indices = raw_indices.to(torch.int32)
    if actual_k < topk:
        raw_indices = torch.cat(
            [raw_indices, torch.zeros((batch_size, topk - actual_k), device=scores.device, dtype=torch.int32)], dim=1
        )
    gathered_scores = scores.gather(1, raw_indices.clamp(min=0).long())
    valid_topk = gathered_scores != float("-inf")
    if actual_k < topk:
        valid_topk &= torch.arange(topk, device=scores.device).view(1, -1) < actual_k
    needs_sequential = seq_lens <= topk
    if needs_sequential.any():
        sequential_indices = torch.arange(topk, device=scores.device, dtype=torch.int32).expand(batch_size, -1)
        sequential_valid = sequential_indices < seq_lens.view(-1, 1)
        raw_indices = torch.where(needs_sequential.view(-1, 1), torch.where(sequential_valid, sequential_indices, -1), raw_indices)
        valid_topk = torch.where(needs_sequential.view(-1, 1), sequential_valid, valid_topk)
    page_idx = raw_indices >> page_bits
    offset_in_page = raw_indices & page_mask
    physical_pages = torch.gather(page_tables, dim=1, index=page_idx.clamp(min=0).long())
    page_indices = ((physical_pages << page_bits) | offset_in_page).to(torch.int32)
    return torch.where(valid_topk, page_indices, -1), torch.where(valid_topk, raw_indices, -1)

def _assert_topk_sets_match(got: torch.Tensor, ref: torch.Tensor) -> None:
    got_cpu = torch.sort(got.cpu(), dim=1).values
    ref_cpu = torch.sort(ref.cpu(), dim=1).values
    torch.testing.assert_close(got_cpu, ref_cpu, rtol=0, atol=0)

def _paged_mqa_metadata_ref(seq_lens: torch.Tensor, page_size: int, num_sm: int) -> torch.Tensor:
    assert page_size == 64
    seq_lens = seq_lens.view(-1).to(torch.int32)
    work = torch.div(seq_lens + 255, 256, rounding_mode="floor")
    prefix_end = torch.cumsum(work, dim=0)
    total_work = int(work.sum().item())
    expected = []
    for i in range(num_sm + 1):
        target = i * (total_work // num_sm) + min(i, total_work % num_sm)
        q = int(torch.searchsorted(prefix_end, torch.tensor(target, device=seq_lens.device), right=True).item())
        if q >= seq_lens.numel():
            expected.append([seq_lens.numel(), 0])
        else:
            expected.append([q, target - int((prefix_end[q] - work[q]).item())])
    return torch.tensor(expected, device=seq_lens.device, dtype=torch.int32)

def _flashmla_ref(input: torch.Tensor, cache: torch.Tensor, indices: torch.Tensor, page_size: int) -> torch.Tensor:
    out = cache.clone()
    k_nope_fp8, k_rope_bf16, scale_k_nope_ue8m0 = MUSA_OPS._pack_flashmla_cache_rows(input.contiguous())
    MUSA_OPS._store_flashmla_cache_rows(out, indices.contiguous(), k_nope_fp8, k_rope_bf16, scale_k_nope_ue8m0, page_size)
    return out

def _moe_align_ref(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = topk_ids.flatten().to(torch.int32)
    numel = flat.numel()
    max_padded = numel + (num_experts + 1) * (block_size - 1)
    max_num_blocks = (max_padded + block_size - 1) // block_size
    sorted_token_ids = torch.full((max_padded,), numel, device=topk_ids.device, dtype=torch.int32)
    expert_ids = torch.empty((max_num_blocks,), device=topk_ids.device, dtype=torch.int32)

    padded_offsets = [0]
    write_offsets = []
    flat_cpu = flat.cpu()
    for expert in range(num_experts):
        count = int((flat_cpu == expert).sum().item())
        padded = ((count + block_size - 1) // block_size) * block_size
        write_offsets.append(padded_offsets[-1])
        padded_offsets.append(padded_offsets[-1] + padded)

    num_tokens_post_pad = torch.tensor([padded_offsets[-1]], device=topk_ids.device, dtype=torch.int32)
    for expert in range(num_experts):
        start_block = padded_offsets[expert] // block_size
        end_block = padded_offsets[expert + 1] // block_size
        if end_block > start_block:
            expert_ids[start_block:end_block] = expert

    flat_list = flat_cpu.tolist()
    for token_expert_idx, expert in enumerate(flat_list):
        slot = write_offsets[expert]
        sorted_token_ids[slot] = token_expert_idx
        write_offsets[expert] += 1

    return sorted_token_ids, expert_ids, num_tokens_post_pad

def _load_moe_align_block_size():
    saved_modules = {name: sys.modules.get(name) for name in ("sglang", "sglang.srt", "sglang.srt.utils")}
    sglang_module = types.ModuleType("sglang")
    srt_module = types.ModuleType("sglang.srt")
    utils_module = types.ModuleType("sglang.srt.utils")
    utils_module.__dict__["is_cuda"] = lambda: False
    utils_module.__dict__["is_hip"] = lambda: False
    utils_module.__dict__["is_musa"] = lambda: True
    sys.modules["sglang"] = sglang_module
    sys.modules["sglang.srt"] = srt_module
    sys.modules["sglang.srt.utils"] = utils_module
    sglang_module.__dict__["srt"] = srt_module
    srt_module.__dict__["utils"] = utils_module
    try:
        align_path = REPO_ROOT / "python" / "sglang" / "srt" / "layers" / "moe" / "fused_moe_triton" / "moe_align_block_size.py"
        spec = importlib.util.spec_from_file_location("benchmark_moe_align_block_size", align_path)
        assert spec is not None and spec.loader is not None
        align_module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(align_module)
        except ImportError as exc:
            pytest.skip(f"sgl_kernel moe_align_block_size unavailable: {exc}")
        return align_module.moe_align_block_size
    finally:
        for name, module in saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module

def _assert_moe_align_matches(
    got_sorted: torch.Tensor,
    got_expert_ids: torch.Tensor,
    got_num_tokens_post_pad: torch.Tensor,
    ref_sorted: torch.Tensor,
    ref_expert_ids: torch.Tensor,
    ref_num_tokens_post_pad: torch.Tensor,
    block_size: int,
) -> None:
    got_post_pad = int(got_num_tokens_post_pad.cpu().item())
    ref_post_pad = int(ref_num_tokens_post_pad.cpu().item())
    assert got_post_pad == ref_post_pad
    if got_post_pad == 0:
        return
    valid_blocks = (got_post_pad + block_size - 1) // block_size
    torch.testing.assert_close(got_sorted[:got_post_pad].cpu(), ref_sorted[:ref_post_pad].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(got_expert_ids[:valid_blocks].cpu(), ref_expert_ids[:valid_blocks].cpu(), rtol=0, atol=0)

def _benchmark_moe_align_shape(
    device: torch.device,
    *,
    num_tokens: int,
    topk: int,
    num_experts: int,
    block_size: int,
    label: str,
) -> None:
    moe_align_block_size = _load_moe_align_block_size()
    topk_ids = ((torch.arange(num_tokens * topk, device=device, dtype=torch.int64).reshape(num_tokens, topk) * 17) + 3) % num_experts
    try:
        got_sorted, got_expert_ids, got_post_pad = moe_align_block_size(topk_ids, block_size, num_experts)
    except (RuntimeError, ValueError, NotImplementedError) as exc:
        pytest.skip(f"MUSA moe_align_block_size real kernel unavailable: {exc}")
    ref_sorted, ref_expert_ids, ref_post_pad = _moe_align_ref(topk_ids, block_size, num_experts)
    _assert_moe_align_matches(got_sorted, got_expert_ids, got_post_pad, ref_sorted, ref_expert_ids, ref_post_pad, block_size)
    _record(
        f"P7.moe_align_block_size_{label}",
        lambda: moe_align_block_size(topk_ids, block_size, num_experts),
        lambda: _moe_align_ref(topk_ids, block_size, num_experts),
        _num_bytes(topk_ids, got_sorted, got_expert_ids, got_post_pad),
        warmup=3,
        iters=10,
    )

@dataclass(frozen=True)
class _PrefillPlan:
    compress_ratio: int
    compress_plan: torch.Tensor
    write_plan: torch.Tensor

def _pack_prefill_rows(rows: list[tuple[int, int, int, int]], device: torch.device) -> torch.Tensor:
    if not rows:
        return torch.empty((0, 16), device=device, dtype=torch.uint8)
    return torch.tensor(rows, dtype=torch.int32).view(torch.uint8).reshape(len(rows), 16).to(device=device).contiguous()

def _prefill_plan_ref(
    compress_ratio: int,
    seq_lens: torch.Tensor,
    extend_lens: torch.Tensor,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    is_overlap = compress_ratio == 4
    effective_ratio = compress_ratio * (1 + int(is_overlap))
    compress_rows = []
    write_rows = []
    counter = 0
    for batch_id, (seq_len_tensor, extend_len_tensor) in enumerate(zip(seq_lens.cpu(), extend_lens.cpu())):
        seq_len = int(seq_len_tensor.item())
        extend_len = int(extend_len_tensor.item())
        prefix_len = seq_len - extend_len
        base_pos = seq_len // compress_ratio * compress_ratio
        start_write_pos = base_pos - compress_ratio if is_overlap and base_pos >= compress_ratio else base_pos
        for j in range(extend_len):
            position = prefix_len + j
            row = (counter + j, batch_id, position, effective_ratio - min(j + 1, effective_ratio))
            if (position + 1) % compress_ratio == 0:
                compress_rows.append(row)
            if position >= start_write_pos:
                write_rows.append(row)
        counter += extend_len
    return compress_rows, write_rows

def _compress_ref(kv: torch.Tensor, score: torch.Tensor, ape: torch.Tensor) -> torch.Tensor:
    weights = torch.softmax(score.float() + ape.float(), dim=0)
    return torch.sum(kv.float() * weights, dim=0)

def _ratio4_prefill_ref(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    compress_rows: list[tuple[int, int, int, int]],
    write_rows: list[tuple[int, int, int, int]],
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    buffer = kv_score_buffer.clone()
    out = torch.zeros((kv_score_input.shape[0], head_dim), device=kv_score_input.device, dtype=kv_score_input.dtype)
    index_list = indices.cpu().tolist()
    for ragged_id, batch_id, position, _window_len in write_rows:
        buffer[index_list[batch_id], position % 8] = kv_score_input[ragged_id]
    for ragged_id, batch_id, position, window_len in compress_rows:
        index = index_list[batch_id]
        seq_len = position + 1
        kv_window = []
        score_window = []
        for i in range(8):
            src = buffer[index, (seq_len + i) % 8] if i < window_len else kv_score_input[ragged_id + i - 7]
            src = src.reshape(4, head_dim)
            kv_window.append(src[0] if i < 4 else src[1])
            score_window.append(src[2] if i < 4 else src[3])
        if seq_len == 4:
            for i in range(4):
                kv_window[i] = torch.zeros_like(kv_window[i])
                score_window[i] = torch.full_like(score_window[i], -1e9)
        out[ragged_id] = _compress_ref(torch.stack(kv_window), torch.stack(score_window), ape)
    return out, buffer

def _ratio4_prefill_ref_batched_cpu(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    compress_rows: list[tuple[int, int, int, int]],
    write_rows: list[tuple[int, int, int, int]],
    head_dim: int,
) -> torch.Tensor:
    buffer = kv_score_buffer.cpu().clone()
    kv_score_input_cpu = kv_score_input.cpu()
    indices_cpu = indices.cpu().long()
    out = torch.zeros((kv_score_input.shape[0], head_dim), dtype=kv_score_input.dtype)
    if write_rows:
        write_plan = torch.tensor(write_rows, dtype=torch.long)
        buffer[indices_cpu[write_plan[:, 1]], write_plan[:, 2] % 8] = kv_score_input_cpu[write_plan[:, 0]]
    if not compress_rows:
        return out

    compress_plan = torch.tensor(compress_rows, dtype=torch.long)
    ragged_ids = compress_plan[:, 0]
    batch_ids = compress_plan[:, 1]
    positions = compress_plan[:, 2]
    window_lens = compress_plan[:, 3]
    block_ids = indices_cpu[batch_ids]
    seq_lens = positions + 1

    kv_window = []
    score_window = []
    for slot in range(8):
        from_buffer = slot < window_lens
        buffer_src = buffer[block_ids, (seq_lens + slot) % 8].reshape(-1, 4, head_dim)
        input_src = kv_score_input_cpu[ragged_ids + slot - 7].reshape(-1, 4, head_dim)
        kv_slot = torch.where(from_buffer.view(-1, 1), buffer_src[:, 0 if slot < 4 else 1], input_src[:, 0 if slot < 4 else 1])
        score_slot = torch.where(from_buffer.view(-1, 1), buffer_src[:, 2 if slot < 4 else 3], input_src[:, 2 if slot < 4 else 3])
        kv_window.append(kv_slot)
        score_window.append(score_slot)

    kv = torch.stack(kv_window, dim=1).float()
    score = torch.stack(score_window, dim=1).float()
    cold_start = seq_lens == 4
    if cold_start.any():
        kv[cold_start, :4] = 0
        score[cold_start, :4] = -1e9
    weights = torch.softmax(score + ape.cpu().float().unsqueeze(0), dim=1)
    out[ragged_ids] = torch.sum(kv * weights, dim=1).to(out.dtype)
    return out

def _ratio128_prefill_ref(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    compress_rows: list[tuple[int, int, int, int]],
    write_rows: list[tuple[int, int, int, int]],
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    buffer = kv_score_buffer.clone()
    out = torch.zeros((kv_score_input.shape[0], head_dim), device=kv_score_input.device, dtype=kv_score_input.dtype)
    index_list = indices.cpu().tolist()
    for ragged_id, batch_id, position, _window_len in write_rows:
        buffer[index_list[batch_id], position % 128] = kv_score_input[ragged_id]
    for ragged_id, batch_id, _position, window_len in compress_rows:
        index = index_list[batch_id]
        kv_window = []
        score_window = []
        for i in range(128):
            src = buffer[index, i] if i < window_len else kv_score_input[ragged_id + i - 127]
            src = src.reshape(2, head_dim)
            kv_window.append(src[0])
            score_window.append(src[1])
        out[ragged_id] = _compress_ref(torch.stack(kv_window), torch.stack(score_window), ape)
    return out, buffer

def _ratio128_prefill_ref_batched_cpu(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    compress_rows: list[tuple[int, int, int, int]],
    write_rows: list[tuple[int, int, int, int]],
    head_dim: int,
) -> torch.Tensor:
    buffer = kv_score_buffer.cpu().clone()
    kv_score_input_cpu = kv_score_input.cpu()
    indices_cpu = indices.cpu().long()
    out = torch.zeros((kv_score_input.shape[0], head_dim), dtype=kv_score_input.dtype)
    if write_rows:
        write_plan = torch.tensor(write_rows, dtype=torch.long)
        buffer[indices_cpu[write_plan[:, 1]], write_plan[:, 2] % 128] = kv_score_input_cpu[write_plan[:, 0]]
    if not compress_rows:
        return out

    compress_plan = torch.tensor(compress_rows, dtype=torch.long)
    ragged_ids = compress_plan[:, 0]
    batch_ids = compress_plan[:, 1]
    window_lens = compress_plan[:, 3]
    block_ids = indices_cpu[batch_ids]

    kv_window = []
    score_window = []
    for slot in range(128):
        from_buffer = slot < window_lens
        buffer_src = buffer[block_ids, slot].reshape(-1, 2, head_dim)
        input_src = kv_score_input_cpu[ragged_ids + slot - 127].reshape(-1, 2, head_dim)
        kv_window.append(torch.where(from_buffer.view(-1, 1), buffer_src[:, 0], input_src[:, 0]))
        score_window.append(torch.where(from_buffer.view(-1, 1), buffer_src[:, 1], input_src[:, 1]))

    kv = torch.stack(kv_window, dim=1).float()
    score = torch.stack(score_window, dim=1).float()
    weights = torch.softmax(score + ape.cpu().float().unsqueeze(0), dim=1)
    out[ragged_ids] = torch.sum(kv * weights, dim=1).to(out.dtype)
    return out

def _compress_prefill_inputs(
    device: torch.device,
    compress_ratio: int,
    *,
    batch_size: int | None = None,
    extend_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, _PrefillPlan, list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], int]:
    head_dim = 64
    if batch_size is None:
        batch_size = 8
    if extend_len is None:
        extend_len = 512 if compress_ratio == 4 else 1024
    prefix_len = compress_ratio * 8
    seq_lens_cpu = torch.full((batch_size,), prefix_len + extend_len, dtype=torch.int32)
    extend_lens_cpu = torch.full((batch_size,), extend_len, dtype=torch.int32)
    compress_rows, write_rows = _prefill_plan_ref(compress_ratio, seq_lens_cpu, extend_lens_cpu)
    num_tokens = int(extend_lens_cpu.sum().item())
    num_blocks = batch_size * 2
    indices = (torch.arange(batch_size, device=device, dtype=torch.int32) * 2) % num_blocks
    if compress_ratio == 4:
        kv_score_buffer = torch.randn((num_blocks, 8, head_dim * 4), device=device, dtype=torch.float32) / 13
        kv_score_input = torch.randn((num_tokens, head_dim * 4), device=device, dtype=torch.float32) / 17
        ape = torch.randn((8, head_dim), device=device, dtype=torch.float32) / 19
    else:
        kv_score_buffer = torch.randn((num_blocks, 128, head_dim * 2), device=device, dtype=torch.float32) / 13
        kv_score_input = torch.randn((num_tokens, head_dim * 2), device=device, dtype=torch.float32) / 17
        ape = torch.randn((128, head_dim), device=device, dtype=torch.float32) / 19
    plan = _PrefillPlan(
        compress_ratio,
        _pack_prefill_rows(compress_rows, device),
        _pack_prefill_rows(write_rows, device),
    )
    return kv_score_buffer, kv_score_input, ape, indices, plan, compress_rows, write_rows, head_dim

def _compress_prefill_run(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    plan: _PrefillPlan,
    head_dim: int,
    compress_ratio: int,
) -> torch.Tensor:
    return MUSA_OPS.compress_forward_musa(
        kv_score_buffer.clone(),
        kv_score_input,
        ape,
        indices,
        plan,
        head_dim=head_dim,
        compress_ratio=compress_ratio,
    )

def _compress_prefill_ref(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    compress_rows: list[tuple[int, int, int, int]],
    write_rows: list[tuple[int, int, int, int]],
    head_dim: int,
    compress_ratio: int,
) -> torch.Tensor:
    if compress_ratio == 4:
        return _ratio4_prefill_ref_batched_cpu(
            kv_score_buffer, kv_score_input, ape, indices, compress_rows, write_rows, head_dim
        )
    return _ratio128_prefill_ref_batched_cpu(
        kv_score_buffer, kv_score_input, ape, indices, compress_rows, write_rows, head_dim
    )

@dataclass(frozen=True)
class _DecodePlan:
    seq_lens: torch.Tensor
    compress_ratio: int

def _compress_decode_inputs(
    device: torch.device,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, _DecodePlan, int]:
    head_dim = 128
    num_tokens = 256
    num_blocks = 512
    if compress_ratio == 4:
        kv_score_buffer = torch.randn((num_blocks, 8, head_dim * 4), device=device, dtype=torch.float32) / 13
        kv_score_input = torch.randn((num_tokens, head_dim * 4), device=device, dtype=torch.float32) / 17
        ape = torch.randn((8, head_dim), device=device, dtype=torch.float32) / 19
        seq_lens = (torch.arange(num_tokens, device=device, dtype=torch.int32) + 1) * compress_ratio
    else:
        kv_score_buffer = torch.randn((num_blocks, 128, head_dim * 2), device=device, dtype=torch.float32) / 13
        kv_score_input = torch.randn((num_tokens, head_dim * 2), device=device, dtype=torch.float32) / 17
        ape = torch.randn((128, head_dim), device=device, dtype=torch.float32) / 19
        seq_lens = (torch.arange(num_tokens, device=device, dtype=torch.int32) + 1) * compress_ratio
    indices = torch.arange(num_tokens, device=device, dtype=torch.int32) % num_blocks
    return kv_score_buffer, kv_score_input, ape, indices, _DecodePlan(seq_lens, compress_ratio), head_dim

def _compress_decode_run(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    plan: _DecodePlan,
    head_dim: int,
    compress_ratio: int,
) -> torch.Tensor:
    return MUSA_OPS.compress_forward_musa(
        kv_score_buffer.clone(),
        kv_score_input,
        ape,
        indices,
        plan,
        head_dim=head_dim,
        compress_ratio=compress_ratio,
    )

def _compress_ratio4_decode_ref(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    buffer = kv_score_buffer.cpu().clone()
    kv_score_input_cpu = kv_score_input.cpu()
    ape_cpu = ape.cpu()
    out = torch.zeros((kv_score_input.shape[0], head_dim), dtype=kv_score_input.dtype)
    index_list = indices.cpu().tolist()
    seq_len_list = seq_lens.cpu().tolist()
    for token in range(kv_score_input.shape[0]):
        block = index_list[token]
        seq_len = seq_len_list[token]
        buffer[block, (seq_len - 1) % 8] = kv_score_input_cpu[token]
        if seq_len % 4 != 0:
            continue
        kv_window = []
        score_window = []
        for i in range(8):
            src = buffer[block, (seq_len + i) % 8].reshape(4, head_dim)
            kv_window.append(src[0] if i < 4 else src[1])
            score_window.append(src[2] if i < 4 else src[3])
        if seq_len == 4:
            for i in range(4):
                kv_window[i] = torch.zeros_like(kv_window[i])
                score_window[i] = torch.full_like(score_window[i], -1e9)
        out[token] = _compress_ref(torch.stack(kv_window), torch.stack(score_window), ape_cpu)
    return out

def _compress_ratio128_decode_ref(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    buffer = kv_score_buffer.cpu().clone()
    kv_score_input_cpu = kv_score_input.cpu()
    ape_cpu = ape.cpu()
    indices_cpu = indices.cpu().long()
    seq_lens_cpu = seq_lens.cpu()
    token_ids = torch.arange(kv_score_input.shape[0])
    write_slots = (seq_lens_cpu - 1) % 128
    buffer[indices_cpu, write_slots.long()] = kv_score_input_cpu
    out = torch.zeros((kv_score_input.shape[0], head_dim), dtype=kv_score_input.dtype)
    active = seq_lens_cpu % 128 == 0
    if active.any():
        window = buffer[indices_cpu[active]].reshape(int(active.sum().item()), 128, 2, head_dim)
        weights = torch.softmax(window[:, :, 1, :].float() + ape_cpu.float().unsqueeze(0), dim=1)
        out[token_ids[active]] = torch.sum(window[:, :, 0, :].float() * weights, dim=1).to(out.dtype)
    return out

def _compress_decode_ref(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    plan: _DecodePlan,
    head_dim: int,
    compress_ratio: int,
) -> torch.Tensor:
    if compress_ratio == 4:
        return _compress_ratio4_decode_ref(kv_score_buffer, kv_score_input, ape, indices, plan.seq_lens, head_dim)
    return _compress_ratio128_decode_ref(kv_score_buffer, kv_score_input, ape, indices, plan.seq_lens, head_dim)

def _production_rope_inputs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rope_dim = 64
    q_full = torch.arange(1 * 8 * 512, device=device, dtype=torch.float32).reshape(1, 8, 512).to(torch.bfloat16) / 997
    kv_full = torch.arange(1 * 512, device=device, dtype=torch.float32).reshape(1, 512).to(torch.bfloat16) / 257
    freqs = torch.ones((1048576, rope_dim // 2), device=device, dtype=torch.complex64)
    positions = torch.zeros((1,), device=device, dtype=torch.int64)
    return q_full, kv_full, freqs, positions

def _production_fused_rope_run(
    q_full: torch.Tensor,
    kv_full: torch.Tensor,
    freqs: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out = q_full.clone()
    kv_out = kv_full.clone()
    MUSA_OPS.fused_rope_musa(q_out[..., -64:], kv_out[..., -64:].unsqueeze(1), freqs, positions)
    return q_out, kv_out

def _production_fused_rope_ref(
    q_full: torch.Tensor,
    kv_full: torch.Tensor,
    freqs: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_ref = q_full.clone()
    kv_ref = kv_full.clone()
    q_ref[..., -64:] = _fused_rope_ref(q_full[..., -64:], freqs, positions)
    kv_ref[..., -64:] = _fused_rope_ref(kv_full[..., -64:].unsqueeze(1), freqs, positions).squeeze(1)
    return q_ref, kv_ref

_NORM_ROPE_SERVING_SHAPES = [
    pytest.param("decode_b1", 1, 8, 512, 64, id="decode-b1"),
    pytest.param("decode_b16", 16, 8, 512, 64, id="decode-b16"),
    pytest.param("prefill_t128", 128, 8, 512, 64, id="prefill-t128"),
    pytest.param("prefill_t2048", 2048, 8, 512, 64, id="prefill-t2048"),
]

_NORM_ROPE_LARGE_SHAPES = [
    pytest.param("large_t8192", 8192, 8, 512, 64, id="large-t8192"),
    pytest.param("large_t32768", 32768, 8, 512, 64, id="large-t32768"),
    pytest.param("large_t65536", 65536, 8, 512, 64, id="large-t65536"),
    pytest.param("xl_t131072", 131072, 8, 512, 64, id="xl-t131072"),
]

_ROPE_HADAMARD_SERVING_SHAPES = [
    pytest.param("decode_t1", 1, 64, id="decode-t1"),
    pytest.param("decode_t16", 16, 64, id="decode-t16"),
    pytest.param("decode_t32", 32, 64, id="decode-t32"),
    pytest.param("prefill_t128", 128, 64, id="prefill-t128"),
    pytest.param("prefill_t512", 512, 64, id="prefill-t512"),
    pytest.param("prefill_t2048", 2048, 64, id="prefill-t2048"),
    pytest.param("prefill_t8192", 8192, 64, id="prefill-t8192"),
]

_HADAMARD128_SERVING_SHAPES = [
    pytest.param("decode_t1", 1, 64, id="decode-t1"),
    pytest.param("decode_t16", 16, 64, id="decode-t16"),
    pytest.param("decode_t32", 32, 64, id="decode-t32"),
    pytest.param("prefill_t128", 128, 64, id="prefill-t128"),
    pytest.param("prefill_t512", 512, 64, id="prefill-t512"),
    pytest.param("prefill_t2048", 2048, 64, id="prefill-t2048"),
    pytest.param("prefill_t8192", 8192, 64, id="prefill-t8192"),
]

def _flat_storage(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.as_strided((tensor.untyped_storage().nbytes() // tensor.element_size(),), (1,), storage_offset=0)

def _sample_positions(num_tokens: int, device: torch.device) -> torch.Tensor:
    if num_tokens <= 8:
        return torch.arange(num_tokens, device=device, dtype=torch.int64)
    return torch.tensor(
        [0, 1, 7, num_tokens // 4, num_tokens // 2, num_tokens - 8, num_tokens - 2, num_tokens - 1],
        device=device,
        dtype=torch.int64,
    )

def _rope_direct_run(
    x: torch.Tensor,
    freqs: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    got = x.clone()
    kernel = MUSA_OPS._musa_kernels._tilelang_rope_inplace_kernel(
        str(got.dtype).split(".")[-1],
        got.shape[-1],
        got.shape[-2] if got.dim() >= 3 else 1,
        False,
        str(positions.dtype).split(".")[-1],
    )
    freqs_real_imag = torch.view_as_real(freqs).contiguous()
    kernel(
        _flat_storage(got),
        freqs_real_imag,
        positions,
        int(got.storage_offset()),
        int(got.stride(0)),
        int(got.stride(-2)) if got.dim() >= 3 else 0,
        int(got.stride(-1)),
    )
    return got

def _fused_norm_rope_direct_run(
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    freqs: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    got = kv.clone()
    freqs_real_imag = torch.view_as_real(freqs)
    kernel = MUSA_OPS._musa_kernels._tilelang_fused_norm_rope_inplace_kernel(
        got.shape[-1],
        freqs.shape[-1] * 2,
        got.dtype,
        str(positions.dtype).split(".")[-1],
    )
    kernel(
        got,
        weight,
        freqs_real_imag,
        positions,
        eps,
    )
    return got

def _benchmark_mask_topk_shape(
    device: torch.device,
    *,
    num_tokens: int,
    topk: int,
    valid_tokens: int,
    dtype: torch.dtype,
    label: str,
) -> _BenchResult:
    topk_ids = (torch.arange(num_tokens * topk, device=device, dtype=torch.int64).reshape(num_tokens, topk) * 37) % 256
    topk_ids = topk_ids.to(dtype)
    num_token_non_padded = torch.tensor([valid_tokens], device=device, dtype=torch.int32)
    got = MUSA_OPS.mask_topk_ids_musa(topk_ids.clone(), num_token_non_padded)
    ref = _mask_topk_ref(topk_ids, num_token_non_padded)
    torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=0, atol=0)
    return _record(
        f"P2.mask_topk_ids_musa_{label}_{str(dtype).split('.')[-1]}",
        lambda: MUSA_OPS.mask_topk_ids_musa(topk_ids.clone(), num_token_non_padded),
        lambda: _mask_topk_ref(topk_ids, num_token_non_padded),
        _num_bytes(topk_ids, topk_ids, num_token_non_padded),
        warmup=10,
        iters=50,
    )

def _benchmark_topk_transform_shape(
    device: torch.device,
    *,
    batch_size: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> tuple[_BenchResult, _BenchResult]:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((batch_size, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, batch_size, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(batch_size * pages_per_seq, device=device, dtype=torch.int32).reshape(batch_size, pages_per_seq)
    metadata = torch.zeros((batch_size + 1, 4), device=device, dtype=torch.int32)
    out_page = torch.empty((batch_size, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((batch_size, topk), device=device, dtype=torch.int32) if write_raw else None

    MUSA_OPS.topk_transform_512_musa(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)
    v1_result = _record(
        f"P3.topk_transform_512_musa_select_{'raw' if write_raw else 'page'}_{label}",
        lambda: MUSA_OPS.topk_transform_512_musa(
            scores,
            seq_lens,
            page_tables,
            torch.empty_like(out_page),
            page_size,
            torch.empty_like(out_raw) if write_raw and out_raw is not None else None,
        ),
        lambda: _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk),
        _num_bytes(scores, seq_lens, page_tables, out_page) + (_num_bytes(out_raw) if out_raw is not None else 0),
        warmup=10,
        iters=50,
    )

    out_v2 = torch.empty((batch_size, topk), device=device, dtype=torch.int32)
    MUSA_OPS.topk_transform_512_v2_musa(scores, seq_lens, page_tables, out_v2, page_size, metadata)
    _assert_topk_sets_match(out_v2, ref_page)
    v2_result = _record(
        f"P3.topk_transform_512_v2_musa_metadata_{label}",
        lambda: MUSA_OPS.topk_transform_512_v2_musa(scores, seq_lens, page_tables, torch.empty_like(out_v2), page_size, metadata),
        lambda: _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)[0],
        _num_bytes(scores, seq_lens, page_tables, metadata, out_v2),
        warmup=10,
        iters=50,
    )
    return v1_result, v2_result

def _benchmark_compressor_prefill_shape(
    device: torch.device,
    *,
    compress_ratio: int,
    batch_size: int,
    extend_len: int,
    label: str,
) -> _BenchResult:
    (
        kv_score_buffer,
        kv_score_input,
        ape,
        indices,
        plan,
        compress_rows,
        write_rows,
        head_dim,
    ) = _compress_prefill_inputs(device, compress_ratio, batch_size=batch_size, extend_len=extend_len)
    got = _compress_prefill_run(kv_score_buffer, kv_score_input, ape, indices, plan, head_dim, compress_ratio)
    _sync()
    ref, ref_check_ms = _time_once(
        lambda: _compress_prefill_ref(
            kv_score_buffer.clone(),
            kv_score_input,
            ape,
            indices,
            compress_rows,
            write_rows,
            head_dim,
            compress_ratio,
        )
    )
    torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=1e-4, atol=1e-4)
    return _record_kernel_only(
        f"P6.compress_forward_musa_prefill_ratio{compress_ratio}_{label}",
        lambda: _compress_prefill_run(kv_score_buffer, kv_score_input, ape, indices, plan, head_dim, compress_ratio),
        _compress_prefill_bytes_rw(
            kv_score_input,
            indices,
            got.shape[0],
            compress_rows,
            write_rows,
            head_dim,
            compress_ratio,
        ),
        warmup=3,
        iters=10,
        ref_check_ms=ref_check_ms,
    )

def _compress_prefill_shape_params() -> list[pytest.ParameterSet]:
    params = []
    base_extend_lens = (128, 256, 512, 1024, 2048, 4096)
    long_extend_lens_by_batch = {
        1: (8192, 16384, 32768),
        2: (8192, 16384, 32768),
        4: (8192, 16384),
        8: (8192, 16384),
        16: (8192,),
        32: (8192,),
        64: (8192,),
    }
    for compress_ratio in (4, 128):
        for batch_size in (1, 2, 4, 8, 16, 32, 64):
            for extend_len in base_extend_lens:
                label = f"b{batch_size}_e{extend_len}"
                params.append(
                    pytest.param(
                        compress_ratio,
                        batch_size,
                        extend_len,
                        label,
                        id=f"ratio{compress_ratio}-{label}",
                    )
                )
            for extend_len in long_extend_lens_by_batch[batch_size]:
                label = f"b{batch_size}_e{extend_len}"
                params.append(
                    pytest.param(
                        compress_ratio,
                        batch_size,
                        extend_len,
                        label,
                        id=f"ratio{compress_ratio}-long-{label}",
                    )
                )
    return params

def test_p8_rope_source_evidence_reports_strided_positions_contract(
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = _source_evidence(MUSA_OPS._musa_kernels._tilelang_rope_inplace_kernel)
    _report_source_evidence("P8.rope_musa", evidence)
    captured = capsys.readouterr().out
    assert "SOURCE P8.rope_musa:" in captured
    assert "strided_tensor=" in captured
    assert "positions_index=" in captured
    assert evidence["strided_tensor"] >= 1
    assert evidence["positions_index"] >= 1
    assert evidence["positions_storage"] == 0
    assert evidence["positions_base_offset"] == 0

def test_p8_fused_norm_rope_source_evidence_reports_stride_storage_contract(
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = _source_evidence(MUSA_OPS._musa_kernels._tilelang_fused_norm_rope_inplace_kernel)
    _report_source_evidence("P8.fused_norm_rope_musa", evidence)
    captured = capsys.readouterr().out
    assert "SOURCE P8.fused_norm_rope_musa:" in captured
    assert "strided_tensor=" in captured
    assert "positions_index=" in captured
    assert evidence["strided_tensor"] >= 2
    assert evidence["positions_index"] >= 2
    assert evidence["positions_storage"] == 0
    assert evidence["positions_base_offset"] == 0
    assert evidence["contiguous"] == 0
    assert evidence["parallel"] >= 1
    assert evidence["tx0"] == 0

def test_p1_fused_rope_production_tail_view_tilelang_benchmark_vs_torch_reference() -> None:
    _require_benchmark_env()
    device = get_musa_device()
    prod_q_full, prod_kv_full, prod_freqs, prod_positions = _production_rope_inputs(device)
    got_prod_q, got_prod_kv = _production_fused_rope_run(prod_q_full, prod_kv_full, prod_freqs, prod_positions)
    ref_prod_q, ref_prod_kv = _production_fused_rope_ref(prod_q_full, prod_kv_full, prod_freqs, prod_positions)
    torch.testing.assert_close(got_prod_q.cpu(), ref_prod_q.cpu(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got_prod_kv.cpu(), ref_prod_kv.cpu(), rtol=1e-2, atol=1e-2)
    _record(
        "P1.fused_rope_musa_production_tail_view",
        lambda: _production_fused_rope_run(prod_q_full, prod_kv_full, prod_freqs, prod_positions),
        lambda: _production_fused_rope_ref(prod_q_full, prod_kv_full, prod_freqs, prod_positions),
        _num_bytes(
            prod_q_full[..., -64:],
            prod_kv_full[..., -64:],
            prod_q_full[..., -64:],
            prod_kv_full[..., -64:],
            prod_freqs[: prod_positions.numel()],
            prod_positions,
        ),
        warmup=10,
        iters=50,
    )

def test_p1_rmsnorm_rope_tilelang_benchmarks_vs_torch_reference() -> None:
    _require_benchmark_env()
    device = get_musa_device()
    eps = 1e-5
    num_tokens = 256
    hidden_size = 512
    num_heads = 4
    rope_head_dim = 64
    q = torch.randn((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    rope_input = torch.randn((num_tokens, num_heads, rope_head_dim), device=device, dtype=torch.bfloat16)
    norm_tokens = 32
    norm_hidden_size = 512
    kv = (torch.arange(norm_tokens * norm_hidden_size, device=device, dtype=torch.float32).reshape(norm_tokens, norm_hidden_size) / 4099).to(torch.bfloat16)
    weight = torch.linspace(0.75, 1.25, steps=norm_hidden_size, device=device, dtype=torch.bfloat16)
    rope_freqs = torch.polar(
        torch.ones((num_tokens, rope_head_dim // 2), device=device, dtype=torch.float32),
        torch.randn((num_tokens, rope_head_dim // 2), device=device, dtype=torch.float32),
    ).to(torch.complex64)
    norm_rope_freqs = torch.ones((1048576, 32), device=device, dtype=torch.complex64)
    positions = torch.arange(num_tokens, device=device, dtype=torch.int64)
    norm_positions = torch.arange(norm_tokens, device=device, dtype=torch.int64)

    got_rms = MUSA_OPS.rmsnorm_self_musa(q, eps)
    torch.testing.assert_close(got_rms.cpu(), _rmsnorm_ref(q, eps).cpu(), rtol=1e-2, atol=1e-2)
    _record(
        "P1.rmsnorm_self_musa",
        lambda: MUSA_OPS.rmsnorm_self_musa(q, eps),
        lambda: _rmsnorm_ref(q, eps),
        _num_bytes(q, got_rms),
    )

    got_rope = rope_input.clone()
    MUSA_OPS.fused_rope_musa(got_rope, None, rope_freqs, positions)
    torch.testing.assert_close(
        got_rope.cpu(),
        _fused_rope_ref(rope_input, rope_freqs, positions).cpu(),
        rtol=1e-2,
        atol=1e-2,
    )
    _record(
        "P1.fused_rope_musa",
        lambda: MUSA_OPS.fused_rope_musa(rope_input.clone(), None, rope_freqs, positions),
        lambda: _fused_rope_ref(rope_input, rope_freqs, positions),
        _num_bytes(rope_input, rope_input, rope_freqs, positions),
    )

    got_fused = kv.clone()
    MUSA_OPS.fused_norm_rope_inplace_musa(got_fused, weight, eps, norm_rope_freqs, norm_positions)
    torch.testing.assert_close(
        got_fused.cpu(),
        _fused_norm_rope_ref(kv, weight, eps, norm_rope_freqs, norm_positions).cpu(),
        rtol=1e-2,
        atol=1e-2,
    )
    _record(
        "P1.fused_norm_rope_inplace_musa",
        lambda: MUSA_OPS.fused_norm_rope_inplace_musa(kv.clone(), weight, eps, norm_rope_freqs, norm_positions),
        lambda: _fused_norm_rope_ref(kv, weight, eps, norm_rope_freqs, norm_positions),
        _num_bytes(kv, kv, weight, norm_positions) + norm_tokens * (rope_head_dim // 2) * norm_rope_freqs.element_size(),
    )

@pytest.mark.parametrize(
    ("label", "num_rows", "hidden_size", "row_stride"),
    [
        pytest.param("prefill_h512_s1536", 2048, 512, 1536, id="prefill-h512-strided"),
        pytest.param("prefill_h1024_s1536", 2048, 1024, 1536, id="prefill-h1024-strided"),
        pytest.param("prefill_h4096_contig", 2048, 4096, 4096, id="prefill-h4096-contig"),
        pytest.param("decode_h512_s1536", 16, 512, 1536, id="decode-h512-strided"),
        pytest.param("decode_h1024_s1536", 16, 1024, 1536, id="decode-h1024-strided"),
        pytest.param("decode_h4096_contig", 16, 4096, 4096, id="decode-h4096-contig"),
    ],
)
def test_p1_weighted_rmsnorm_dsv4_trace_shape_tuning_benchmarks(
    label: str,
    num_rows: int,
    hidden_size: int,
    row_stride: int,
) -> None:
    _require_benchmark_env()
    device = get_musa_device()
    eps = 1e-6
    torch.manual_seed(0)
    if row_stride == hidden_size:
        x = torch.randn((num_rows, hidden_size), device=device, dtype=torch.bfloat16)
    else:
        storage = torch.randn((num_rows, row_stride), device=device, dtype=torch.bfloat16)
        x = storage[:, :hidden_size]
    weight = torch.linspace(0.75, 1.25, steps=hidden_size, device=device, dtype=torch.bfloat16)
    ref = _weighted_rmsnorm_ref(x, weight, eps)
    public_out = MUSA_OPS.weighted_rmsnorm_musa(x, weight, eps)
    torch.testing.assert_close(public_out.cpu(), ref.cpu(), rtol=1e-2, atol=1e-2)
    _record(
        f"P1.weighted_rmsnorm_public_{label}",
        lambda: MUSA_OPS.weighted_rmsnorm_musa(x, weight, eps),
        lambda: _weighted_rmsnorm_ref(x, weight, eps),
        _num_bytes(x, weight, public_out),
        warmup=10,
        iters=50,
    )
    out_prealloc = torch.empty(tuple(x.shape), device=x.device, dtype=x.dtype)
    MUSA_OPS.weighted_rmsnorm_musa_out(x, weight, out_prealloc, eps)
    torch.testing.assert_close(out_prealloc.cpu(), ref.cpu(), rtol=1e-2, atol=1e-2)
    _record_kernel_only(
        f"P1.weighted_rmsnorm_out_{label}",
        lambda: MUSA_OPS.weighted_rmsnorm_musa_out(x, weight, out_prealloc, eps),
        _num_bytes(x, weight, out_prealloc),
        warmup=10,
        iters=50,
    )
    if row_stride == hidden_size:
        x_inplace = x.clone()
    else:
        storage_inplace = storage.clone()
        x_inplace = storage_inplace[:, :hidden_size]
    MUSA_OPS.weighted_rmsnorm_musa_inplace(x_inplace, weight, eps)
    torch.testing.assert_close(x_inplace.cpu(), ref.cpu(), rtol=1e-2, atol=1e-2)
    _record_kernel_only(
        f"P1.weighted_rmsnorm_inplace_{label}",
        lambda: MUSA_OPS.weighted_rmsnorm_musa_inplace(x_inplace, weight, eps),
        _num_bytes(x_inplace, weight),
        warmup=10,
        iters=50,
    )

    tune_configs = [
        (profile, threads)
        for profile in ("default", "ls", "opt1")
        for threads in (64, 128, 256)
    ]
    if hidden_size == 4096:
        # LS/opt1+t256 has known incorrect reductions on h4096; keep h4096
        # coverage on validated configs and use default+t128 in production.
        tune_configs = [
            ("default", 64),
            ("default", 128),
            ("default", 256),
            ("default", 512),
            ("ls", 64),
            ("ls", 128),
            ("ls", 512),
            ("opt1", 64),
            ("opt1", 128),
            ("opt1", 512),
        ]
    for profile, threads in tune_configs:
        if row_stride == hidden_size:
            kernel = MUSA_OPS._musa_kernels._tilelang_weighted_rmsnorm_kernel(
                hidden_size,
                threads=threads,
                compile_profile=profile,
            )
        else:
            kernel = MUSA_OPS._musa_kernels._tilelang_weighted_rmsnorm_strided_kernel(
                hidden_size,
                row_stride=row_stride,
                threads=threads,
                compile_profile=profile,
            )
        out = torch.empty(tuple(x.shape), device=x.device, dtype=x.dtype)
        kernel(x, weight, out, eps)
        torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=1e-2, atol=1e-2)
        _record_kernel_only(
            f"P1.tune_weighted_rmsnorm_{label}_{profile}_t{threads}",
            lambda kernel=kernel, out=out: kernel(x, weight, out, eps),
            _num_bytes(x, weight, out),
            warmup=10,
            iters=50,
        )


def test_p1_weighted_rmsnorm_dsv4_serving_case_benchmarks() -> None:
    _require_benchmark_env()
    device = get_musa_device()
    eps = 1e-6
    hidden_specs = [
        ("h512_s1536", 512, 1536),
        ("h1024_s1536", 1024, 1536),
        ("h4096_contig", 4096, 4096),
    ]
    for case_label, batch, input_len in _parse_weighted_rmsnorm_serving_cases():
        num_rows = batch * input_len
        for hidden_label, hidden_size, row_stride in hidden_specs:
            torch.manual_seed(0)
            if row_stride == hidden_size:
                x = torch.randn((num_rows, hidden_size), device=device, dtype=torch.bfloat16)
            else:
                storage = torch.randn((num_rows, row_stride), device=device, dtype=torch.bfloat16)
                x = storage[:, :hidden_size]
            weight = torch.linspace(0.75, 1.25, steps=hidden_size, device=device, dtype=torch.bfloat16)
            ref = _weighted_rmsnorm_ref(x, weight, eps)
            out = MUSA_OPS.weighted_rmsnorm_musa(x, weight, eps)
            torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=1e-2, atol=1e-2)
            _record(
                (
                    f"P1.weighted_rmsnorm_serving_{case_label}_{hidden_label}"
                    f"_rows{num_rows}"
                ),
                lambda x=x, weight=weight: MUSA_OPS.weighted_rmsnorm_musa(x, weight, eps),
                lambda x=x, weight=weight: _weighted_rmsnorm_ref(x, weight, eps),
                _num_bytes(x, weight, out),
                warmup=10,
                iters=50,
            )
            out_prealloc = torch.empty(tuple(x.shape), device=x.device, dtype=x.dtype)
            MUSA_OPS.weighted_rmsnorm_musa_out(x, weight, out_prealloc, eps)
            torch.testing.assert_close(out_prealloc.cpu(), ref.cpu(), rtol=1e-2, atol=1e-2)
            _record_kernel_only(
                (
                    f"P1.weighted_rmsnorm_serving_out_{case_label}_{hidden_label}"
                    f"_rows{num_rows}"
                ),
                lambda x=x, weight=weight, out_prealloc=out_prealloc: MUSA_OPS.weighted_rmsnorm_musa_out(
                    x,
                    weight,
                    out_prealloc,
                    eps,
                ),
                _num_bytes(x, weight, out_prealloc),
                warmup=10,
                iters=50,
            )

@pytest.mark.parametrize(
    ("label", "num_tokens", "num_heads", "hidden_size", "rope_dim"),
    _NORM_ROPE_SERVING_SHAPES,
)
def test_p1_norm_rope_serving_shape_kernel_benchmarks(
    label: str,
    num_tokens: int,
    num_heads: int,
    hidden_size: int,
    rope_dim: int,
) -> None:
    _require_benchmark_env()
    device = get_musa_device()
    eps = 1e-5
    torch.manual_seed(0)
    q = torch.randn((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    rope_input = torch.randn((num_tokens, num_heads, rope_dim), device=device, dtype=torch.bfloat16)
    kv = torch.randn((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    weight = torch.linspace(0.75, 1.25, steps=hidden_size, device=device, dtype=torch.bfloat16)
    freqs = torch.polar(
        torch.ones((max(num_tokens, 1), rope_dim // 2), device=device, dtype=torch.float32),
        torch.randn((max(num_tokens, 1), rope_dim // 2), device=device, dtype=torch.float32),
    ).to(torch.complex64)
    positions = torch.arange(num_tokens, device=device, dtype=torch.int64)

    rms_kernel = MUSA_OPS._musa_kernels._tilelang_rmsnorm_self_kernel(hidden_size)
    rms_out = torch.empty_like(q)
    rms_kernel(q, rms_out, eps)
    torch.testing.assert_close(rms_out.cpu(), _rmsnorm_ref(q, eps).cpu(), rtol=1e-2, atol=1e-2)
    _record_kernel_only(
        f"P1.rmsnorm_self_musa_serving_{label}",
        lambda: rms_kernel(q, rms_out, eps),
        _num_bytes(q, rms_out),
        warmup=10,
        iters=50,
    )

    got_rope = _rope_direct_run(rope_input, freqs, positions)
    torch.testing.assert_close(got_rope.cpu(), _fused_rope_ref(rope_input, freqs, positions).cpu(), rtol=1e-2, atol=1e-2)
    rope_work = rope_input.clone()
    rope_kernel = MUSA_OPS._musa_kernels._tilelang_rope_inplace_kernel(
        str(rope_work.dtype).split(".")[-1],
        rope_work.shape[-1],
        rope_work.shape[-2],
        False,
        str(positions.dtype).split(".")[-1],
    )
    rope_freqs_real_imag = torch.view_as_real(freqs).contiguous()
    rope_storage = _flat_storage(rope_work)
    _record_kernel_only(
        f"P1.rope_inplace_musa_serving_{label}",
        lambda: rope_kernel(
            rope_storage,
            rope_freqs_real_imag,
            positions,
            int(rope_work.storage_offset()),
            int(rope_work.stride(0)),
            int(rope_work.stride(-2)),
            int(rope_work.stride(-1)),
        ),
        _num_bytes(rope_input, rope_input, freqs, positions),
        warmup=10,
        iters=50,
    )

    got_public = kv.clone()
    MUSA_OPS.fused_norm_rope_inplace_musa(got_public, weight, eps, freqs, positions)
    ref_fused = _fused_norm_rope_ref(kv, weight, eps, freqs, positions)
    torch.testing.assert_close(got_public.cpu(), ref_fused.cpu(), rtol=2e-2, atol=2e-2)
    public_work = kv.clone()
    _record_kernel_only(
        f"P1.fused_norm_rope_public_decomposed_serving_{label}",
        lambda: MUSA_OPS.fused_norm_rope_inplace_musa(public_work, weight, eps, freqs, positions),
        _num_bytes(kv, kv, weight, positions) + num_tokens * (rope_dim // 2) * freqs.element_size(),
        warmup=1,
        iters=3,
    )

    got_direct = _fused_norm_rope_direct_run(kv, weight, eps, freqs, positions)
    torch.testing.assert_close(got_direct.cpu(), ref_fused.cpu(), rtol=2e-2, atol=2e-2)
    direct_work = kv.clone()
    direct_freqs_real_imag = torch.view_as_real(freqs)
    direct_kernel = MUSA_OPS._musa_kernels._tilelang_fused_norm_rope_inplace_kernel(
        hidden_size,
        rope_dim,
        direct_work.dtype,
        str(positions.dtype).split(".")[-1],
    )
    _record_kernel_only(
        f"P1.fused_norm_rope_direct_musa_serving_{label}",
        lambda: direct_kernel(direct_work, weight, direct_freqs_real_imag, positions, eps),
        _num_bytes(kv, kv, weight, positions) + num_tokens * (rope_dim // 2) * freqs.element_size(),
        warmup=10,
        iters=30,
    )

@pytest.mark.parametrize(("label", "num_tokens", "num_heads"), _HADAMARD128_SERVING_SHAPES)
def test_p1_hadamard128_micro_kernel_benchmarks(
    label: str,
    num_tokens: int,
    num_heads: int,
) -> None:
    _require_benchmark_env()
    device = get_musa_device()
    torch.manual_seed(0)
    x = torch.randn((num_tokens, num_heads, 128), device=device, dtype=torch.bfloat16)
    scale = 128.0 ** -0.5
    ref = _hadamard_ref(x, scale)

    for threads in (16, 32):
        got = x.clone()
        ok, reason = MUSA_OPS._try_tilelang_hadamard128_inplace_musa(got, scale=scale, threads=threads)
        assert ok, reason
        torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=2e-2, atol=2e-2)

    baseline_work = x.clone()

    def baseline_run() -> torch.Tensor:
        return _hadamard_decomposed_run(baseline_work, scale)

    for threads in (16, 32):
        work = x.clone()

        def kernel_run(threads: int = threads) -> None:
            ok, reason = MUSA_OPS._try_tilelang_hadamard128_inplace_musa(
                work,
                scale=scale,
                threads=threads,
            )
            assert ok, reason

        _record(
            f"P1.hadamard128_micro_t{threads}_vs_current_serving_{label}",
            kernel_run,
            baseline_run,
            _num_bytes(x, x),
            warmup=10,
            iters=50,
        )

@pytest.mark.parametrize(("label", "num_tokens", "num_heads"), _ROPE_HADAMARD_SERVING_SHAPES)
def test_p1_rope_hadamard_serving_shape_kernel_benchmarks(
    label: str,
    num_tokens: int,
    num_heads: int,
) -> None:
    _require_benchmark_env()
    device = get_musa_device()
    torch.manual_seed(0)
    q = torch.randn((num_tokens, num_heads, 128), device=device, dtype=torch.bfloat16)
    angles = torch.randn((max(num_tokens, 1), 32), device=device, dtype=torch.float32) * 0.25
    freqs = torch.polar(torch.ones_like(angles), angles).to(torch.complex64)
    positions = torch.arange(num_tokens, device=device, dtype=torch.int64)
    scale = 128.0 ** -0.5

    ref = _rope_hadamard_ref(q, freqs, positions, scale)
    variants = (
        (1, False),
        (2, False),
        (4, False),
        (1, True),
        (2, True),
    )
    for heads_per_block, pingpong in variants:
        got_fused = q.clone()
        ok, reason = MUSA_OPS._try_tilelang_rope_hadamard_inplace_musa(
            got_fused,
            freqs,
            positions,
            scale=scale,
            heads_per_block=heads_per_block,
            pingpong=pingpong,
        )
        assert ok, reason
        torch.testing.assert_close(got_fused.cpu(), ref.cpu(), rtol=2e-2, atol=2e-2)
    old_fast = os.environ.get("SGLANG_OPT_DSV4_MUSA_FUSED_ROPE_HADAMARD_FAST")
    os.environ["SGLANG_OPT_DSV4_MUSA_FUSED_ROPE_HADAMARD_FAST"] = "1"
    try:
        got_fast = q.clone()
        ok, reason = MUSA_OPS._try_tilelang_rope_hadamard_inplace_musa(
            got_fast,
            freqs,
            positions,
            scale=scale,
            heads_per_block=1,
            pingpong=False,
        )
    finally:
        if old_fast is None:
            os.environ.pop("SGLANG_OPT_DSV4_MUSA_FUSED_ROPE_HADAMARD_FAST", None)
        else:
            os.environ["SGLANG_OPT_DSV4_MUSA_FUSED_ROPE_HADAMARD_FAST"] = old_fast
    assert ok, reason
    torch.testing.assert_close(got_fast.cpu(), ref.cpu(), rtol=2e-2, atol=2e-2)

    got_decomposed = q.clone()
    MUSA_OPS.fused_rope_musa(got_decomposed[..., -64:], None, freqs, positions)
    got_decomposed = _hadamard_decomposed_run(got_decomposed, scale)
    torch.testing.assert_close(got_decomposed.cpu(), ref.cpu(), rtol=2e-2, atol=2e-2)

    decomposed_work = q.clone()

    def decomposed_run() -> torch.Tensor:
        MUSA_OPS.fused_rope_musa(decomposed_work[..., -64:], None, freqs, positions)
        return _hadamard_decomposed_run(decomposed_work, scale)

    for heads_per_block, pingpong in variants:
        fused_work = q.clone()

        def fused_run(heads_per_block: int = heads_per_block, pingpong: bool = pingpong) -> None:
            ok, reason = MUSA_OPS._try_tilelang_rope_hadamard_inplace_musa(
                fused_work,
                freqs,
                positions,
                scale=scale,
                heads_per_block=heads_per_block,
                pingpong=pingpong,
            )
            assert ok, reason

        pingpong_label = "pp1" if pingpong else "pp0"
        _record(
            f"P1.rope_hadamard_fused_hpb{heads_per_block}_{pingpong_label}_vs_current_serving_{label}",
            fused_run,
            decomposed_run,
            _num_bytes(q, q, freqs, positions),
            warmup=10,
            iters=50,
        )

    fast_work = q.clone()

    def fast_run() -> None:
        old_fast = os.environ.get("SGLANG_OPT_DSV4_MUSA_FUSED_ROPE_HADAMARD_FAST")
        os.environ["SGLANG_OPT_DSV4_MUSA_FUSED_ROPE_HADAMARD_FAST"] = "1"
        try:
            ok, reason = MUSA_OPS._try_tilelang_rope_hadamard_inplace_musa(
                fast_work,
                freqs,
                positions,
                scale=scale,
                heads_per_block=1,
                pingpong=False,
            )
        finally:
            if old_fast is None:
                os.environ.pop("SGLANG_OPT_DSV4_MUSA_FUSED_ROPE_HADAMARD_FAST", None)
            else:
                os.environ["SGLANG_OPT_DSV4_MUSA_FUSED_ROPE_HADAMARD_FAST"] = old_fast
        assert ok, reason

    _record(
        f"P1.rope_hadamard_fused_fast_t16_vs_current_serving_{label}",
        fast_run,
        decomposed_run,
        _num_bytes(q, q, freqs, positions),
        warmup=10,
        iters=50,
    )

@pytest.mark.parametrize(
    ("label", "num_tokens", "num_heads", "hidden_size", "rope_dim"),
    _NORM_ROPE_LARGE_SHAPES,
)
def test_p1_norm_rope_large_shape_kernel_ceiling_benchmarks(
    label: str,
    num_tokens: int,
    num_heads: int,
    hidden_size: int,
    rope_dim: int,
) -> None:
    _require_benchmark_env()
    device = get_musa_device()
    eps = 1e-5
    torch.manual_seed(0)
    q = torch.randn((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    rope_input = torch.randn((num_tokens, num_heads, rope_dim), device=device, dtype=torch.bfloat16)
    kv = torch.randn((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    weight = torch.linspace(0.75, 1.25, steps=hidden_size, device=device, dtype=torch.bfloat16)
    freqs = torch.polar(
        torch.ones((num_tokens, rope_dim // 2), device=device, dtype=torch.float32),
        torch.randn((num_tokens, rope_dim // 2), device=device, dtype=torch.float32),
    ).to(torch.complex64)
    positions = torch.arange(num_tokens, device=device, dtype=torch.int64)
    sample = _sample_positions(num_tokens, device)
    iters = 20 if num_tokens >= 32768 else 30

    rms_kernel = MUSA_OPS._musa_kernels._tilelang_rmsnorm_self_kernel(hidden_size)
    rms_out = torch.empty_like(q)
    rms_kernel(q, rms_out, eps)
    q_sample = q.index_select(0, sample)
    rms_sample = rms_out.index_select(0, sample)
    torch.testing.assert_close(rms_sample.cpu(), _rmsnorm_ref(q_sample, eps).cpu(), rtol=1e-2, atol=1e-2)
    _record_kernel_only(
        f"P1.rmsnorm_self_musa_large_{label}",
        lambda: rms_kernel(q, rms_out, eps),
        _num_bytes(q, rms_out),
        warmup=10,
        iters=iters,
    )

    rope_work = rope_input.clone()
    rope_kernel = MUSA_OPS._musa_kernels._tilelang_rope_inplace_flat_kernel(
        str(rope_work.dtype).split(".")[-1],
        rope_work.shape[-1],
        rope_work.shape[-2],
        False,
        str(positions.dtype).split(".")[-1],
        threads=256,
    )
    rope_freqs_real_imag = torch.view_as_real(freqs)
    rope_storage = _flat_storage(rope_work)
    rope_kernel(
        rope_storage,
        rope_freqs_real_imag,
        positions,
        int(rope_work.storage_offset()),
        int(rope_work.stride(0)),
        int(rope_work.stride(-2)),
        int(rope_work.stride(-1)),
    )
    rope_sample = rope_work.index_select(0, sample)
    rope_ref_sample = _fused_rope_ref(
        rope_input.index_select(0, sample),
        freqs,
        positions.index_select(0, sample),
    )
    torch.testing.assert_close(rope_sample.cpu(), rope_ref_sample.cpu(), rtol=1e-2, atol=1e-2)
    _record_kernel_only(
        f"P1.rope_inplace_flat_musa_large_{label}",
        lambda: rope_kernel(
            rope_storage,
            rope_freqs_real_imag,
            positions,
            int(rope_work.storage_offset()),
            int(rope_work.stride(0)),
            int(rope_work.stride(-2)),
            int(rope_work.stride(-1)),
        ),
        _num_bytes(rope_input, rope_input, freqs, positions),
        warmup=10,
        iters=iters,
    )

    direct_work = kv.clone()
    direct_freqs_real_imag = torch.view_as_real(freqs)
    direct_kernel = MUSA_OPS._musa_kernels._tilelang_fused_norm_rope_inplace_kernel(
        hidden_size,
        rope_dim,
        direct_work.dtype,
        str(positions.dtype).split(".")[-1],
    )
    direct_kernel(direct_work, weight, direct_freqs_real_imag, positions, eps)
    fused_sample = direct_work.index_select(0, sample)
    fused_ref_sample = _fused_norm_rope_ref(
        kv.index_select(0, sample),
        weight,
        eps,
        freqs,
        positions.index_select(0, sample),
    )
    torch.testing.assert_close(fused_sample.cpu(), fused_ref_sample.cpu(), rtol=2e-2, atol=2e-2)
    _record_kernel_only(
        f"P1.fused_norm_rope_direct_musa_large_{label}",
        lambda: direct_kernel(direct_work, weight, direct_freqs_real_imag, positions, eps),
        _num_bytes(kv, kv, weight, positions) + num_tokens * (rope_dim // 2) * freqs.element_size(),
        warmup=10,
        iters=iters,
    )

@pytest.mark.parametrize(
    ("label", "num_tokens", "num_heads", "hidden_size", "rope_dim"),
    [
        pytest.param("t32768", 32768, 8, 512, 64, id="t32768"),
        pytest.param("t131072", 131072, 8, 512, 64, id="t131072"),
    ],
)
def test_p1_norm_rope_large_shape_tuning_benchmarks(
    label: str,
    num_tokens: int,
    num_heads: int,
    hidden_size: int,
    rope_dim: int,
) -> None:
    _require_benchmark_env()
    device = get_musa_device()
    eps = 1e-5
    torch.manual_seed(0)
    q = torch.randn((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    rope_input = torch.randn((num_tokens, num_heads, rope_dim), device=device, dtype=torch.bfloat16)
    kv = torch.randn((num_tokens, hidden_size), device=device, dtype=torch.bfloat16)
    weight = torch.linspace(0.75, 1.25, steps=hidden_size, device=device, dtype=torch.bfloat16)
    freqs = torch.polar(
        torch.ones((num_tokens, rope_dim // 2), device=device, dtype=torch.float32),
        torch.randn((num_tokens, rope_dim // 2), device=device, dtype=torch.float32),
    ).to(torch.complex64)
    positions = torch.arange(num_tokens, device=device, dtype=torch.int64)
    sample = _sample_positions(num_tokens, device)
    freqs_real_imag = torch.view_as_real(freqs)
    iters = 20

    for threads in (64, 128, 256):
        rms_kernel = MUSA_OPS._musa_kernels._tilelang_rmsnorm_self_kernel(hidden_size, threads=threads)
        rms_out = torch.empty_like(q)
        rms_kernel(q, rms_out, eps)
        torch.testing.assert_close(
            rms_out.index_select(0, sample).cpu(),
            _rmsnorm_ref(q.index_select(0, sample), eps).cpu(),
            rtol=1e-2,
            atol=1e-2,
        )
        _record_kernel_only(
            f"P1.tune_rmsnorm_self_h{hidden_size}_t{threads}_{label}",
            lambda kernel=rms_kernel, out=rms_out: kernel(q, out, eps),
            _num_bytes(q, rms_out),
            warmup=10,
            iters=iters,
        )

    for threads in (128, 256, 512):
        rope_work = rope_input.clone()
        rope_kernel = MUSA_OPS._musa_kernels._tilelang_rope_inplace_flat_kernel(
            str(rope_work.dtype).split(".")[-1],
            rope_work.shape[-1],
            rope_work.shape[-2],
            False,
            str(positions.dtype).split(".")[-1],
            threads=threads,
        )
        rope_storage = _flat_storage(rope_work)
        rope_kernel(
            rope_storage,
            freqs_real_imag,
            positions,
            int(rope_work.storage_offset()),
            int(rope_work.stride(0)),
            int(rope_work.stride(-2)),
            int(rope_work.stride(-1)),
        )
        torch.testing.assert_close(
            rope_work.index_select(0, sample).cpu(),
            _fused_rope_ref(
                rope_input.index_select(0, sample),
                freqs,
                positions.index_select(0, sample),
            ).cpu(),
            rtol=1e-2,
            atol=1e-2,
        )
        _record_kernel_only(
            f"P1.tune_rope_flat_h{rope_dim}_heads{num_heads}_t{threads}_{label}",
            lambda kernel=rope_kernel, work=rope_work, storage=rope_storage: kernel(
                storage,
                freqs_real_imag,
                positions,
                int(work.storage_offset()),
                int(work.stride(0)),
                int(work.stride(-2)),
                int(work.stride(-1)),
            ),
            _num_bytes(rope_input, rope_input, freqs, positions),
            warmup=10,
            iters=iters,
        )

    for threads in (128, 256, 512):
        direct_work = kv.clone()
        direct_kernel = MUSA_OPS._musa_kernels._tilelang_fused_norm_rope_inplace_kernel(
            hidden_size,
            rope_dim,
            direct_work.dtype,
            str(positions.dtype).split(".")[-1],
            threads=threads,
        )
        direct_kernel(direct_work, weight, freqs_real_imag, positions, eps)
        torch.testing.assert_close(
            direct_work.index_select(0, sample).cpu(),
            _fused_norm_rope_ref(
                kv.index_select(0, sample),
                weight,
                eps,
                freqs,
                positions.index_select(0, sample),
            ).cpu(),
            rtol=2e-2,
            atol=2e-2,
        )
        _record_kernel_only(
            f"P1.tune_fused_norm_rope_h{hidden_size}_r{rope_dim}_t{threads}_{label}",
            lambda kernel=direct_kernel, work=direct_work: kernel(work, weight, freqs_real_imag, positions, eps),
            _num_bytes(kv, kv, weight, positions) + num_tokens * (rope_dim // 2) * freqs.element_size(),
            warmup=10,
            iters=iters,
        )

    rope_work = rope_input.clone()
    rope_kernel = MUSA_OPS._musa_kernels._tilelang_rope_inplace_kernel(
        str(rope_work.dtype).split(".")[-1],
        rope_work.shape[-1],
        rope_work.shape[-2],
        False,
        str(positions.dtype).split(".")[-1],
    )
    rope_freqs_real_imag = torch.view_as_real(freqs)
    rope_storage = _flat_storage(rope_work)
    rope_kernel(
        rope_storage,
        rope_freqs_real_imag,
        positions,
        int(rope_work.storage_offset()),
        int(rope_work.stride(0)),
        int(rope_work.stride(-2)),
        int(rope_work.stride(-1)),
    )
    rope_sample = rope_work.index_select(0, sample)
    rope_ref_sample = _fused_rope_ref(
        rope_input.index_select(0, sample),
        freqs,
        positions.index_select(0, sample),
    )
    torch.testing.assert_close(rope_sample.cpu(), rope_ref_sample.cpu(), rtol=1e-2, atol=1e-2)
    _record_kernel_only(
        f"P1.rope_inplace_musa_large_{label}",
        lambda: rope_kernel(
            rope_storage,
            rope_freqs_real_imag,
            positions,
            int(rope_work.storage_offset()),
            int(rope_work.stride(0)),
            int(rope_work.stride(-2)),
            int(rope_work.stride(-1)),
        ),
        _num_bytes(rope_input, rope_input, freqs, positions),
        warmup=10,
        iters=iters,
    )

    direct_work = kv.clone()
    direct_freqs_real_imag = torch.view_as_real(freqs)
    direct_kernel = MUSA_OPS._musa_kernels._tilelang_fused_norm_rope_inplace_kernel(
        hidden_size,
        rope_dim,
        direct_work.dtype,
        str(positions.dtype).split(".")[-1],
    )
    direct_kernel(direct_work, weight, direct_freqs_real_imag, positions, eps)
    fused_sample = direct_work.index_select(0, sample)
    fused_ref_sample = _fused_norm_rope_ref(
        kv.index_select(0, sample),
        weight,
        eps,
        freqs,
        positions.index_select(0, sample),
    )
    torch.testing.assert_close(fused_sample.cpu(), fused_ref_sample.cpu(), rtol=2e-2, atol=2e-2)
    _record_kernel_only(
        f"P1.fused_norm_rope_direct_musa_large_{label}",
        lambda: direct_kernel(direct_work, weight, direct_freqs_real_imag, positions, eps),
        _num_bytes(kv, kv, weight, positions) + num_tokens * (rope_dim // 2) * freqs.element_size(),
        warmup=10,
        iters=iters,
    )
