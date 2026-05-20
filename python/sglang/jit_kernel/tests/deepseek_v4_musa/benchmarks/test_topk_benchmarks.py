# Migrated from the former monolithic DeepSeekV4 MUSA test file.

from __future__ import annotations

import importlib.util

import inspect

import os

import re

import sys

import time

import types

from dataclasses import dataclass

from pathlib import Path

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
    print(
        f"BENCH {result.name}: "
        f"kernel={result.kernel_ms:.4f} ms "
        f"torch={result.torch_ms:.4f} ms "
        f"speedup={result.speedup:.2f}x "
        f"kernel_bw={result.kernel_gbps:.2f} GB/s "
        f"torch_bw={result.torch_gbps:.2f} GB/s "
        f"bytes_rw={result.bytes_rw}"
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
        kernel_ms=_bench_ms(kernel_fn, warmup=warmup, iters=iters),
        torch_ms=_bench_ms(torch_fn, warmup=warmup, iters=iters),
        bytes_rw=bytes_rw,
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
    kernel_ms = _bench_ms(kernel_fn, warmup=warmup, iters=iters)
    kernel_gbps = bytes_rw / (kernel_ms * 1.0e-3) / 1.0e9
    ref_text = "" if ref_check_ms is None else f" ref_check={ref_check_ms:.4f} ms"
    print(
        f"BENCH {name}: "
        f"kernel={kernel_ms:.4f} ms "
        f"kernel_bw={kernel_gbps:.2f} GB/s "
        f"bytes_rw={bytes_rw}"
        f"{ref_text}"
    )
    return _BenchResult(name=name, kernel_ms=kernel_ms, torch_ms=float("nan"), bytes_rw=bytes_rw)

def _rmsnorm_ref(q: torch.Tensor, eps: float) -> torch.Tensor:
    return (q.float() * torch.rsqrt(q.float().pow(2).mean(dim=-1, keepdim=True) + eps)).to(q.dtype)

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

def _assert_topk_page_score_values_match(
    scores: torch.Tensor,
    got_page: torch.Tensor,
    ref_page: torch.Tensor,
    *,
    page_size: int,
) -> None:
    scores_cpu = scores.cpu()
    got_cpu = got_page.cpu()
    ref_cpu = ref_page.cpu()
    pages_per_seq = (scores.shape[1] + page_size - 1) // page_size
    for row in range(scores.shape[0]):
        base = row * pages_per_seq * page_size
        got_raw = got_cpu[row] - base
        ref_raw = ref_cpu[row] - base
        got_raw = got_raw[got_raw >= 0].to(torch.long)
        ref_raw = ref_raw[ref_raw >= 0].to(torch.long)
        got_values = torch.sort(scores_cpu[row, got_raw]).values
        ref_values = torch.sort(scores_cpu[row, ref_raw]).values
        torch.testing.assert_close(got_values, ref_values, rtol=0, atol=0)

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
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> tuple[_BenchResult, _BenchResult]:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    metadata = torch.zeros((topk_rows + 1, 4), device=device, dtype=torch.int32)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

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

    out_v2 = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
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

def _run_topk_select_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_select_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_select_pc_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_select_pc_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_select_pc_v2_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_select_pc_v2_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_select_warp_hist_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_select_warp_hist_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_single_hist12_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_single_hist12_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_streaming_refine_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_streaming_refine_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_streaming_refine_v2_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_streaming_refine_v2_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_mate_compat_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_mate_compat_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_v2_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_v2_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_split_hist_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_split_hist_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_split_radix_kth_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_split_radix_kth_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _run_topk_chunk_merge_kernel_direct(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page: torch.Tensor,
    page_size: int,
    out_raw: torch.Tensor | None,
) -> None:
    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_chunk_merge_musa(
        scores, seq_lens, page_tables, out_page, page_size, out_raw
    )
    if not ok:
        raise RuntimeError(reason)

def _benchmark_topk_select_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_select_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        f"P3.topk_transform_512_select_direct_{'raw' if write_raw else 'page'}_{label}",
        lambda: _run_topk_select_kernel_direct(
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

def _benchmark_topk_select_pc_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_select_pc_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        f"P3.topk_transform_512_select_pc_direct_{'raw' if write_raw else 'page'}_{label}",
        lambda: _run_topk_select_pc_kernel_direct(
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

def _benchmark_topk_select_pc_v2_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
    candidate_capacity: int,
    threads: int,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_select_pc_v2_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        (
            f"P3.topk_transform_512_select_pc_v2_direct_{'raw' if write_raw else 'page'}_"
            f"c{candidate_capacity}_t{threads}_{label}"
        ),
        lambda: _run_topk_select_pc_v2_kernel_direct(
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

def _benchmark_topk_select_warp_hist_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
    candidate_capacity: int,
    threads: int,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_select_warp_hist_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        (
            f"P3.topk_transform_512_select_warp_hist_direct_{'raw' if write_raw else 'page'}_"
            f"c{candidate_capacity}_t{threads}_{label}"
        ),
        lambda: _run_topk_select_warp_hist_kernel_direct(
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

def _benchmark_topk_single_hist12_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
    candidate_capacity: int,
    threads: int,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_single_hist12_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        (
            f"P3.topk_transform_512_single_hist12_direct_{'raw' if write_raw else 'page'}_"
            f"c{candidate_capacity}_t{threads}_{label}"
        ),
        lambda: _run_topk_single_hist12_kernel_direct(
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

def _benchmark_topk_streaming_refine_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
    tie_capacity: int,
    threads: int,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_streaming_refine_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        (
            f"P3.topk_transform_512_streaming_refine_direct_{'raw' if write_raw else 'page'}_"
            f"cap{tie_capacity}_t{threads}_{label}"
        ),
        lambda: _run_topk_streaming_refine_kernel_direct(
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

def _benchmark_topk_streaming_refine_v2_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
    candidate_capacity: int,
    threads: int,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_streaming_refine_v2_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        (
            f"P3.topk_transform_512_streaming_refine_v2_direct_{'raw' if write_raw else 'page'}_"
            f"c{candidate_capacity}_t{threads}_{label}"
        ),
        lambda: _run_topk_streaming_refine_v2_kernel_direct(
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

def _benchmark_topk_mate_compat_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
    tie_capacity: int,
    threads: int,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_mate_compat_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    page_mismatch = int((torch.sort(out_page.cpu(), dim=1).values != torch.sort(ref_page.cpu(), dim=1).values).sum().item())
    raw_mismatch = 0
    if write_raw:
        assert out_raw is not None
        raw_mismatch = int((torch.sort(out_raw.cpu(), dim=1).values != torch.sort(ref_raw.cpu(), dim=1).values).sum().item())
    print(
        f"MATE_COMPAT_TILELANG_CORRECTNESS {label}: "
        f"page_mismatch={page_mismatch}/{out_page.numel()} raw_mismatch={raw_mismatch}/{out_page.numel() if write_raw else 0}"
    )

    return _record(
        (
            f"P3.topk_transform_512_mate_compat_tilelang_direct_{'raw' if write_raw else 'page'}_"
            f"cap{tie_capacity}_t{threads}_{label}"
        ),
        lambda: _run_topk_mate_compat_kernel_direct(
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

def _benchmark_topk_v2_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
    approx: bool,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_v2_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    page_mismatch = int((torch.sort(out_page.cpu(), dim=1).values != torch.sort(ref_page.cpu(), dim=1).values).sum().item())
    raw_mismatch = 0
    if write_raw:
        assert out_raw is not None
        raw_mismatch = int((torch.sort(out_raw.cpu(), dim=1).values != torch.sort(ref_raw.cpu(), dim=1).values).sum().item())
    print(
        f"TOPK_V2_TILELANG_CORRECTNESS {label}: approx={int(approx)} "
        f"page_mismatch={page_mismatch}/{out_page.numel()} raw_mismatch={raw_mismatch}/{out_page.numel() if write_raw else 0}"
    )
    if not approx:
        _assert_topk_page_score_values_match(scores, out_page, ref_page, page_size=page_size)
        if write_raw:
            assert out_raw is not None
            got_values = torch.sort(scores.cpu().gather(1, out_raw.cpu().clamp_min(0).to(torch.long)), dim=1).values
            ref_values = torch.sort(scores.cpu().gather(1, ref_raw.cpu().clamp_min(0).to(torch.long)), dim=1).values
            torch.testing.assert_close(got_values, ref_values, rtol=0, atol=0)

    return _record(
        f"P3.topk_transform_512_v2_tilelang_direct_{'approx' if approx else 'exact'}_"
        f"{'raw' if write_raw else 'page'}_{label}",
        lambda: _run_topk_v2_kernel_direct(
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

def _benchmark_topk_split_hist_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_split_hist_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        f"P3.topk_transform_512_split_hist_direct_{'raw' if write_raw else 'page'}_{label}",
        lambda: _run_topk_split_hist_kernel_direct(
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

def _benchmark_topk_split_radix_kth_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
    chunk_size: int,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_split_radix_kth_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_page_score_values_match(scores, out_page, ref_page, page_size=page_size)
    if write_raw:
        assert out_raw is not None
        got_values = torch.sort(scores.cpu().gather(1, out_raw.cpu().clamp_min(0).to(torch.long)), dim=1).values
        ref_values = torch.sort(scores.cpu().gather(1, ref_raw.cpu().clamp_min(0).to(torch.long)), dim=1).values
        torch.testing.assert_close(got_values, ref_values, rtol=0, atol=0)

    return _record(
        f"P3.topk_transform_512_split_radix_kth_direct_{'raw' if write_raw else 'page'}_c{chunk_size}_{label}",
        lambda: _run_topk_split_radix_kth_kernel_direct(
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

def _benchmark_topk_chunk_merge_direct_shape(
    device: torch.device,
    *,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> _BenchResult:
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32) if write_raw else None

    _run_topk_chunk_merge_kernel_direct(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    if write_raw:
        assert out_raw is not None
        _assert_topk_sets_match(out_raw, ref_raw)

    return _record(
        f"P3.topk_transform_512_chunk_merge_direct_{'raw' if write_raw else 'page'}_{label}",
        lambda: _run_topk_chunk_merge_kernel_direct(
            scores,
            seq_lens,
            page_tables,
            torch.empty_like(out_page),
            page_size,
            torch.empty_like(out_raw) if write_raw and out_raw is not None else None,
        ),
        lambda: _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk),
        _num_bytes(scores, seq_lens, page_tables, out_page) + (_num_bytes(out_raw) if out_raw is not None else 0),
        warmup=3,
        iters=10,
    )

def _dump_kernel_source(name: str, kernel: object, args: tuple[object, ...], dump_dir: Path) -> None:
    compile_fn = getattr(kernel, "compile", None)
    source_fn = getattr(kernel, "get_kernel_source", None)
    if compile_fn is None or source_fn is None:
        raise RuntimeError(f"TileLang kernel {name} does not expose compile/get_kernel_source")
    compile_fn(*args)
    source = source_fn()
    dump_dir.mkdir(parents=True, exist_ok=True)
    path = dump_dir / f"{name}.mu"
    path.write_text(source)
    print(
        f"CODEGEN {name}: path={path} lines={len(source.splitlines())} "
        f"for={source.count('for (')} sync={source.count('__syncthreads')} "
        f"atomic={source.lower().count('atomic')} tx0={source.count('threadIdx.x == 0')} "
        f"shared={source.count('__shared__')}"
    )

def _dump_topk_codegen_audit(device: torch.device) -> None:
    topk_rows = 16
    max_seq_len = 262208
    topk = 512
    page_size = 64
    chunk_size = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_CHUNK_MERGE_TOPK512_CHUNK_SIZE", "8192"))
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    num_chunks = (max_seq_len + chunk_size - 1) // chunk_size
    dump_dir = Path(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_CODEGEN_DIR", "/tmp/topk_codegen_audit"))

    score_storage = torch.rand((topk_rows, max_seq_len + page_size), device=device, dtype=torch.float32)
    scores = score_storage[:, :max_seq_len]
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    threshold_meta = torch.empty((topk_rows, 8), device=device, dtype=torch.int32)
    split_radix_counts = torch.empty((topk_rows, num_chunks, 256), device=device, dtype=torch.int32)
    split_radix_desired = torch.empty((topk_rows, 4), device=device, dtype=torch.int32)
    split_radix_k_to_find = torch.empty((topk_rows,), device=device, dtype=torch.int32)
    split_radix_chunk_counts = torch.empty((topk_rows, num_chunks), device=device, dtype=torch.int32)
    split_radix_chunk_offsets = torch.empty((topk_rows, num_chunks), device=device, dtype=torch.int32)
    split_radix_meta = torch.empty((topk_rows, 4), device=device, dtype=torch.int32)
    candidate_scores = torch.empty((topk_rows, num_chunks, topk), device=device, dtype=torch.float32)
    candidate_indices = torch.empty((topk_rows, num_chunks, topk), device=device, dtype=torch.int32)

    select_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_select_kernel(
        topk, max_seq_len, scores.stride(0), page_size, False, threads=128
    )
    _dump_kernel_source(
        "topk512_select",
        select_kernel,
        (scores, seq_lens, page_tables, out_page),
        dump_dir,
    )

    select_pc_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_select_pc_kernel(
        topk, max_seq_len, scores.stride(0), page_size, False, threads=128
    )
    _dump_kernel_source(
        "topk512_select_pc",
        select_pc_kernel,
        (scores, seq_lens, page_tables, out_page),
        dump_dir,
    )

    select_pc_v2_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_select_pc_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        False,
        threads=512,
        candidate_capacity=int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_PC_V2_CANDIDATE_CAPACITY", "2048")),
        direct_copy_refine=True,
    )
    _dump_kernel_source(
        "topk512_select_pc_v2",
        select_pc_v2_kernel,
        (scores, seq_lens, page_tables, out_page),
        dump_dir,
    )

    select_warp_hist_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_select_pc_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        False,
        threads=512,
        candidate_capacity=int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_WARP_HIST_CANDIDATE_CAPACITY", "2048")),
        warp_aggregated_hist=True,
    )
    _dump_kernel_source(
        "topk512_select_warp_hist",
        select_warp_hist_kernel,
        (scores, seq_lens, page_tables, out_page),
        dump_dir,
    )

    single_hist12_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_select_pc_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        False,
        threads=512,
        candidate_capacity=int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SINGLE_HIST12_CANDIDATE_CAPACITY", "2048")),
        direct_copy_refine=True,
        single_hist_bits=12,
    )
    _dump_kernel_source(
        "topk512_single_hist12",
        single_hist12_kernel,
        (scores, seq_lens, page_tables, out_page),
        dump_dir,
    )

    streaming_refine_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_streaming_refine_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        threads=512,
        tie_capacity=int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_TIE_CAPACITY", "1024")),
    )
    _dump_kernel_source(
        "topk512_streaming_refine",
        streaming_refine_kernel,
        (scores, seq_lens, page_tables, out_page),
        dump_dir,
    )

    streaming_refine_v2_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_select_pc_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        False,
        threads=512,
        candidate_capacity=int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_V2_CANDIDATE_CAPACITY", "2048")),
        direct_copy_refine=True,
        single_hist_bits=12,
        half_coarse_hist=True,
    )
    _dump_kernel_source(
        "topk512_streaming_refine_v2",
        streaming_refine_v2_kernel,
        (scores, seq_lens, page_tables, out_page),
        dump_dir,
    )

    mate_compat_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_mate_compat_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        False,
        threads=int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_MATE_COMPAT_THREADS", "512")),
        tie_capacity=int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_MATE_COMPAT_TIE_CAPACITY", "8192")),
    )
    _dump_kernel_source(
        "topk512_mate_compat_tilelang",
        mate_compat_kernel,
        (scores, seq_lens, page_tables, out_page),
        dump_dir,
    )

    split_collect_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_collect_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        False,
        candidate_capacity=1024,
        radix=1024,
        threads=512,
    )
    _dump_kernel_source(
        "topk512_split_collect",
        split_collect_kernel,
        (scores, seq_lens, page_tables, threshold_meta, out_page),
        dump_dir,
    )

    split_radix_count_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_count_kernel(
        max_seq_len,
        scores.stride(0),
        24,
        chunk_size=chunk_size,
        threads=256,
    )
    _dump_kernel_source(
        "topk512_split_radix_count_b24",
        split_radix_count_kernel,
        (scores, seq_lens, split_radix_desired, split_radix_counts),
        dump_dir,
    )

    split_radix_threshold_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_threshold_kernel(
        topk,
        num_chunks,
        24,
        threads=256,
    )
    _dump_kernel_source(
        "topk512_split_radix_threshold_b24",
        split_radix_threshold_kernel,
        (split_radix_counts, seq_lens, split_radix_desired, split_radix_k_to_find),
        dump_dir,
    )

    split_radix_gather_count_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_gather_count_kernel(
        max_seq_len,
        scores.stride(0),
        chunk_size=chunk_size,
        threads=256,
    )
    _dump_kernel_source(
        "topk512_split_radix_gather_count",
        split_radix_gather_count_kernel,
        (scores, seq_lens, split_radix_desired, split_radix_chunk_counts, split_radix_chunk_offsets),
        dump_dir,
    )

    split_radix_prefix_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_prefix_kernel(
        topk,
        num_chunks,
        False,
        threads=256,
    )
    _dump_kernel_source(
        "topk512_split_radix_prefix",
        split_radix_prefix_kernel,
        (
            seq_lens,
            split_radix_chunk_counts,
            split_radix_chunk_offsets,
            split_radix_chunk_counts,
            split_radix_chunk_offsets,
            split_radix_meta,
            out_page,
        ),
        dump_dir,
    )

    split_radix_gather_write_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_gather_write_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        False,
        chunk_size=chunk_size,
        threads=256,
    )
    _dump_kernel_source(
        "topk512_split_radix_gather_write",
        split_radix_gather_write_kernel,
        (
            scores,
            seq_lens,
            page_tables,
            split_radix_desired,
            split_radix_chunk_counts,
            split_radix_chunk_offsets,
            split_radix_meta,
            out_page,
        ),
        dump_dir,
    )

    v2_large_chunk_size = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CHUNK_SIZE", "22528"))
    v2_large_count_threads = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_COUNT_THREADS", "512"))
    v2_large_write_threads = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_WRITE_THREADS", "1024"))
    v2_large_num_chunks = (max_seq_len + v2_large_chunk_size - 1) // v2_large_chunk_size
    v2_large_counts = torch.empty((topk_rows, v2_large_num_chunks, 256), device=device, dtype=torch.int32)
    v2_large_desired = torch.empty((topk_rows, 4), device=device, dtype=torch.int32)
    v2_large_k_to_find = torch.empty((topk_rows,), device=device, dtype=torch.int32)
    v2_large_chunk_counts = torch.empty((topk_rows, v2_large_num_chunks), device=device, dtype=torch.int32)
    v2_large_chunk_offsets = torch.empty((topk_rows, v2_large_num_chunks), device=device, dtype=torch.int32)
    v2_large_meta = torch.empty((topk_rows, 4), device=device, dtype=torch.int32)
    v2_large_candidate_capacity = int(
        os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_CAPACITY", "2048")
    )
    v2_large_candidate_counters = torch.empty((topk_rows, 3), device=device, dtype=torch.int32)
    v2_large_candidate_counts = torch.empty((topk_rows, 256), device=device, dtype=torch.int32)
    v2_large_greater_candidates = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    v2_large_equal_candidates = torch.empty((topk_rows, v2_large_candidate_capacity), device=device, dtype=torch.int32)
    v2_large_count_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_count_kernel(
        max_seq_len,
        scores.stride(0),
        24,
        chunk_size=v2_large_chunk_size,
        threads=v2_large_count_threads,
        name_prefix="v2_large",
    )
    _dump_kernel_source(
        "topk512_v2_large_count_b24",
        v2_large_count_kernel,
        (scores, seq_lens, v2_large_desired, v2_large_counts),
        dump_dir,
    )

    v2_large_threshold_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_threshold_kernel(
        topk,
        v2_large_num_chunks,
        24,
        threads=256,
        name_prefix="v2_large",
    )
    _dump_kernel_source(
        "topk512_v2_large_threshold_b24",
        v2_large_threshold_kernel,
        (v2_large_counts, seq_lens, v2_large_desired, v2_large_k_to_find),
        dump_dir,
    )

    v2_large_gather_count_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_gather_count_kernel(
        max_seq_len,
        scores.stride(0),
        chunk_size=v2_large_chunk_size,
        threads=v2_large_count_threads,
        name_prefix="v2_large",
    )
    _dump_kernel_source(
        "topk512_v2_large_gather_count",
        v2_large_gather_count_kernel,
        (scores, seq_lens, v2_large_desired, v2_large_chunk_counts, v2_large_chunk_offsets),
        dump_dir,
    )

    v2_large_prefix_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_prefix_kernel(
        topk,
        v2_large_num_chunks,
        False,
        threads=256,
        name_prefix="v2_large",
    )
    _dump_kernel_source(
        "topk512_v2_large_prefix",
        v2_large_prefix_kernel,
        (seq_lens, v2_large_chunk_counts, v2_large_chunk_offsets, v2_large_chunk_counts, v2_large_chunk_offsets, v2_large_meta, out_page),
        dump_dir,
    )

    v2_large_gather_write_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_split_radix_gather_write_kernel(
        topk,
        max_seq_len,
        scores.stride(0),
        page_size,
        False,
        chunk_size=v2_large_chunk_size,
        threads=v2_large_write_threads,
        name_prefix="v2_large",
    )
    _dump_kernel_source(
        "topk512_v2_large_gather_write",
        v2_large_gather_write_kernel,
        (scores, seq_lens, page_tables, v2_large_desired, v2_large_chunk_offsets, v2_large_chunk_offsets, v2_large_meta, out_page),
        dump_dir,
    )

    v2_large_candidate_init_kernel = (
        MUSA_OPS._musa_kernels._tilelang_topk_transform_512_v2_large_candidate_init_kernel(
            topk,
            v2_large_candidate_capacity,
            False,
            threads=256,
        )
    )
    _dump_kernel_source(
        "topk512_v2_large_candidate_init",
        v2_large_candidate_init_kernel,
        (v2_large_candidate_counters, v2_large_candidate_counts, v2_large_greater_candidates, v2_large_equal_candidates, out_page),
        dump_dir,
    )

    v2_large_candidate_gather_kernel = (
        MUSA_OPS._musa_kernels._tilelang_topk_transform_512_v2_large_candidate_gather_kernel(
            topk,
            max_seq_len,
            scores.stride(0),
            v2_large_candidate_capacity,
            prefix_bytes=2,
            chunk_size=v2_large_chunk_size,
            threads=v2_large_count_threads,
        )
    )
    _dump_kernel_source(
        "topk512_v2_large_candidate_gather",
        v2_large_candidate_gather_kernel,
        (
            scores,
            seq_lens,
            v2_large_desired,
            v2_large_candidate_counters,
            v2_large_greater_candidates,
            v2_large_equal_candidates,
        ),
        dump_dir,
    )

    v2_large_candidate_count_kernel = (
        MUSA_OPS._musa_kernels._tilelang_topk_transform_512_v2_large_candidate_count_kernel(
            max_seq_len,
            scores.stride(0),
            8,
            v2_large_candidate_capacity,
            threads=v2_large_count_threads,
        )
    )
    _dump_kernel_source(
        "topk512_v2_large_candidate_count_b8",
        v2_large_candidate_count_kernel,
        (
            scores,
            v2_large_desired,
            v2_large_candidate_counters,
            v2_large_equal_candidates,
            v2_large_candidate_counts,
        ),
        dump_dir,
    )

    v2_large_candidate_threshold_kernel = (
        MUSA_OPS._musa_kernels._tilelang_topk_transform_512_v2_large_candidate_threshold_kernel(
            topk,
            8,
            threads=256,
        )
    )
    _dump_kernel_source(
        "topk512_v2_large_candidate_threshold_b8",
        v2_large_candidate_threshold_kernel,
        (v2_large_candidate_counts, v2_large_desired, v2_large_k_to_find),
        dump_dir,
    )

    v2_large_candidate_finalize_kernel = (
        MUSA_OPS._musa_kernels._tilelang_topk_transform_512_v2_large_candidate_finalize_kernel(
            topk,
            max_seq_len,
            scores.stride(0),
            page_size,
            v2_large_candidate_capacity,
            False,
            threads=v2_large_write_threads,
        )
    )
    _dump_kernel_source(
        "topk512_v2_large_candidate_finalize",
        v2_large_candidate_finalize_kernel,
        (
            scores,
            seq_lens,
            page_tables,
            v2_large_desired,
            v2_large_candidate_counters,
            v2_large_greater_candidates,
            v2_large_equal_candidates,
            out_page,
        ),
        dump_dir,
    )

    chunk_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_two_phase_chunk_kernel(
        topk, max_seq_len, scores.stride(0), chunk_size=chunk_size, threads=128
    )
    _dump_kernel_source(
        "topk512_chunk_merge_phase1",
        chunk_kernel,
        (scores, seq_lens, candidate_scores, candidate_indices),
        dump_dir,
    )

    merge_kernel = MUSA_OPS._musa_kernels._tilelang_topk_transform_512_two_phase_merge_kernel(
        topk, num_chunks, page_size, False, threads=128
    )
    _dump_kernel_source(
        "topk512_chunk_merge_phase2",
        merge_kernel,
        (candidate_scores, candidate_indices, seq_lens, page_tables, out_page),
        dump_dir,
    )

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

def test_p2_hash_topk_source_evidence_reports_reduction_structure(capsys: pytest.CaptureFixture[str]) -> None:
    evidence = _source_evidence(MUSA_OPS._musa_kernels._tilelang_hash_topk_kernel)
    _report_source_evidence("P2.hash_topk_musa", evidence)
    captured = capsys.readouterr().out
    assert "SOURCE P2.hash_topk_musa:" in captured
    assert "for_count=" in captured
    assert "vectorized=" in captured
    assert "reduce_sum=" in captured
    assert evidence["parallel"] == 0
    assert evidence["reduce_sum"] == 0
    assert evidence["unroll"] == 0
    assert evidence["tx0"] == 0
    assert evidence["serial"] == 0
    assert evidence["scalar_denominator"] == 0

@pytest.mark.parametrize(
    "num_tokens, topk, valid_tokens, dtype, label",
    [
        pytest.param(256, 6, 239, torch.int64, "small_clone_inclusive", id="small-int64"),
        pytest.param(8192, 6, 8064, torch.int64, "prefill_8k_topk6", id="prefill-8k-topk6-int64"),
        pytest.param(16384, 6, 16128, torch.int64, "prefill_16k_topk6", id="prefill-16k-topk6-int64"),
        pytest.param(32768, 6, 32000, torch.int64, "large_topk6", id="large-topk6-int64"),
        pytest.param(32768, 16, 32000, torch.int64, "large_topk16", id="large-topk16-int64"),
        pytest.param(65536, 6, 64000, torch.int64, "prefill_64k_topk6", id="prefill-64k-topk6-int64"),
    ],
)
def test_p2_mask_topk_int64_shape_sweep_benchmarks_vs_torch_reference(
    num_tokens: int,
    topk: int,
    valid_tokens: int,
    dtype: torch.dtype,
    label: str,
) -> None:
    _require_benchmark_env()
    _benchmark_mask_topk_shape(
        get_musa_device(),
        num_tokens=num_tokens,
        topk=topk,
        valid_tokens=valid_tokens,
        dtype=dtype,
        label=label,
    )

def test_p3_topk_metadata_tilelang_benchmarks_vs_torch_reference() -> None:
    _require_benchmark_env()
    device = get_musa_device()
    batch_size = 64
    max_seq_len = 128
    topk = 32
    page_size = 16
    scores = torch.rand((batch_size, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = (torch.arange(batch_size, device=device, dtype=torch.int32) % max_seq_len) + 1
    page_tables = torch.arange(batch_size * 8, device=device, dtype=torch.int32).reshape(batch_size, 8)
    metadata = torch.zeros((batch_size + 1, 4), device=device, dtype=torch.int32)

    out_page = torch.empty((batch_size, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((batch_size, topk), device=device, dtype=torch.int32)
    MUSA_OPS.topk_transform_512_musa(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    _assert_topk_sets_match(out_page, ref_page)
    _assert_topk_sets_match(out_raw, ref_raw)
    _record(
        "P3.topk_transform_512_musa_select",
        lambda: MUSA_OPS.topk_transform_512_musa(
            scores,
            seq_lens,
            page_tables,
            torch.empty_like(out_page),
            page_size,
            torch.empty_like(out_raw),
        ),
        lambda: _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk),
        _num_bytes(scores, seq_lens, page_tables, out_page, out_raw),
    )

    out_v2 = torch.empty((batch_size, topk), device=device, dtype=torch.int32)
    MUSA_OPS.topk_transform_512_v2_musa(scores, seq_lens, page_tables, out_v2, page_size, metadata)
    _assert_topk_sets_match(out_v2, ref_page)
    _record(
        "P3.topk_transform_512_v2_musa_metadata",
        lambda: MUSA_OPS.topk_transform_512_v2_musa(scores, seq_lens, page_tables, torch.empty_like(out_v2), page_size, metadata),
        lambda: _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)[0],
        _num_bytes(scores, seq_lens, page_tables, metadata, out_v2),
    )

    paged_seq_lens = torch.arange(1, 4097, 17, device=device, dtype=torch.int32)
    num_sm = 16
    got_metadata = MUSA_OPS.get_paged_mqa_logits_metadata_musa(paged_seq_lens, page_size=64, num_sm=num_sm)
    ref_metadata = _paged_mqa_metadata_ref(paged_seq_lens, page_size=64, num_sm=num_sm)
    torch.testing.assert_close(got_metadata.cpu(), ref_metadata.cpu(), rtol=0, atol=0)
    _record(
        "P3.get_paged_mqa_logits_metadata_musa",
        lambda: MUSA_OPS.get_paged_mqa_logits_metadata_musa(paged_seq_lens, page_size=64, num_sm=num_sm),
        lambda: _paged_mqa_metadata_ref(paged_seq_lens, page_size=64, num_sm=num_sm),
        _num_bytes(paged_seq_lens, got_metadata),
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, label",
    [
        pytest.param(64, 128, 32, 16, True, "small_rows64_s128_k32", id="small-rows64-raw"),
        pytest.param(256, 512, 32, 16, True, "large_rows256_s512_k32", id="large-rows256-s512-raw"),
        pytest.param(512, 512, 64, 16, True, "large_rows512_s512_k64", id="large-rows512-s512-k64-raw"),
        pytest.param(64, 1024, 32, 16, True, "large_rows64_s1024_k32", id="large-rows64-s1024-k32-raw"),
        pytest.param(
            64,
            2048,
            32,
            16,
            True,
            "two_phase_default_rows64_s2048_k32",
            id="two-phase-default-rows64-k32",
        ),
        pytest.param(64, 1024, 64, 16, True, "large_rows64_s1024_k64", id="large-rows64-s1024-k64-raw"),
        pytest.param(1, 32768, 512, 64, False, "long_rows1_s32768_k512", id="long-rows1-s32768-page"),
        pytest.param(2, 32768, 512, 64, False, "long_rows2_s32768_k512", id="long-rows2-s32768-page"),
        pytest.param(8, 4096, 512, 64, True, "long_rows8_s4096_k512", id="long-rows8-raw"),
        pytest.param(8, 16384, 512, 64, False, "long_rows8_s16384_k512", id="long-rows8-s16384-page"),
        pytest.param(32, 4096, 512, 64, False, "long_rows32_s4096_k512", id="long-rows32-page"),
        pytest.param(64, 8192, 512, 64, False, "large_rows64_s8192_k512", id="large-rows64-page"),
        # Real prefill: model batch=16 with input_len=128 is flattened before topk: rows=16*128=2048.
        pytest.param(
            2048,
            64,
            512,
            64,
            False,
            "prod_model_b16_i128_o128_rows2048_s64_k512",
            id="prod-model-b16-i128-o128-rows2048-s64-page",
        ),
        # Real long-context decode/paged load: model batch remains rows=16, seq_len=4097*64=262208.
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            "prod_model_b16_rows16_s262208_k512",
            id="prod-model-b16-rows16-s262208-page",
        ),
    ],
)
def test_p3_topk_transform_shape_sweep_benchmarks_vs_torch_reference(
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> None:
    _require_benchmark_env()
    _benchmark_topk_transform_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, lens_mode, label",
    [
        pytest.param(2048, 64, 512, 64, "full", "mate_short_rows2048_s64_k512_full", id="mate-short-full"),
        pytest.param(2048, 64, 512, 64, "linspace", "mate_short_rows2048_s64_k512_linspace", id="mate-short-linspace"),
        pytest.param(16, 262208, 512, 64, "full", "mate_long_rows16_s262208_k512_full", id="mate-long-full"),
        pytest.param(
            16,
            262208,
            512,
            64,
            "linspace",
            "mate_long_rows16_s262208_k512_linspace",
            id="mate-long-linspace",
        ),
    ],
)
def test_p3_topk_transform_mate_nv_port_benchmark_vs_torch_reference(
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    lens_mode: str,
    label: str,
) -> None:
    _require_benchmark_env()
    mate = pytest.importorskip("mate")
    device = get_musa_device()
    pages_per_seq = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    if lens_mode == "full":
        seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    else:
        seq_lens = torch.linspace(1, max_seq_len, topk_rows, device=device, dtype=torch.float32).round().to(torch.int32)
    page_tables = torch.arange(topk_rows * pages_per_seq, device=device, dtype=torch.int32).reshape(topk_rows, pages_per_seq)
    out_page = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)
    out_raw = torch.empty((topk_rows, topk), device=device, dtype=torch.int32)

    mate.topk_transform_512(scores, seq_lens, page_tables, out_page, page_size, out_raw)
    ref_page, ref_raw = _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk)
    page_mismatch = int((torch.sort(out_page.cpu(), dim=1).values != torch.sort(ref_page.cpu(), dim=1).values).sum().item())
    raw_mismatch = int((torch.sort(out_raw.cpu(), dim=1).values != torch.sort(ref_raw.cpu(), dim=1).values).sum().item())
    print(
        f"MATE_CORRECTNESS {label}: "
        f"page_mismatch={page_mismatch}/{out_page.numel()} raw_mismatch={raw_mismatch}/{out_raw.numel()}"
    )
    if max_seq_len <= topk:
        assert page_mismatch == 0
        assert raw_mismatch == 0

    _record(
        f"P3.topk_transform_512_mate_nv_port_raw_{label}",
        lambda: mate.topk_transform_512(
            scores,
            seq_lens,
            page_tables,
            torch.empty_like(out_page),
            page_size,
            torch.empty_like(out_raw),
        ),
        lambda: _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk),
        _num_bytes(scores, seq_lens, page_tables, out_page, out_raw),
        warmup=10,
        iters=50,
    )

    dispatch_page = torch.empty_like(out_page)
    dispatch_raw = torch.empty_like(out_raw)
    MUSA_OPS.topk_transform_512_musa(scores, seq_lens, page_tables, dispatch_page, page_size, dispatch_raw)
    _assert_topk_sets_match(dispatch_page, ref_page)
    _assert_topk_sets_match(dispatch_raw, ref_raw)
    _record(
        f"P3.topk_transform_512_musa_dispatch_raw_{label}",
        lambda: MUSA_OPS.topk_transform_512_musa(
            scores,
            seq_lens,
            page_tables,
            torch.empty_like(out_page),
            page_size,
            torch.empty_like(out_raw),
        ),
        lambda: _topk_transform_ref(scores, seq_lens, page_tables, page_size, topk),
        _num_bytes(scores, seq_lens, page_tables, out_page, out_raw),
        warmup=10,
        iters=50,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, label",
    [
        pytest.param(1, 32768, 512, 64, False, "long_rows1_s32768_k512", id="select-direct-long-rows1-s32768-page"),
        pytest.param(2, 32768, 512, 64, False, "long_rows2_s32768_k512", id="select-direct-long-rows2-s32768-page"),
        pytest.param(8, 4096, 512, 64, True, "long_rows8_s4096_k512", id="select-direct-long-rows8-s4096-raw"),
        pytest.param(
            8,
            16384,
            512,
            64,
            False,
            "long_rows8_s16384_k512",
            id="select-direct-long-rows8-s16384-page",
        ),
        pytest.param(32, 4096, 512, 64, False, "long_rows32_s4096_k512", id="select-direct-long-rows32-s4096-page"),
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            "prod_model_b16_rows16_s262208_k512",
            id="select-direct-prod-model-b16-rows16-s262208-page",
        ),
    ],
)
def test_p3_topk_transform_select_direct_long_benchmarks_vs_torch_reference(
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> None:
    _require_benchmark_env()
    _benchmark_topk_select_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            "prod_model_b16_rows16_s262208_k512",
            id="select-pc-direct-prod-model-b16-rows16-s262208-page",
        ),
    ],
)
def test_p3_topk_transform_select_pc_direct_long_benchmarks_vs_torch_reference(
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> None:
    _require_benchmark_env()
    _benchmark_topk_select_pc_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, candidate_capacity, threads, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            1024,
            512,
            "prod_model_b16_rows16_s262208_k512",
            id="select-pc-v2-direct-prod-model-b16-rows16-s262208-c1024-t512-page",
        ),
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            2048,
            512,
            "prod_model_b16_rows16_s262208_k512",
            id="select-pc-v2-direct-prod-model-b16-rows16-s262208-c2048-t512-page",
        ),
    ],
)
def test_p3_topk_transform_select_pc_v2_direct_long_benchmarks_vs_torch_reference(
    monkeypatch: pytest.MonkeyPatch,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    candidate_capacity: int,
    threads: int,
    label: str,
) -> None:
    _require_benchmark_env()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_PC_V2_CANDIDATE_CAPACITY", str(candidate_capacity))
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_PC_V2_THREADS", str(threads))
    _benchmark_topk_select_pc_v2_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
        candidate_capacity=candidate_capacity,
        threads=threads,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, candidate_capacity, threads, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            2048,
            512,
            "prod_model_b16_rows16_s262208_k512",
            id="select-warp-hist-direct-prod-model-b16-rows16-s262208-c2048-t512-page",
        ),
    ],
)
def test_p3_topk_transform_select_warp_hist_direct_long_benchmarks_vs_torch_reference(
    monkeypatch: pytest.MonkeyPatch,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    candidate_capacity: int,
    threads: int,
    label: str,
) -> None:
    _require_benchmark_env()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_WARP_HIST_CANDIDATE_CAPACITY", str(candidate_capacity))
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_WARP_HIST_THREADS", str(threads))
    _benchmark_topk_select_warp_hist_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
        candidate_capacity=candidate_capacity,
        threads=threads,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, candidate_capacity, threads, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            2048,
            512,
            "prod_model_b16_rows16_s262208_k512",
            id="single-hist12-direct-prod-model-b16-rows16-s262208-c2048-t512-page",
        ),
    ],
)
def test_p3_topk_transform_single_hist12_direct_long_benchmarks_vs_torch_reference(
    monkeypatch: pytest.MonkeyPatch,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    candidate_capacity: int,
    threads: int,
    label: str,
) -> None:
    _require_benchmark_env()
    pytest.xfail("single 12-bit histogram is exact only with max_seq_len-sized threshold candidate storage")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_SINGLE_HIST12_CANDIDATE_CAPACITY", str(candidate_capacity))
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_SINGLE_HIST12_THREADS", str(threads))
    _benchmark_topk_single_hist12_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
        candidate_capacity=candidate_capacity,
        threads=threads,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, tie_capacity, threads, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            1024,
            512,
            "prod_model_b16_rows16_s262208_k512",
            id="streaming-refine-direct-prod-model-b16-rows16-s262208-cap1024-t512-page",
        ),
    ],
)
def test_p3_topk_transform_streaming_refine_direct_long_benchmarks_vs_torch_reference(
    monkeypatch: pytest.MonkeyPatch,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    tie_capacity: int,
    threads: int,
    label: str,
) -> None:
    _require_benchmark_env()
    pytest.xfail("bounded fp16 threshold ties can overflow; streaming_refine_v2 adds exact second-stage refine")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ALLOW_UNSAFE_STREAMING_REFINE_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_TIE_CAPACITY", str(tie_capacity))
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_THREADS", str(threads))
    _benchmark_topk_streaming_refine_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
        tie_capacity=tie_capacity,
        threads=threads,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, candidate_capacity, threads, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            2048,
            512,
            "prod_model_b16_rows16_s262208_k512",
            id="streaming-refine-v2-direct-prod-model-b16-rows16-s262208-c2048-t512-page",
        ),
    ],
)
def test_p3_topk_transform_streaming_refine_v2_direct_long_benchmarks_vs_torch_reference(
    monkeypatch: pytest.MonkeyPatch,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    candidate_capacity: int,
    threads: int,
    label: str,
) -> None:
    _require_benchmark_env()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_V2_CANDIDATE_CAPACITY", str(candidate_capacity))
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_V2_THREADS", str(threads))
    _benchmark_topk_streaming_refine_v2_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
        candidate_capacity=candidate_capacity,
        threads=threads,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, tie_capacity, threads, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            True,
            4096,
            512,
            "prod_model_b16_rows16_s262208_k512",
            id="mate-compat-tilelang-direct-prod-model-b16-rows16-s262208-raw-cap4096-t512",
        ),
        pytest.param(
            16,
            262208,
            512,
            64,
            True,
            8192,
            256,
            "prod_model_b16_rows16_s262208_k512",
            id="mate-compat-tilelang-direct-prod-model-b16-rows16-s262208-raw-cap8192-t256",
        ),
        pytest.param(
            16,
            262208,
            512,
            64,
            True,
            8192,
            512,
            "prod_model_b16_rows16_s262208_k512",
            id="mate-compat-tilelang-direct-prod-model-b16-rows16-s262208-raw-cap8192-t512",
        ),
        pytest.param(
            16,
            262208,
            512,
            64,
            True,
            8192,
            1024,
            "prod_model_b16_rows16_s262208_k512",
            id="mate-compat-tilelang-direct-prod-model-b16-rows16-s262208-raw-cap8192-t1024",
        ),
    ],
)
def test_p3_topk_transform_mate_compat_tilelang_direct_long_benchmarks_vs_torch_reference(
    monkeypatch: pytest.MonkeyPatch,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    tie_capacity: int,
    threads: int,
    label: str,
) -> None:
    _require_benchmark_env()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_MATE_COMPAT_TIE_CAPACITY", str(tie_capacity))
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_MATE_COMPAT_THREADS", str(threads))
    _benchmark_topk_mate_compat_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
        tie_capacity=tie_capacity,
        threads=threads,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, approx, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            True,
            True,
            "prod_model_b16_rows16_s262208_k512",
            id="topk-v2-tilelang-approx-prod-model-b16-rows16-s262208-raw",
        ),
        pytest.param(
            16,
            262208,
            512,
            64,
            True,
            False,
            "prod_model_b16_rows16_s262208_k512",
            id="topk-v2-tilelang-exact-prod-model-b16-rows16-s262208-raw",
        ),
    ],
)
def test_p3_topk_transform_v2_tilelang_direct_long_benchmarks_vs_torch_reference(
    monkeypatch: pytest.MonkeyPatch,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    approx: bool,
    label: str,
) -> None:
    _require_benchmark_env()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_CLUSTER_THRESHOLD", "131072")
    if approx:
        monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX", "1")
    else:
        monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX", raising=False)
    _benchmark_topk_v2_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
        approx=approx,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            "prod_model_b16_rows16_s262208_k512",
            id="split-hist-direct-prod-model-b16-rows16-s262208-page",
        ),
    ],
)
def test_p3_topk_transform_split_hist_direct_long_benchmark_vs_torch_reference(
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> None:
    _require_benchmark_env()
    _benchmark_topk_split_hist_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, chunk_size, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            2048,
            "prod_model_b16_rows16_s262208_k512",
            id="split-radix-kth-direct-prod-model-b16-rows16-s262208-c2048-page",
        ),
    ],
)
def test_p3_topk_transform_split_radix_kth_direct_long_benchmark_vs_torch_reference(
    monkeypatch: pytest.MonkeyPatch,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    chunk_size: int,
    label: str,
) -> None:
    _require_benchmark_env()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_SPLIT_RADIX_KTH_CHUNK_SIZE", str(chunk_size))
    _benchmark_topk_split_radix_kth_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
        chunk_size=chunk_size,
    )

@pytest.mark.parametrize(
    "topk_rows, max_seq_len, topk, page_size, write_raw, label",
    [
        pytest.param(
            16,
            262208,
            512,
            64,
            False,
            "prod_model_b16_rows16_s262208_k512",
            id="chunk-merge-direct-prod-model-b16-rows16-s262208-page",
        ),
    ],
)
def test_p3_topk_transform_chunk_merge_direct_long_benchmark_vs_torch_reference(
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    write_raw: bool,
    label: str,
) -> None:
    _require_benchmark_env()
    _benchmark_topk_chunk_merge_direct_shape(
        get_musa_device(),
        topk_rows=topk_rows,
        max_seq_len=max_seq_len,
        topk=topk,
        page_size=page_size,
        write_raw=write_raw,
        label=label,
    )

def test_p3_topk_transform_codegen_audit_dump() -> None:
    if os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_DUMP_TOPK_CODEGEN") != "1":
        pytest.skip("set SGLANG_DEEPSEEK_V4_MUSA_DUMP_TOPK_CODEGEN=1 to dump generated topk MUSA sources")
    _require_benchmark_env()
    _dump_topk_codegen_audit(get_musa_device())

def test_p3_topk_transform_two_phase_experimental_benchmark_vs_torch_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_benchmark_env()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_TWO_PHASE_TOPK", "1")
    _benchmark_topk_transform_shape(
        get_musa_device(),
        topk_rows=8,
        max_seq_len=1024,
        topk=32,
        page_size=16,
        write_raw=True,
        label="two_phase_exp_rows8_s1024_k32",
    )
