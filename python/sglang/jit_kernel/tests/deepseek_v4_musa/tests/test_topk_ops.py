# Migrated from the former monolithic DeepSeekV4 MUSA test file.

from __future__ import annotations

import importlib.util

import os

import sys

import types

from dataclasses import dataclass

from pathlib import Path

import pytest

import torch

from ..utils import MUSA_OPS, get_musa_device
from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops import topk_ops as TOPK_OPS

def _load_deepseek_v4_module_for_validator():
    module_name = "deepseek_v4_test_module"
    path = Path(__file__).resolve().parents[3] / "deepseek_v4.py"

    triton_module = types.ModuleType("triton")
    triton_module.__dict__["jit"] = lambda fn=None, **_: fn if fn is not None else (lambda inner: inner)
    triton_language_module = types.ModuleType("triton.language")
    triton_module.__dict__["language"] = triton_language_module

    def load_jit_stub() -> None:
        return None

    def make_cpp_args_stub() -> str:
        return ""

    utils_module = types.ModuleType("sglang.jit_kernel.utils")
    utils_module.__dict__["cache_once"] = lambda fn: fn
    utils_module.__dict__["is_arch_support_pdl"] = lambda: False
    utils_module.__dict__["load_jit"] = load_jit_stub
    utils_module.__dict__["make_cpp_args"] = make_cpp_args_stub

    debug_module = types.ModuleType("sglang.srt.debug_utils.deepseek_v4_debug_utils")
    debug_module.__dict__["deepseek_v4_moe_code_path_checker"] = types.SimpleNamespace(observed=0)

    saved_modules = {
        name: sys.modules.get(name)
        for name in [
            module_name,
            "triton",
            "triton.language",
            "sglang.jit_kernel.utils",
            "sglang.srt.debug_utils.deepseek_v4_debug_utils",
        ]
    }
    sys.modules["triton"] = triton_module
    sys.modules["triton.language"] = triton_language_module
    sys.modules["sglang.jit_kernel.utils"] = utils_module
    sys.modules["sglang.srt.debug_utils.deepseek_v4_debug_utils"] = debug_module

    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        for name, saved in saved_modules.items():
            if saved is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = saved

compress_forward_musa = MUSA_OPS.compress_forward_musa

compress_fused_norm_rope_inplace_musa = MUSA_OPS.compress_fused_norm_rope_inplace_musa

fused_rope_musa = MUSA_OPS.fused_rope_musa

fused_store_cache_musa = MUSA_OPS.fused_store_cache_musa

get_paged_mqa_logits_metadata_musa = MUSA_OPS.get_paged_mqa_logits_metadata_musa

rmsnorm_self_musa = MUSA_OPS.rmsnorm_self_musa

topk_transform_512_musa = MUSA_OPS.topk_transform_512_musa

@dataclass
class _DecodePlan:
    seq_lens: torch.Tensor
    compress_ratio: int

@dataclass
class _PrefillPlan:
    compress_ratio: int
    compress_plan: torch.Tensor
    write_plan: torch.Tensor

def _pack_prefill_rows(rows: list[tuple[int, int, int, int]]) -> torch.Tensor:
    if not rows:
        return torch.empty((0, 16), dtype=torch.uint8)
    return torch.tensor(rows, dtype=torch.int32).view(torch.uint8).reshape(len(rows), 16)

def _prefill_rows(plan: torch.Tensor) -> list[tuple[int, int, int, int]]:
    return [tuple(row) for row in plan.contiguous().view(torch.int32).reshape(-1, 4).tolist()]

def _prefill_plan_ref(
    compress_ratio: int,
    num_q_tokens: int,
    seq_lens: torch.Tensor,
    extend_lens: torch.Tensor,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    is_overlap = compress_ratio == 4
    effective_ratio = compress_ratio * (1 + int(is_overlap))
    compress_rows = []
    write_rows = []
    counter = 0
    for batch_id, (seq_len_tensor, extend_len_tensor) in enumerate(zip(seq_lens, extend_lens)):
        seq_len = int(seq_len_tensor.item())
        extend_len = int(extend_len_tensor.item())
        prefix_len = seq_len - extend_len
        base_pos = seq_len // compress_ratio * compress_ratio
        start_write_pos = base_pos
        if is_overlap:
            start_write_pos = base_pos - compress_ratio if base_pos >= compress_ratio else 0
        for j in range(extend_len):
            position = prefix_len + j
            row = (counter + j, batch_id, position, effective_ratio - min(j + 1, effective_ratio))
            if (position + 1) % compress_ratio == 0:
                compress_rows.append(row)
            if position >= start_write_pos:
                write_rows.append(row)
        counter += extend_len
    assert counter == num_q_tokens
    return compress_rows, write_rows

def _ratio4_prefill_ref(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    compress_rows: list[tuple[int, int, int, int]],
    write_rows: list[tuple[int, int, int, int]],
    head_dim: int,
    extra_data: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    buffer = kv_score_buffer.clone()
    out = torch.zeros((kv_score_input.shape[0], head_dim), dtype=kv_score_input.dtype)

    def read_slot(block_id: int, slot: int) -> torch.Tensor:
        if buffer.dim() == 2:
            return buffer[block_id * 8 + slot]
        return buffer[block_id, slot]

    def write_slot(block_id: int, slot: int, value: torch.Tensor) -> None:
        if buffer.dim() == 2:
            buffer[block_id * 8 + slot] = value
        else:
            buffer[block_id, slot] = value

    def run_write_rows() -> None:
        for ragged_id, batch_id, position, _window_len in write_rows:
            if extra_data is not None:
                block_id = int(indices[batch_id].item())
                if position < int(extra_data[batch_id, 3].item()):
                    block_id = int(extra_data[batch_id, 2].item())
                buffer[block_id, position % 4] = kv_score_input[ragged_id]
            else:
                write_slot(int(indices[batch_id].item()), position % 8, kv_score_input[ragged_id])

    def run_compress_rows() -> None:
        for ragged_id, batch_id, position, window_len in compress_rows:
            seq_len = position + 1
            kv_window = []
            score_window = []
            for i in range(8):
                if extra_data is not None and i < window_len:
                    source_block = int(extra_data[batch_id, 1].item())
                    if window_len > 4 and i < 4:
                        source_block = int(extra_data[batch_id, 0].item())
                    src = buffer[source_block, i % 4]
                elif i < window_len:
                    index = int(indices[batch_id].item())
                    src = read_slot(index, (seq_len + i) % 8)
                else:
                    src = kv_score_input[ragged_id + i - 7]
                src = src.reshape(4, head_dim)
                kv_window.append(src[0] if i < 4 else src[1])
                score_window.append(src[2] if i < 4 else src[3])
            if seq_len == 4:
                for i in range(4):
                    kv_window[i] = torch.zeros_like(kv_window[i])
                    score_window[i] = torch.full_like(score_window[i], -1e9)
            out[ragged_id] = _compress_ref(torch.stack(kv_window), torch.stack(score_window), ape)

    if extra_data is None:
        run_write_rows()
        run_compress_rows()
    else:
        run_compress_rows()
        run_write_rows()
    return out, buffer

def _ratio128_prefill_ref(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    compress_rows: list[tuple[int, int, int, int]],
    write_rows: list[tuple[int, int, int, int]],
    head_dim: int,
    extra_data: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    buffer = kv_score_buffer.clone()
    out = torch.zeros((kv_score_input.shape[0], head_dim), dtype=kv_score_input.dtype)
    if extra_data is None:
        load_indices = indices
    else:
        load_indices = extra_data.reshape(-1)
    for ragged_id, batch_id, position, _window_len in write_rows:
        buffer[int(indices[batch_id].item()), position % 128] = kv_score_input[ragged_id]
    for ragged_id, batch_id, _position, window_len in compress_rows:
        index = int(load_indices[batch_id].item())
        kv_window = []
        score_window = []
        for i in range(128):
            src = buffer[index, i] if i < window_len else kv_score_input[ragged_id + i - 127]
            src = src.reshape(2, head_dim)
            kv_window.append(src[0])
            score_window.append(src[1])
        out[ragged_id] = _compress_ref(torch.stack(kv_window), torch.stack(score_window), ape)
    return out, buffer

def _compress_ref(kv: torch.Tensor, score: torch.Tensor, ape: torch.Tensor) -> torch.Tensor:
    weights = torch.softmax(score.float() + ape.float(), dim=0)
    return torch.sum(kv.float() * weights, dim=0)

def _fused_norm_rope_ref(
    kv: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    freqs: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    normalized = (kv.float() * torch.rsqrt(kv.float().pow(2).mean(dim=-1, keepdim=True) + eps)) * weight.float()
    rope_dim = freqs.shape[-1] * 2
    rope_part = normalized if normalized.shape[-1] == rope_dim else normalized[..., -rope_dim:]
    reshaped = rope_part.reshape(rope_part.shape[0], -1, 2)
    rotated = torch.view_as_real(
        torch.view_as_complex(reshaped.contiguous()) * freqs[positions.long()].to(torch.complex64)
    ).flatten(-2)
    if normalized.shape[-1] == rope_dim:
        normalized = rotated
    else:
        normalized[..., -rope_dim:] = rotated
    return normalized.to(kv.dtype)

def _rope_reference(x: torch.Tensor, freqs: torch.Tensor, positions: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    x_complex = torch.view_as_complex(x.float().reshape(x.shape[0], x.shape[1], x.shape[2] // 2, 2).contiguous())
    freqs_for_pos = freqs[positions.long()].unsqueeze(1).to(torch.complex64)
    rotated = x_complex / freqs_for_pos if inverse else x_complex * freqs_for_pos
    return torch.view_as_real(rotated).flatten(-2).to(x.dtype)

def _topk_transform_expected_pages(
    raw_indices: torch.Tensor,
    page_tables: torch.Tensor,
    page_size: int,
) -> torch.Tensor:
    expected = torch.full_like(raw_indices, -1)
    for batch_id in range(raw_indices.shape[0]):
        valid = raw_indices[batch_id] >= 0
        if valid.any():
            raw = raw_indices[batch_id, valid]
            page_id = torch.div(raw, page_size, rounding_mode="floor").long()
            offset = raw - page_id.to(torch.int32) * page_size
            expected[batch_id, valid] = page_tables[batch_id, page_id] * page_size + offset
    return expected

def _assert_topk_transform_matches_reference(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_size: int,
    topk: int,
) -> None:
    batch_size, max_seq_len = scores.shape
    num_pages = (max_seq_len + page_size - 1) // page_size
    page_tables = torch.arange(batch_size * num_pages, dtype=torch.int32).reshape(batch_size, num_pages) + 100
    out_page_indices = torch.empty((batch_size, topk), dtype=torch.int32)
    out_raw_indices = torch.empty((batch_size, topk), dtype=torch.int32)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)

    for batch_id, seq_len_value in enumerate(seq_lens.tolist()):
        actual_raw = out_raw_indices[batch_id]
        if seq_len_value <= topk:
            expected_raw = torch.full((topk,), -1, dtype=torch.int32)
            if seq_len_value > 0:
                expected_raw[:seq_len_value] = torch.arange(seq_len_value, dtype=torch.int32)
            torch.testing.assert_close(actual_raw, expected_raw, rtol=0, atol=0)
        else:
            expected_raw = torch.topk(scores[batch_id, :seq_len_value], k=topk, largest=True, sorted=False).indices.to(
                torch.int32
            )
            torch.testing.assert_close(actual_raw.sort().values, expected_raw.sort().values, rtol=0, atol=0)
            assert torch.unique(actual_raw).numel() == topk
            assert int(actual_raw.min().item()) >= 0
            assert int(actual_raw.max().item()) < seq_len_value

    expected_page_indices = _topk_transform_expected_pages(out_raw_indices, page_tables, page_size)
    torch.testing.assert_close(out_page_indices, expected_page_indices, rtol=0, atol=0)

    out_page_indices_without_raw = torch.empty((batch_size, topk), dtype=torch.int32)
    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices_without_raw, page_size)
    torch.testing.assert_close(out_page_indices_without_raw, expected_page_indices, rtol=0, atol=0)

def test_topk_transform_512_musa_small_case() -> None:
    scores = torch.tensor([[0.1, 0.9, 0.3, 0.7], [0.5, 0.2, 0.8, 0.1]], dtype=torch.float32)
    seq_lens = torch.tensor([4, 2], dtype=torch.int32)
    page_tables = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
    out_page_indices = torch.empty((2, 4), dtype=torch.int32)
    out_raw_indices = torch.empty((2, 4), dtype=torch.int32)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, 2, out_raw_indices)

    assert sorted(out_raw_indices[0].tolist()) == [0, 1, 2, 3]
    assert sorted(out_page_indices[0].tolist()) == [20, 21, 22, 23]
    torch.testing.assert_close(out_raw_indices[1], torch.tensor([0, 1, -1, -1], dtype=torch.int32))
    torch.testing.assert_close(out_page_indices[1], torch.tensor([40, 41, -1, -1], dtype=torch.int32))

def test_topk_transform_512_musa_handles_padding_and_page_mapping_edges() -> None:
    scores = torch.tensor(
        [
            [0.1, 0.9, 0.3],
            [0.4, 0.2, 0.8],
            [0.7, 0.6, 0.5],
        ],
        dtype=torch.float32,
    )
    seq_lens = torch.tensor([3, 1, 0], dtype=torch.int32)
    page_tables = torch.tensor([[5, 6], [7, 8], [9, 10]], dtype=torch.int32)
    out_page_indices = torch.empty((3, 5), dtype=torch.int32)
    out_raw_indices = torch.empty((3, 5), dtype=torch.int32)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, 2, out_raw_indices)

    torch.testing.assert_close(out_raw_indices[0], torch.tensor([0, 1, 2, -1, -1], dtype=torch.int32))
    torch.testing.assert_close(out_page_indices[0], torch.tensor([10, 11, 12, -1, -1], dtype=torch.int32))
    torch.testing.assert_close(out_raw_indices[1], torch.tensor([0, -1, -1, -1, -1], dtype=torch.int32))
    torch.testing.assert_close(out_page_indices[1], torch.tensor([14, -1, -1, -1, -1], dtype=torch.int32))
    torch.testing.assert_close(out_raw_indices[2], torch.full((5,), -1, dtype=torch.int32))
    torch.testing.assert_close(out_page_indices[2], torch.full((5,), -1, dtype=torch.int32))

def test_topk_transform_512_musa_p8_shape_matches_reference() -> None:
    scores = torch.linspace(0.0, 1.0, 128, dtype=torch.float32).unsqueeze(0)
    seq_lens = torch.tensor([128], dtype=torch.int32)
    page_tables = torch.arange(8, dtype=torch.int32).unsqueeze(0) + 100
    out_page_indices = torch.empty((1, 512), dtype=torch.int32)
    out_raw_indices = torch.empty((1, 512), dtype=torch.int32)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, 64, out_raw_indices)

    torch.testing.assert_close(out_raw_indices[0, :128], torch.arange(128, dtype=torch.int32))
    torch.testing.assert_close(out_page_indices[0, :128], torch.arange(128, dtype=torch.int32) + 6400)
    torch.testing.assert_close(out_raw_indices[0, 128:], torch.full((384,), -1, dtype=torch.int32))
    torch.testing.assert_close(out_page_indices[0, 128:], torch.full((384,), -1, dtype=torch.int32))

@pytest.mark.parametrize(
    ("name", "topk_rows", "max_seq_len", "topk", "page_size", "seq_lens_values"),
    [
        ("near_zero_page_edges", 5, 17, 8, 4, [0, 1, 4, 8, 17]),
        ("wide_signed_realish", 4, 257, 32, 64, [7, 64, 129, 257]),
        ("mostly_negative_large", 3, 513, 64, 64, [63, 256, 513]),
        ("tie_like_sequential", 4, 64, 64, 16, [0, 1, 16, 64]),
        (
            "prod_model_b16_i128_o128_rows2048_s64_topk_transform_512",
            2048,
            64,
            512,
            64,
            [64] * 2048,
        ),
    ],
)
def test_topk_transform_512_musa_seeded_shape_and_score_distribution_sweep(
    name: str,
    topk_rows: int,
    max_seq_len: int,
    topk: int,
    page_size: int,
    seq_lens_values: list[int],
) -> None:
    generator = torch.Generator().manual_seed(20260429 + max_seq_len + topk)
    if name == "near_zero_page_edges":
        scores = torch.randn((topk_rows, max_seq_len), generator=generator, dtype=torch.float32) * 1e-3
    elif name == "wide_signed_realish":
        scores = torch.empty((topk_rows, max_seq_len), dtype=torch.float32).uniform_(
            -10000.0, 10000.0, generator=generator
        )
    elif name == "mostly_negative_large":
        scores = -torch.empty((topk_rows, max_seq_len), dtype=torch.float32).uniform_(0.0, 1000.0, generator=generator)
        scores[:, ::17] = torch.empty((topk_rows, (max_seq_len + 16) // 17), dtype=torch.float32).uniform_(
            0.0, 3.0, generator=generator
        )
    else:
        scores = torch.randint(-3, 4, (topk_rows, max_seq_len), generator=generator, dtype=torch.int32).to(torch.float32)

    seq_lens = torch.tensor(seq_lens_values, dtype=torch.int32)

    _assert_topk_transform_matches_reference(scores, seq_lens, page_size, topk)

@pytest.mark.parametrize("batch_size", [1, 2, 4, 8, 16, 32, 64])
@pytest.mark.parametrize("max_seq_len", [128, 256, 512, 1024, 2048, 4096])
def test_topk_transform_512_musa_large_batch_and_seq_sweep(
    batch_size: int,
    max_seq_len: int,
) -> None:
    generator = torch.Generator().manual_seed(20260430 + batch_size * 13 + max_seq_len)
    scores = torch.randn((batch_size, max_seq_len), generator=generator, dtype=torch.float32)
    page_size = 128
    topk = min(512, max(32, max_seq_len // 8))

    if batch_size == 1:
        seq_lens = torch.tensor([max_seq_len], dtype=torch.int32)
    else:
        seq_lens = torch.linspace(128, max_seq_len, steps=batch_size).round().to(torch.int32)
        seq_lens = torch.clamp(seq_lens, min=128, max=max_seq_len)

    _assert_topk_transform_matches_reference(scores, seq_lens, page_size, topk)

def test_topk_transform_512_musa_dispatches_torch_fallback_on_musa(monkeypatch) -> None:
    pytest.skip("MUSA torch fallback is fail-closed in production paths")
    device = get_musa_device()
    scores = torch.linspace(0.0, 1.0, 128, device=device, dtype=torch.float32).unsqueeze(0).contiguous()
    seq_lens = torch.tensor([128], device=device, dtype=torch.int32)
    page_tables = (torch.arange(1, device=device, dtype=torch.int32).unsqueeze(0) + 100).contiguous()
    out_page_indices = torch.empty((1, 512), device=device, dtype=torch.int32)
    out_raw_indices = torch.empty((1, 512), device=device, dtype=torch.int32)
    called = {"torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_torch(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["torch"] += 1
        _out_raw_indices.fill_(-1)
        _out_raw_indices[0, :128] = torch.arange(128, device=device, dtype=torch.int32)
        _out_page_indices.fill_(-1)
        _out_page_indices[0, :128] = torch.arange(128, device=device, dtype=torch.int32) + 25600

    monkeypatch.setenv("SGLANG_MUSA_ALLOW_TORCH_FALLBACK", "1")
    monkeypatch.setattr(MUSA_OPS.topk_ops, "_get_mate_topk_transform_512", lambda: (_ for _ in ()).throw(ImportError("forced miss")))
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, 256, out_raw_indices)

    assert called == {"torch": 1}
    torch.testing.assert_close(out_raw_indices[0, :128], torch.arange(128, device=device, dtype=torch.int32))
    torch.testing.assert_close(out_page_indices[0, :128], torch.arange(128, device=device, dtype=torch.int32) + 25600)
    torch.testing.assert_close(out_raw_indices[0, 128:], torch.full((384,), -1, device=device, dtype=torch.int32))
    torch.testing.assert_close(out_page_indices[0, 128:], torch.full((384,), -1, device=device, dtype=torch.int32))

def test_topk_transform_512_musa_blocks_torch_fallback_by_default(monkeypatch) -> None:
    device = get_musa_device()
    scores = torch.linspace(0.0, 1.0, 128, device=device, dtype=torch.float32).unsqueeze(0).contiguous()
    seq_lens = torch.tensor([128], device=device, dtype=torch.int32)
    page_tables = (torch.arange(1, device=device, dtype=torch.int32).unsqueeze(0) + 100).contiguous()
    out_page_indices = torch.empty((1, 512), device=device, dtype=torch.int32)
    out_raw_indices = torch.empty((1, 512), device=device, dtype=torch.int32)
    called = {"torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.delenv("SGLANG_MUSA_ALLOW_TORCH_FALLBACK", raising=False)
    monkeypatch.delenv("SGLANG_DEBUG_MUSA_ALLOW_TORCH_FALLBACK", raising=False)
    monkeypatch.setattr(MUSA_OPS.topk_ops, "_get_mate_topk_transform_512", lambda: (_ for _ in ()).throw(ImportError("forced miss")))
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    with pytest.raises(NotImplementedError, match="no torch fallback by default"):
        topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, 256, out_raw_indices)

    assert called == {"torch": 0}

def test_topk_transform_512_musa_dispatches_long_topk512_select_on_musa(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 16
    max_seq_len = 262208
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    out_raw_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_select(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["select"] += 1
        _out_page_indices.fill_(7)
        _out_raw_indices.fill_(3)
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_DISABLE_LONG_TOPK512", raising=False)
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "0")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)

    assert called == {"select": 1, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 7))
    torch.testing.assert_close(out_raw_indices, torch.full_like(out_raw_indices, 3))

def test_topk_transform_512_musa_env_dispatches_mate_before_tilelang(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 64
    page_size = 64
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows, device=device, dtype=torch.int32).reshape(topk_rows, 1)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    out_raw_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"mate": 0, "sequential": 0, "torch": 0}

    def fake_import_module(name):
        assert name == "mate"

        def fake_mate_topk(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
            called["mate"] += 1
            _out_page_indices.fill_(41)
            assert _out_raw_indices is not None
            _out_raw_indices.fill_(43)

        return types.SimpleNamespace(topk_transform_512=fake_mate_topk)

    def fake_sequential(*_args, **_kwargs):
        called["sequential"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_TOPK512", "1")
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_NV_COMPAT_TOPK512", raising=False)
    monkeypatch.setattr(MUSA_OPS, "_get_mate_topk_transform_512", lambda: fake_import_module("mate").topk_transform_512)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", fake_sequential)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)

    assert called == {"mate": 1, "sequential": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 41))
    torch.testing.assert_close(out_raw_indices, torch.full_like(out_raw_indices, 43))

def test_topk_transform_512_musa_dispatches_short_mate_without_env_for_strided_inputs(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 64
    page_size = 64
    scores = torch.rand((topk_rows, max_seq_len + 16), device=device, dtype=torch.float32)[:, :max_seq_len]
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * 2, device=device, dtype=torch.int32).reshape(topk_rows, 2)[:, :1]
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    out_raw_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"mate": 0, "sequential": 0, "torch": 0}

    assert scores.stride(-1) == 1 and not scores.is_contiguous()
    assert page_tables.stride(-1) == 1 and not page_tables.is_contiguous()

    def fake_import_module(name):
        assert name == "mate"

        def fake_mate_topk(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
            called["mate"] += 1
            assert _scores.stride(-1) == 1
            assert _page_tables.stride(-1) == 1
            _out_page_indices.fill_(53)
            assert _out_raw_indices is not None
            _out_raw_indices.fill_(59)

        return types.SimpleNamespace(topk_transform_512=fake_mate_topk)

    def fake_sequential(*_args, **_kwargs):
        called["sequential"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_TOPK512", raising=False)
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_NV_COMPAT_TOPK512", raising=False)
    monkeypatch.setattr(MUSA_OPS, "_get_mate_topk_transform_512", lambda: fake_import_module("mate").topk_transform_512)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", fake_sequential)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)

    assert called == {"mate": 1, "sequential": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 53))
    torch.testing.assert_close(out_raw_indices, torch.full_like(out_raw_indices, 59))

def test_topk_transform_512_musa_mate_long_shape_requires_nv_compat_gate(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"select": 0, "torch": 0}

    def fail_import_module(_name):
        raise AssertionError("mate import should be skipped for long shapes without the NV-compatible gate")

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_select(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["select"] += 1
        _out_page_indices.fill_(47)
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "0")
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_NV_COMPAT_TOPK512", raising=False)
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_DISABLE_LONG_TOPK512", raising=False)
    monkeypatch.setattr(MUSA_OPS.importlib, "import_module", fail_import_module)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"select": 1, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 47))

def test_topk_transform_512_musa_env_dispatches_split_hist_before_select(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"split": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_split(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["split"] += 1
        _out_page_indices.fill_(11)
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SPLIT_HIST_TOPK512", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", fake_split)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"split": 1, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 11))

def test_topk_transform_512_musa_env_dispatches_topk_v2_before_split_hist(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"topk_v2": 0, "split": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_topk_v2(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["topk_v2"] += 1
        _out_page_indices.fill_(17)
        return True, None

    def fake_split(*_args, **_kwargs):
        called["split"] += 1
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_TOPK_V2_TILELANG", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SPLIT_HIST_TOPK512", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_v2_musa", fake_topk_v2)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", fake_split)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"topk_v2": 1, "split": 0, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 17))

def test_topk_transform_512_v2_large_exact_prefers_v2_large(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 262208
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"v2_large": 0, "split_hist": 0, "split_radix": 0, "mate_compat": 0}

    def fake_v2_large(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices, **kwargs):
        called["v2_large"] += 1
        assert kwargs == {"prefer_candidate_refine": False}
        _out_page_indices.fill_(19)
        return True, None

    def fake_split_hist(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["split_hist"] += 1
        _out_page_indices.fill_(41)
        return True, None

    def fake_split_radix(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["split_radix"] += 1
        _out_page_indices.fill_(29)
        return True, None

    def fake_mate_compat(*_args, **_kwargs):
        called["mate_compat"] += 1
        return True, None

    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX", raising=False)
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_EXACT_BACKEND", raising=False)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_v2_large_exact_musa", fake_v2_large)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", fake_split_hist)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_radix_kth_musa", fake_split_radix)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_mate_compat_musa", fake_mate_compat)

    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_v2_musa(
        scores, seq_lens, page_tables, out_page_indices, page_size, None
    )

    assert ok, reason
    assert called == {"v2_large": 1, "split_hist": 0, "split_radix": 0, "mate_compat": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 19))

def test_topk_transform_512_v2_large_exact_backend_selects_candidate_refine(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 262208
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"v2_large": 0, "split_radix": 0}

    def fake_v2_large(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices, **kwargs):
        called["v2_large"] += 1
        assert kwargs == {"prefer_candidate_refine": True}
        _out_page_indices.fill_(23)
        return True, None

    def fake_split_radix(*_args, **_kwargs):
        called["split_radix"] += 1
        return True, None

    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX", raising=False)
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_EXACT_BACKEND", "v2_large_candidate")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_v2_large_exact_musa", fake_v2_large)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_radix_kth_musa", fake_split_radix)

    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_v2_musa(
        scores, seq_lens, page_tables, out_page_indices, page_size, None
    )

    assert ok, reason
    assert called == {"v2_large": 1, "split_radix": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 23))

def test_topk_transform_512_v2_large_exact_falls_back_to_split_radix(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 262208
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"v2_large": 0, "split_hist": 0, "split_radix": 0}

    def fake_v2_large(*_args, **_kwargs):
        called["v2_large"] += 1
        return False, "forced v2-large miss"

    def fake_split_hist(*_args, **_kwargs):
        called["split_hist"] += 1
        return False, "forced split-hist miss"

    def fake_split_radix(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["split_radix"] += 1
        _out_page_indices.fill_(31)
        return True, None

    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX", raising=False)
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_EXACT_BACKEND", raising=False)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_v2_large_exact_musa", fake_v2_large)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", fake_split_hist)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_radix_kth_musa", fake_split_radix)

    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_v2_musa(
        scores, seq_lens, page_tables, out_page_indices, page_size, None
    )

    assert ok, reason
    assert called == {"v2_large": 1, "split_hist": 0, "split_radix": 1}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 31))

def test_topk_transform_512_v2_large_candidate_refine_dispatch(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 262208
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    out_raw_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {
        "count_bits": [],
        "threshold_bits": [],
        "candidate_count_bits": [],
        "standard_write": 0,
        "finalize": 0,
        "select": 0,
    }
    gather_kwargs = {}

    def fake_count_factory(_max_seq_len, _stride, current_bit, **kwargs):
        called["count_bits"].append((current_bit, kwargs.get("name_prefix")))

        def kernel(*_args):
            return None

        return kernel

    def fake_threshold_factory(_topk, _num_chunks, current_bit, **kwargs):
        called["threshold_bits"].append((current_bit, kwargs.get("name_prefix")))

        def kernel(*_args):
            return None

        return kernel

    def fake_init_factory(*_args, **_kwargs):
        def kernel(*_kernel_args):
            return None

        return kernel

    def fake_gather_factory(*_args, **kwargs):
        gather_kwargs.update(kwargs)

        def kernel(*_kernel_args):
            return None

        return kernel

    def fake_candidate_count_factory(_max_seq_len, _stride, current_bit, _capacity, **_kwargs):
        called["candidate_count_bits"].append(current_bit)

        def kernel(*_args):
            return None

        return kernel

    def fake_candidate_threshold_factory(*_args, **_kwargs):
        def kernel(*_kernel_args):
            return None

        return kernel

    def fake_gather_count_factory(*_args, **_kwargs):
        def kernel(*_kernel_args):
            return None

        return kernel

    def fake_prefix_factory(*_args, **_kwargs):
        def kernel(*_kernel_args):
            return None

        return kernel

    def fake_gather_write_factory(*_args, **_kwargs):
        def kernel(*kernel_args):
            called["standard_write"] += 1
            kernel_args[-2].fill_(17)
            kernel_args[-1].fill_(19)

        return kernel

    def fake_finalize_factory(*_args, **_kwargs):
        def kernel(*kernel_args):
            called["finalize"] += 1
            kernel_args[-2].fill_(37)
            kernel_args[-1].fill_(41)

        return kernel

    def fake_select_factory(*_args, **_kwargs):
        def kernel(_counters, candidate_page_indices, candidate_raw_indices, _out_page_indices, _out_raw_indices):
            called["select"] += 1
            _out_page_indices.copy_(candidate_page_indices)
            _out_raw_indices.copy_(candidate_raw_indices)

        return kernel

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_REFINE", "1")
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_FAST_CLIP", raising=False)
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_CAPACITY", raising=False)
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_PREFIX_BYTES", raising=False)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_split_radix_count_kernel", fake_count_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_split_radix_threshold_kernel", fake_threshold_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_split_radix_gather_count_kernel", fake_gather_count_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_split_radix_prefix_kernel", fake_prefix_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_split_radix_gather_write_kernel", fake_gather_write_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_v2_large_candidate_init_kernel", fake_init_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_v2_large_candidate_gather_kernel", fake_gather_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_v2_large_candidate_count_kernel", fake_candidate_count_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_v2_large_candidate_threshold_kernel", fake_candidate_threshold_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_v2_large_candidate_finalize_kernel", fake_finalize_factory)
    monkeypatch.setattr(MUSA_OPS, "_tilelang_topk_transform_512_v2_large_candidate_select_kernel", fake_select_factory)

    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_v2_large_exact_musa(
        scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
    )

    assert ok, reason
    assert called["count_bits"] == [
        (24, "v2_large"),
        (16, "v2_large"),
        (8, "v2_large"),
        (0, "v2_large"),
        (24, "v2_large_candidate"),
        (16, "v2_large_candidate"),
    ]
    assert called["threshold_bits"] == [
        (24, "v2_large"),
        (16, "v2_large"),
        (8, "v2_large"),
        (0, "v2_large"),
        (24, "v2_large_candidate"),
        (16, "v2_large_candidate"),
    ]
    assert called["candidate_count_bits"] == [8, 0]
    assert called["standard_write"] == 1
    assert called["finalize"] == 1
    assert called["select"] == 1
    assert gather_kwargs["prefix_bytes"] == 2
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 37))
    torch.testing.assert_close(out_raw_indices, torch.full_like(out_raw_indices, 41))

def test_topk_transform_512_v2_large_approx_reuses_mate_compat(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 262208
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"split_radix": 0, "mate_compat": 0}

    def fake_split_radix(*_args, **_kwargs):
        called["split_radix"] += 1
        return True, None

    def fake_mate_compat(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["mate_compat"] += 1
        _out_page_indices.fill_(23)
        return True, None

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_radix_kth_musa", fake_split_radix)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_mate_compat_musa", fake_mate_compat)

    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_v2_musa(
        scores, seq_lens, page_tables, out_page_indices, page_size, None
    )

    assert ok, reason
    assert called == {"split_radix": 0, "mate_compat": 1}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 23))

def test_topk_transform_512_v2_large_approx_can_select_nv_v2_aligned(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 262208
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"mate_compat": 0, "nv_v2_aligned": 0}

    def fake_mate_compat(*_args, **_kwargs):
        called["mate_compat"] += 1
        return True, None

    def fake_nv_v2_aligned(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["nv_v2_aligned"] += 1
        _out_page_indices.fill_(29)
        return True, None

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_APPROX_BACKEND", "nv_v2_aligned")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_mate_compat_musa", fake_mate_compat)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_nv_v2_aligned_musa", fake_nv_v2_aligned)

    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_v2_musa(
        scores, seq_lens, page_tables, out_page_indices, page_size, None
    )

    assert ok, reason
    assert called == {"mate_compat": 0, "nv_v2_aligned": 1}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 29))

def test_topk_transform_512_v2_large_approx_can_select_nv_v2_cache2stage(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 262208
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"nv_v2_aligned": 0, "nv_v2_cache2stage": 0}

    def fake_nv_v2_aligned(*_args, **_kwargs):
        called["nv_v2_aligned"] += 1
        return True, None

    def fake_nv_v2_cache2stage(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["nv_v2_cache2stage"] += 1
        _out_page_indices.fill_(31)
        return True, None

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_APPROX_BACKEND", "nv_v2_cache2stage")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_nv_v2_aligned_musa", fake_nv_v2_aligned)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_nv_v2_cache2stage_musa", fake_nv_v2_cache2stage)

    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_v2_musa(
        scores, seq_lens, page_tables, out_page_indices, page_size, None
    )

    assert ok, reason
    assert called == {"nv_v2_aligned": 0, "nv_v2_cache2stage": 1}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 31))

def test_topk_transform_512_musa_env_dispatches_split_radix_kth_before_chunk_merge(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"split_radix": 0, "chunk_merge": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_split_radix(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["split_radix"] += 1
        _out_page_indices.fill_(13)
        return True, None

    def fake_chunk_merge(*_args, **_kwargs):
        called["chunk_merge"] += 1
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SPLIT_RADIX_KTH_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_CHUNK_MERGE_TOPK512", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_radix_kth_musa", fake_split_radix)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", fake_chunk_merge)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"split_radix": 1, "chunk_merge": 0, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 13))

def test_topk_transform_512_musa_env_dispatches_chunk_merge_before_select(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"chunk": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_chunk(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["chunk"] += 1
        _out_page_indices.fill_(13)
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_CHUNK_MERGE_TOPK512", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", fake_chunk)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"chunk": 1, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 13))

def test_topk_transform_512_musa_env_dispatches_select_pc_before_select(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"select_pc": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_select_pc(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["select_pc"] += 1
        _out_page_indices.fill_(17)
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "0")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"select_pc": 1, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 17))

def test_topk_transform_512_musa_env_dispatches_select_pc_v2_before_select_pc(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_select_pc_v2(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["select_pc_v2"] += 1
        _out_page_indices.fill_(19)
        return True, None

    def fake_select_pc(*_args, **_kwargs):
        called["select_pc"] += 1
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_V2_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "0")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_v2_musa", fake_select_pc_v2)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"select_pc_v2": 1, "select_pc": 0, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 19))

def test_topk_transform_512_musa_env_dispatches_select_warp_hist_before_select_pc_v2(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"warp_hist": 0, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_warp_hist(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["warp_hist"] += 1
        _out_page_indices.fill_(23)
        return True, None

    def fake_select_pc_v2(*_args, **_kwargs):
        called["select_pc_v2"] += 1
        return True, None

    def fake_select_pc(*_args, **_kwargs):
        called["select_pc"] += 1
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_WARP_HIST_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_V2_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_warp_hist_musa", fake_warp_hist)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_v2_musa", fake_select_pc_v2)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"warp_hist": 1, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 23))

def test_topk_transform_512_musa_env_dispatches_single_hist12_before_select_pc_v2(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"single_hist12": 0, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_single_hist12(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["single_hist12"] += 1
        _out_page_indices.fill_(29)
        return True, None

    def fake_select_pc_v2(*_args, **_kwargs):
        called["select_pc_v2"] += 1
        return True, None

    def fake_select_pc(*_args, **_kwargs):
        called["select_pc"] += 1
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SINGLE_HIST12_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_V2_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_warp_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_single_hist12_musa", fake_single_hist12)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_v2_musa", fake_select_pc_v2)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"single_hist12": 1, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 29))

def test_topk_transform_512_musa_env_dispatches_streaming_refine_before_select_pc_v2(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"streaming_refine": 0, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_streaming_refine(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["streaming_refine"] += 1
        _out_page_indices.fill_(31)
        return True, None

    def fake_select_pc_v2(*_args, **_kwargs):
        called["select_pc_v2"] += 1
        return True, None

    def fake_select_pc(*_args, **_kwargs):
        called["select_pc"] += 1
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_STREAMING_REFINE_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_V2_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_warp_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_single_hist12_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_streaming_refine_musa", fake_streaming_refine)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_v2_musa", fake_select_pc_v2)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"streaming_refine": 1, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 31))

def test_topk_transform_512_musa_env_dispatches_streaming_refine_v2_before_select_pc_v2(monkeypatch) -> None:
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"streaming_refine": 0, "streaming_refine_v2": 0, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_streaming_refine(*_args, **_kwargs):
        called["streaming_refine"] += 1
        return False, "unsafe path disabled"

    def fake_streaming_refine_v2(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["streaming_refine_v2"] += 1
        _out_page_indices.fill_(37)
        return True, None

    def fake_select_pc_v2(*_args, **_kwargs):
        called["select_pc_v2"] += 1
        return True, None

    def fake_select_pc(*_args, **_kwargs):
        called["select_pc"] += 1
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_STREAMING_REFINE_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_STREAMING_REFINE_V2_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_V2_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512", "1")
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_warp_hist_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_single_hist12_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_streaming_refine_musa", fake_streaming_refine)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_streaming_refine_v2_musa", fake_streaming_refine_v2)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_v2_musa", fake_select_pc_v2)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(MUSA_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(MUSA_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"streaming_refine": 1, "streaming_refine_v2": 1, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 37))

def _clear_topk_transform_env(monkeypatch) -> None:
    for name in (
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_TOPK_V2_TILELANG",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SPLIT_HIST_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SPLIT_RADIX_KTH_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_CHUNK_MERGE_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_WARP_HIST_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SINGLE_HIST12_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_STREAMING_REFINE_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_STREAMING_REFINE_V2_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_V2_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_UNSAFE_TILELANG_MATE_COMPAT_TOPK512",
        "SGLANG_DEEPSEEK_V4_MUSA_ALLOW_UNSAFE_TILELANG_MATE_COMPAT_RAW",
    ):
        monkeypatch.delenv(name, raising=False)


def test_topk_transform_512_musa_nonexact_env_dispatches_mate_compat_before_exact_paths(monkeypatch) -> None:
    _clear_topk_transform_env(monkeypatch)
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"mate_compat": 0, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}

    def miss_tilelang(*_args, **_kwargs):
        return False, "forced miss"

    def fake_mate_compat(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["mate_compat"] += 1
        _out_page_indices.fill_(53)
        return True, None

    def fake_select_pc_v2(*_args, **_kwargs):
        called["select_pc_v2"] += 1
        return True, None

    def fake_select_pc(*_args, **_kwargs):
        called["select_pc"] += 1
        return True, None

    def fake_select(*_args, **_kwargs):
        called["select"] += 1
        return True, None

    def fake_torch(*_args, **_kwargs):
        called["torch"] += 1

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_NONEXACT_BACKEND", "tilelang_mate_compat")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_UNSAFE_TILELANG_MATE_COMPAT_TOPK512", "1")
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_COMPAT_TILELANG_TOPK512", raising=False)
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_V2_TOPK512", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512", "1")
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_sequential_musa", miss_tilelang)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_split_hist_musa", miss_tilelang)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_chunk_merge_musa", miss_tilelang)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_select_warp_hist_musa", miss_tilelang)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_single_hist12_musa", miss_tilelang)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_streaming_refine_musa", miss_tilelang)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_streaming_refine_v2_musa", miss_tilelang)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_mate_compat_musa", fake_mate_compat)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_select_pc_v2_musa", fake_select_pc_v2)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_select_musa", fake_select)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_two_phase_musa", miss_tilelang)
    monkeypatch.setattr(TOPK_OPS, "_torch_topk_transform_512_musa", fake_torch)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"mate_compat": 1, "select_pc_v2": 0, "select_pc": 0, "select": 0, "torch": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 53))

def test_topk_transform_512_musa_nonexact_env_defaults_to_mate(monkeypatch) -> None:
    _clear_topk_transform_env(monkeypatch)
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"mate": 0, "mate_compat": 0, "select_pc": 0}

    def fake_import_module(name):
        assert name == "mate"

        def fake_mate_topk(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
            called["mate"] += 1
            _out_page_indices.fill_(61)

        return types.SimpleNamespace(topk_transform_512=fake_mate_topk)

    def fake_mate_compat(*_args, **_kwargs):
        called["mate_compat"] += 1
        return True, None

    def fake_select_pc(*_args, **_kwargs):
        called["select_pc"] += 1
        return True, None

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "1")
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_NONEXACT_BACKEND", raising=False)
    monkeypatch.setattr(TOPK_OPS, "_get_mate_topk_transform_512", lambda: fake_import_module("mate").topk_transform_512)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_sequential_musa", lambda *_args, **_kwargs: (False, "forced miss"))
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_mate_compat_musa", fake_mate_compat)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"mate": 1, "mate_compat": 0, "select_pc": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 61))

def test_topk_transform_512_musa_nonexact_backend_can_select_mate(monkeypatch) -> None:
    _clear_topk_transform_env(monkeypatch)
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    called = {"mate": 0, "mate_compat": 0, "select_pc": 0}

    def fake_import_module(name):
        assert name == "mate"

        def fake_mate_topk(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
            called["mate"] += 1
            _out_page_indices.fill_(61)

        return types.SimpleNamespace(topk_transform_512=fake_mate_topk)

    def fake_mate_compat(*_args, **_kwargs):
        called["mate_compat"] += 1
        return True, None

    def fake_select_pc(*_args, **_kwargs):
        called["select_pc"] += 1
        return True, None

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_NONEXACT_BACKEND", "mate")
    monkeypatch.setattr(TOPK_OPS, "_get_mate_topk_transform_512", lambda: fake_import_module("mate").topk_transform_512)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_sequential_musa", lambda *_args, **_kwargs: (False, "forced miss"))
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_mate_compat_musa", fake_mate_compat)
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_select_pc_musa", fake_select_pc)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

    assert called == {"mate": 1, "mate_compat": 0, "select_pc": 0}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 61))


def test_topk_transform_512_mate_compat_rejects_without_unsafe_env(monkeypatch) -> None:
    _clear_topk_transform_env(monkeypatch)
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_ALLOW_UNSAFE_TILELANG_MATE_COMPAT_RAW", raising=False)
    scores = torch.empty((1, 1024), dtype=torch.float32)
    seq_lens = torch.full((1,), 1024, dtype=torch.int32)
    page_tables = torch.empty((1, 16), dtype=torch.int32)
    out_page_indices = torch.empty((1, 512), dtype=torch.int32)
    out_raw_indices = None

    ok, reason = TOPK_OPS._try_tilelang_topk_transform_512_mate_compat_musa(
        scores, seq_lens, page_tables, out_page_indices, 64, out_raw_indices
    )

    assert not ok
    assert reason is not None and "TileLang mate-compatible topk is disabled" in reason


def test_topk_transform_512_musa_explicit_mate_compat_without_unsafe_falls_back_to_mate(monkeypatch) -> None:
    _clear_topk_transform_env(monkeypatch)
    device = get_musa_device()
    topk_rows = 2
    max_seq_len = 1024
    page_size = 64
    num_pages = (max_seq_len + page_size - 1) // page_size
    scores = torch.rand((topk_rows, max_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.full((topk_rows,), max_seq_len, device=device, dtype=torch.int32)
    page_tables = torch.arange(topk_rows * num_pages, device=device, dtype=torch.int32).reshape(topk_rows, num_pages)
    out_page_indices = torch.empty((topk_rows, 512), device=device, dtype=torch.int32)
    out_raw_indices = torch.empty_like(out_page_indices)
    called = {"mate": 0, "mate_compat": 0}

    def fake_mate_compat(*_args, **_kwargs):
        called["mate_compat"] += 1
        return False, "TileLang mate-compatible topk is disabled"

    def fake_mate(_scores, _seq_lens, _page_tables, _out_page_indices, _page_size, _out_raw_indices):
        called["mate"] += 1
        _out_page_indices.fill_(61)
        _out_raw_indices.fill_(7)
        return True, None

    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "1")
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_NONEXACT_BACKEND", "tilelang_mate_compat")
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_sequential_musa", lambda *_args, **_kwargs: (False, "forced miss"))
    monkeypatch.setattr(TOPK_OPS, "_try_tilelang_topk_transform_512_mate_compat_musa", fake_mate_compat)
    monkeypatch.setattr(TOPK_OPS, "_try_mate_topk_transform_512_musa", fake_mate)

    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)

    assert called == {"mate": 1, "mate_compat": 1}
    torch.testing.assert_close(out_page_indices, torch.full_like(out_page_indices, 61))
    torch.testing.assert_close(out_raw_indices, torch.full_like(out_raw_indices, 7))

def test_topk_transform_512_v2_metadata_fallback_validator_accepts_plan_shape() -> None:
    deepseek_v4_module = _load_deepseek_v4_module_for_validator()
    validator = getattr(deepseek_v4_module, "_validate_topk_transform_512_v2_metadata_fallback")
    metadata = torch.zeros((3, 4), dtype=torch.int32)

    validator(metadata, batch_size=2)

def test_topk_transform_512_v2_metadata_fallback_validator_rejects_bad_dim() -> None:
    deepseek_v4_module = _load_deepseek_v4_module_for_validator()
    validator = getattr(deepseek_v4_module, "_validate_topk_transform_512_v2_metadata_fallback")
    metadata = torch.zeros((3, 4, 1), dtype=torch.int32)

    with pytest.raises(ValueError, match="2D metadata"):
        validator(metadata, batch_size=2)

def test_topk_transform_512_v2_metadata_fallback_validator_rejects_bad_shape() -> None:
    deepseek_v4_module = _load_deepseek_v4_module_for_validator()
    validator = getattr(deepseek_v4_module, "_validate_topk_transform_512_v2_metadata_fallback")
    metadata = torch.zeros((2, 4), dtype=torch.int32)

    with pytest.raises(ValueError, match="metadata shape"):
        validator(metadata, batch_size=2)

def test_topk_transform_512_v2_musa_wrapper_dispatches_to_v2_helper(monkeypatch) -> None:
    deepseek_v4_module = _load_deepseek_v4_module_for_validator()
    calls = []

    def fake_is_musa_tensor(tensor: torch.Tensor) -> bool:
        return tensor is scores

    def fake_topk_transform_512_v2_musa(
        got_scores: torch.Tensor,
        got_seq_lens: torch.Tensor,
        got_page_tables: torch.Tensor,
        got_out_page_indices: torch.Tensor,
        got_page_size: int,
        got_metadata: torch.Tensor,
    ) -> None:
        calls.append((got_scores, got_seq_lens, got_page_tables, got_out_page_indices, got_page_size, got_metadata))
        got_out_page_indices.fill_(7)

    module = types.ModuleType("sglang.srt.hardware_backend.layers.deepseek_v4_musa_ops")
    module.__dict__["topk_transform_512_v2_musa"] = fake_topk_transform_512_v2_musa
    monkeypatch.setitem(sys.modules, "sglang.srt.hardware_backend.layers.deepseek_v4_musa_ops", module)
    monkeypatch.setattr(deepseek_v4_module, "_is_musa_tensor", fake_is_musa_tensor)

    scores = torch.tensor([[0.1, 0.9], [0.3, 0.2]], dtype=torch.float32)
    seq_lens = torch.tensor([2, 1], dtype=torch.int32)
    page_tables = torch.tensor([[3], [4]], dtype=torch.int32)
    out_page_indices = torch.empty((2, 2), dtype=torch.int32)
    metadata = torch.zeros((3, 4), dtype=torch.int32)

    deepseek_v4_module.topk_transform_512_v2(scores, seq_lens, page_tables, out_page_indices, 2, metadata)

    assert len(calls) == 1
    assert calls[0] == (scores, seq_lens, page_tables, out_page_indices, 2, metadata)
    torch.testing.assert_close(out_page_indices, torch.full((2, 2), 7, dtype=torch.int32), rtol=0, atol=0)

def test_topk_transform_512_v2_musa_uses_metadata_validated_path() -> None:
    scores = torch.tensor(
        [
            [0.1, 0.9, 0.3, 0.7, 0.2, 0.5],
            [0.6, 0.4, 0.8, 0.2, 0.1, 0.0],
            [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        ],
        dtype=torch.float32,
    )
    seq_lens = torch.tensor([6, 3, 5], dtype=torch.int32)
    page_tables = torch.tensor([[10, 11, 12], [20, 21, 22], [30, 31, 32]], dtype=torch.int32)
    metadata = torch.zeros((4, 4), dtype=torch.int32)
    out_v2 = torch.empty((3, 4), dtype=torch.int32)
    out_v1 = torch.empty((3, 4), dtype=torch.int32)

    MUSA_OPS.topk_transform_512_v2_musa(scores, seq_lens, page_tables, out_v2, 2, metadata)
    topk_transform_512_musa(scores, seq_lens, page_tables, out_v1, 2)

    torch.testing.assert_close(out_v2, out_v1)

def test_topk_transform_512_v2_musa_ignores_metadata_content_for_graph_safety() -> None:
    scores = torch.zeros((16, 8), dtype=torch.float32)
    seq_lens = torch.full((16,), 40000, dtype=torch.int32)
    page_tables = torch.zeros((16, 4), dtype=torch.int32)
    out = torch.empty((16, 4), dtype=torch.int32)
    metadata = torch.zeros((17, 4), dtype=torch.int32)
    metadata[0, 0] = 32768
    metadata[0, 1] = 15

    MUSA_OPS.topk_transform_512_v2_musa(scores, seq_lens, page_tables, out, 2, metadata)
    assert out.shape == (16, 4)

def test_plan_topk_v2_musa_fallback_avoids_cuda_jit(monkeypatch) -> None:
    deepseek_v4_module = _load_deepseek_v4_module_for_validator()
    seq_lens = torch.tensor([1] + [40000, 50000, 70000] * 5, dtype=torch.int32)

    def fake_is_musa_tensor(tensor: torch.Tensor) -> bool:
        return tensor is seq_lens

    def fail_jit_module():
        raise AssertionError("MUSA plan_topk_v2 must not load CUDA JIT")

    monkeypatch.setattr(deepseek_v4_module, "_is_musa_tensor", fake_is_musa_tensor)
    monkeypatch.setattr(deepseek_v4_module, "_jit_topk_v2_module", fail_jit_module)

    metadata = deepseek_v4_module.plan_topk_v2(seq_lens, static_threshold=32768)

    assert tuple(metadata.shape) == (17, 4)
    torch.testing.assert_close(metadata, torch.zeros_like(metadata))

def test_plan_topk_v2_musa_fallback_returns_zero_compatibility_plan(monkeypatch) -> None:
    deepseek_v4_module = _load_deepseek_v4_module_for_validator()
    seq_lens = torch.full((20,), 40000, dtype=torch.int32)

    def fake_is_musa_tensor(tensor: torch.Tensor) -> bool:
        return tensor is seq_lens

    monkeypatch.setattr(deepseek_v4_module, "_is_musa_tensor", fake_is_musa_tensor)

    metadata = deepseek_v4_module.plan_topk_v2(seq_lens, static_threshold=32768)

    assert tuple(metadata.shape) == (21, 4)
    torch.testing.assert_close(metadata, torch.zeros_like(metadata))

def test_get_paged_mqa_logits_metadata_musa_small_case() -> None:
    seq_lens = torch.tensor([1, 256, 300], dtype=torch.int32)
    got = get_paged_mqa_logits_metadata_musa(seq_lens, page_size=64, num_sm=2)
    expected = torch.tensor([[0, 0], [2, 0], [3, 0]], dtype=torch.int32)
    torch.testing.assert_close(got, expected)

def test_get_paged_mqa_logits_metadata_musa_balances_work_boundaries() -> None:
    seq_lens = torch.tensor([0, 1, 255, 256, 257, 511, 512, 769], dtype=torch.int32)

    got = get_paged_mqa_logits_metadata_musa(seq_lens, page_size=64, num_sm=5)

    work = torch.div(seq_lens + 255, 256, rounding_mode="floor")
    prefix_end = torch.cumsum(work, dim=0)
    total_work = int(work.sum().item())
    expected = []
    for i in range(6):
        target = i * (total_work // 5) + min(i, total_work % 5)
        q = int(torch.searchsorted(prefix_end, torch.tensor(target), right=True).item())
        if q >= seq_lens.numel():
            expected.append([seq_lens.numel(), 0])
        else:
            expected.append([q, target - int((prefix_end[q] - work[q]).item())])

    torch.testing.assert_close(got, torch.tensor(expected, dtype=torch.int32))

def test_get_paged_mqa_logits_metadata_musa_handles_empty_seq_lens() -> None:
    got = get_paged_mqa_logits_metadata_musa(torch.empty((0,), dtype=torch.int32), page_size=64, num_sm=3)

    torch.testing.assert_close(got, torch.zeros((4, 2), dtype=torch.int32))

def test_get_paged_mqa_logits_metadata_musa_rejects_unsupported_page_size() -> None:
    with pytest.raises(NotImplementedError, match="page_size=64"):
        get_paged_mqa_logits_metadata_musa(torch.tensor([64], dtype=torch.int32), page_size=32, num_sm=1)

def test_get_paged_mqa_logits_metadata_musa_invokes_tilelang_fast_path(monkeypatch) -> None:
    calls = []

    def fake_try_tensor_paged_mqa_logits_metadata_musa(
        seq_lens: torch.Tensor, page_size: int, num_sm: int
    ) -> torch.Tensor:
        calls.append((seq_lens, page_size, num_sm))
        return torch.full((num_sm + 1, 2), 5, dtype=torch.int32)

    monkeypatch.setattr(
        MUSA_OPS,
        "_try_tensor_paged_mqa_logits_metadata_musa",
        fake_try_tensor_paged_mqa_logits_metadata_musa,
    )

    seq_lens = torch.tensor([1, 256, 300], dtype=torch.int32)
    got = get_paged_mqa_logits_metadata_musa(seq_lens, page_size=64, num_sm=2)

    assert len(calls) == 1
    assert calls[0][1] == 64
    assert calls[0][2] == 2
    torch.testing.assert_close(got, torch.full((3, 2), 5, dtype=torch.int32), rtol=0, atol=0)

def test_get_paged_mqa_logits_metadata_musa_real_tensor_path_matches_reference_on_musa() -> None:
    if os.environ.get("SGLANG_RUN_REAL_TILELANG_MUSA_TEST") != "1":
        pytest.skip("set SGLANG_RUN_REAL_TILELANG_MUSA_TEST=1 to run real TileLang MUSA kernel validation")
    pytest.importorskip("tilelang")
    device = get_musa_device()
    seq_lens_cpu = torch.tensor([1, 256, 300, 1024], dtype=torch.int32)
    expected = get_paged_mqa_logits_metadata_musa(seq_lens_cpu, page_size=64, num_sm=3)

    got = MUSA_OPS._try_tensor_paged_mqa_logits_metadata_musa(
        seq_lens_cpu.to(device), page_size=64, num_sm=3
    )

    assert got is not None
    torch.testing.assert_close(got.cpu(), expected, rtol=0, atol=0)

def test_topk_transform_512_musa_rejects_non_power_of_two_page_size() -> None:
    scores = torch.tensor([[0.1, 0.9, 0.3, 0.7]], dtype=torch.float32)
    seq_lens = torch.tensor([4], dtype=torch.int32)
    page_tables = torch.tensor([[10, 11]], dtype=torch.int32)
    out_page_indices = torch.empty((1, 4), dtype=torch.int32)
    out_raw_indices = torch.empty((1, 4), dtype=torch.int32)

    with pytest.raises(ValueError, match="power-of-two page_size"):
        topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, 3, out_raw_indices)

def test_topk_transform_512_select_real_tilelang_rejects_bitset_overflow_on_musa(monkeypatch) -> None:
    if os.environ.get("SGLANG_RUN_REAL_TILELANG_MUSA_TEST") != "1":
        pytest.skip("set SGLANG_RUN_REAL_TILELANG_MUSA_TEST=1 to run real TileLang MUSA kernel validation")
    pytest.importorskip("tilelang")
    device = get_musa_device()
    monkeypatch.setattr(MUSA_OPS._musa_kernels, "SELECT_TOPK_BITSET_WORDS", 1)
    overflow_seq_len = MUSA_OPS._musa_kernels.SELECT_TOPK_BITSET_WORDS * 32 + 1
    scores = torch.zeros((1, overflow_seq_len), device=device, dtype=torch.float32)
    seq_lens = torch.tensor([overflow_seq_len], device=device, dtype=torch.int32)
    page_size = 1
    page_tables = torch.arange(overflow_seq_len, device=device, dtype=torch.int32).reshape(1, overflow_seq_len)
    out_page_indices = torch.empty((1, 8), device=device, dtype=torch.int32)
    out_raw_indices = torch.empty((1, 8), device=device, dtype=torch.int32)

    ok, reason = MUSA_OPS._try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
    )

    assert not ok
    assert reason is not None
    assert (
        "max_seq_len exceeds bitset capacity" in reason
        or "select launch failed" in reason
    )

@pytest.mark.parametrize(("seq_lens", "page_size", "expected_raw"), [
    ([0], 2, [[-1, -1, -1, -1]]),
    ([1], 2, [[0, -1, -1, -1]]),
    ([4], 2, [[0, 1, 2, 3]]),
    ([6, 3], 4, [[0, 1, 2, 3, 4, 5], [0, 1, 2, -1, -1, -1]]),
])
def test_topk_transform_512_musa_boundary_metadata_sizes(
    seq_lens: list[int],
    page_size: int,
    expected_raw: list[list[int]],
) -> None:
    batch = len(seq_lens)
    max_len = len(expected_raw[0])
    scores = torch.arange(batch * max_len, dtype=torch.float32).reshape(batch, max_len)
    page_tables = torch.arange(batch * 4, dtype=torch.int32).reshape(batch, 4) + 10
    out_page_indices = torch.empty((batch, max_len), dtype=torch.int32)
    out_raw_indices = torch.empty((batch, max_len), dtype=torch.int32)

    topk_transform_512_musa(scores, torch.tensor(seq_lens, dtype=torch.int32), page_tables, out_page_indices, page_size, out_raw_indices)

    torch.testing.assert_close(out_raw_indices, torch.tensor(expected_raw, dtype=torch.int32))
    assert torch.all(out_page_indices[out_raw_indices < 0] == -1)

@pytest.mark.parametrize("batch_size", [0, 1, 16, 257])
def test_topk_transform_512_v2_metadata_accepts_minimal_and_large_plans(batch_size: int) -> None:
    max_len = 1
    scores = torch.zeros((batch_size, max_len), dtype=torch.float32)
    seq_lens = torch.ones((batch_size,), dtype=torch.int32)
    page_tables = torch.zeros((batch_size, 1), dtype=torch.int32)
    out_page_indices = torch.empty((batch_size, max_len), dtype=torch.int32)
    metadata = torch.zeros((batch_size + 1, 4), dtype=torch.int32)
    if batch_size > 15:
        metadata[0, 0] = 32768

    MUSA_OPS.topk_transform_512_v2_musa(scores, seq_lens, page_tables, out_page_indices, 1, metadata)
