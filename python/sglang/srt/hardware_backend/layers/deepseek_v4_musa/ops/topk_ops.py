import importlib
import logging
import os
from typing import Literal, Optional, Union

import torch
import torch.nn.functional as F

from ..kernels import topk_kernels as _musa_kernels
from ..kernels.topk_kernels import (
    _tilelang_topk_transform_512_select_kernel,
    _tilelang_topk_transform_512_select_pc_kernel,
    _tilelang_topk_transform_512_sequential_kernel,
    _tilelang_topk_transform_512_small_n_kernel,
    _tilelang_topk_transform_512_mate_compat_kernel,
    _tilelang_topk_transform_512_nv_v2_aligned_kernel,
    _tilelang_topk_transform_512_nv_v2_cache2stage_stage1_kernel,
    _tilelang_topk_transform_512_nv_v2_cache2stage_stage2_kernel,
    _tilelang_topk_transform_512_streaming_refine_kernel,
    _tilelang_topk_transform_512_split_collect_kernel,
    _tilelang_topk_transform_512_split_histogram_kernel,
    _tilelang_topk_transform_512_split_radix_count_kernel,
    _tilelang_topk_transform_512_split_radix_gather_count_kernel,
    _tilelang_topk_transform_512_split_radix_gather_write_kernel,
    _tilelang_topk_transform_512_split_radix_prefix_kernel,
    _tilelang_topk_transform_512_split_radix_threshold_kernel,
    _tilelang_topk_transform_512_v2_large_candidate_count_kernel,
    _tilelang_topk_transform_512_v2_large_candidate_finalize_kernel,
    _tilelang_topk_transform_512_v2_large_candidate_gather_kernel,
    _tilelang_topk_transform_512_v2_large_candidate_init_kernel,
    _tilelang_topk_transform_512_v2_large_candidate_select_kernel,
    _tilelang_topk_transform_512_v2_large_candidate_threshold_kernel,
    _tilelang_topk_transform_512_v2_large_direct_finalize_kernel,
    _tilelang_topk_transform_512_v2_large_direct_init_kernel,
    _tilelang_topk_transform_512_v2_large_direct_scatter_kernel,
    _tilelang_topk_transform_512_split_sub_histogram_kernel,
    _tilelang_topk_transform_512_split_sub_threshold_kernel,
    _tilelang_topk_transform_512_split_threshold_kernel,
    _tilelang_topk_transform_512_two_phase_chunk_kernel,
    _tilelang_topk_transform_512_two_phase_merge_kernel,
)
from .ops_common import (
    _debug_musa_allow_torch_fallback,
    _debug_musa_torch_fallback,
    _has_musa_tensor,
    _musa_graph_capture_enabled,
)

_MATE_TOPK_TRANSFORM_512 = None

def _topk512_allow_nonexact() -> bool:
    return (
        os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT", "1") != "0"
        or os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_NV_COMPAT_TOPK512") == "1"
        or os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_COMPAT_TILELANG_TOPK512") == "1"
    )

def _get_mate_topk_transform_512():
    global _MATE_TOPK_TRANSFORM_512
    if _MATE_TOPK_TRANSFORM_512 is None:
        _MATE_TOPK_TRANSFORM_512 = importlib.import_module("mate").topk_transform_512
    return _MATE_TOPK_TRANSFORM_512

def _try_mate_topk_transform_512_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"mate guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "mate guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "mate guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "mate guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"mate guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "mate guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "mate guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "mate guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0] or out_page_indices.shape[1] != 512:
        return False, (
            "mate guard: expected output shape [batch, 512], "
            f"out={tuple(out_page_indices.shape)} batch={seq_lens.shape[0]}"
        )
    if page_tables.shape[1] * page_size < scores.shape[1]:
        return False, (
            "mate guard: page table capacity is smaller than max_seq_len, "
            f"num_pages={page_tables.shape[1]} page_size={page_size} max_seq_len={scores.shape[1]}"
        )
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or page_tables.stride(-1) != 1:
        return False, (
            "mate guard: expected scores/page_tables stride(-1)=1 and contiguous seq_lens, "
            f"got {scores.stride()}/{seq_lens.stride()}/{page_tables.stride()}"
        )
    if not out_page_indices.is_contiguous():
        return False, f"mate guard: expected contiguous out_page_indices, got stride {out_page_indices.stride()}"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"mate guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"
    if scores.shape[1] > out_page_indices.shape[1] and not _topk512_allow_nonexact():
        return False, (
            "mate guard: long-shape mate/NV-compatible topk is not exact on random stress inputs; "
            "set SGLANG_DEEPSEEK_V4_MUSA_TOPK512_ALLOW_NONEXACT=1 to enable or 0 to disable the non-exact fast path"
        )

    try:
        mate_topk = _get_mate_topk_transform_512()
        mate_topk(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)
    except Exception as exc:
        return False, f"mate launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_sequential_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"sequential guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "sequential guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "sequential guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "sequential guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"sequential guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "sequential guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "sequential guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "sequential guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0] or out_page_indices.shape[1] < scores.shape[1]:
        return False, (
            "sequential guard: output shape must match batch and cover max_seq_len, "
            f"out={tuple(out_page_indices.shape)} scores={tuple(scores.shape)}"
        )
    if not seq_lens.is_contiguous() or not page_tables.is_contiguous() or not out_page_indices.is_contiguous():
        return False, (
            "sequential guard: expected contiguous seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.stride()}/{page_tables.stride()}/{out_page_indices.stride()}"
        )
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"sequential guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"

    try:
        kernel = _tilelang_topk_transform_512_sequential_kernel(
            out_page_indices.shape[1], scores.shape[1], page_size, out_raw_indices is not None
        )
        if out_raw_indices is None:
            kernel(seq_lens, page_tables, out_page_indices)
        else:
            kernel(seq_lens, page_tables, out_page_indices, out_raw_indices)
    except Exception as exc:
        return False, f"sequential launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_small_n_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"small-n guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "small-n guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "small-n guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "small-n guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"small-n guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "small-n guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "small-n guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "small-n guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0]:
        return False, f"small-n guard: out batch {out_page_indices.shape[0]} != seq_lens batch {seq_lens.shape[0]}"
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or not page_tables.is_contiguous():
        return False, (
            "small-n guard: expected scores stride(-1)=1 and contiguous seq_lens/page_tables, "
            f"got {scores.stride()}/{seq_lens.stride()}/{page_tables.stride()}"
        )
    if not out_page_indices.is_contiguous():
        return False, f"small-n guard: expected contiguous out_page_indices, got stride {out_page_indices.stride()}"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"small-n guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"

    batch_size, max_seq_len = scores.shape
    topk = out_page_indices.shape[1]
    if max_seq_len > 256:
        return False, f"small-n guard: max_seq_len={max_seq_len} exceeds small-n limit"
    if topk > 32:
        return False, f"small-n guard: topk={topk} exceeds small-k limit"
    if page_tables.shape[1] * page_size < max_seq_len:
        return False, (
            "small-n guard: page table capacity is smaller than max_seq_len, "
            f"num_pages={page_tables.shape[1]} page_size={page_size} max_seq_len={max_seq_len}"
        )

    try:
        kernel = _tilelang_topk_transform_512_small_n_kernel(
            topk, max_seq_len, scores.stride(0), page_size, out_raw_indices is not None, threads=128
        )
        if out_raw_indices is None:
            kernel(scores, seq_lens, page_tables, out_page_indices)
        else:
            kernel(scores, seq_lens, page_tables, out_page_indices, out_raw_indices)
    except Exception as exc:
        return False, f"small-n launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_select_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
    *,
    kernel_factory=_tilelang_topk_transform_512_select_kernel,
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"select guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if scores.shape[1] <= out_page_indices.shape[1]:
        return False, f"select guard: max_seq_len={scores.shape[1]} must exceed topk={out_page_indices.shape[1]}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "select guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "select guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "select guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"select guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "select guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "select guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "select guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0]:
        return False, f"select guard: out batch {out_page_indices.shape[0]} != seq_lens batch {seq_lens.shape[0]}"
    if page_tables.shape[1] * page_size < scores.shape[1]:
        return False, (
            "select guard: page table capacity is smaller than max_seq_len, "
            f"num_pages={page_tables.shape[1]} page_size={page_size} max_seq_len={scores.shape[1]}"
        )
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or not page_tables.is_contiguous():
        return False, (
            "select guard: expected scores stride(-1)=1 and contiguous seq_lens/page_tables, "
            f"got {scores.stride()}/{seq_lens.stride()}/{page_tables.stride()}"
        )
    if not out_page_indices.is_contiguous():
        return False, f"select guard: expected contiguous out_page_indices, got stride {out_page_indices.stride()}"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"select guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"
    max_seq_len = scores.shape[1]
    bitset_capacity = int(_musa_kernels.SELECT_TOPK_BITSET_WORDS) * 32
    if max_seq_len > bitset_capacity:
        return False, (
            "select guard: max_seq_len exceeds bitset capacity, "
            f"max_seq_len={max_seq_len} capacity={bitset_capacity}"
        )
    try:
        topk = out_page_indices.shape[1]
        max_seq_len = scores.shape[1]
        if topk == 512 and max_seq_len >= 16384 and scores.shape[0] >= 2:
            threads = 512
        elif max_seq_len >= 512 and (topk <= 32 or topk == 512):
            threads = 256
        else:
            threads = 128
        kernel = kernel_factory(
            topk, max_seq_len, scores.stride(0), page_size, out_raw_indices is not None, threads=threads
        )
        if out_raw_indices is None:
            kernel(scores, seq_lens, page_tables, out_page_indices)
        else:
            kernel(scores, seq_lens, page_tables, out_page_indices, out_raw_indices)
    except Exception as exc:
        return False, f"select launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_select_pc_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    return _try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        kernel_factory=_tilelang_topk_transform_512_select_pc_kernel,
    )

def _try_tilelang_topk_transform_512_select_pc_v2_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    try:
        candidate_capacity = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_PC_V2_CANDIDATE_CAPACITY", "2048"))
        threads_override = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_PC_V2_THREADS")
        min_candidate_capacity = out_page_indices.shape[1] * 2
        if candidate_capacity < min_candidate_capacity:
            return False, (
                "select-pc-v2 guard: candidate capacity must cover higher-bin and threshold candidates, "
                f"capacity={candidate_capacity} min_capacity={min_candidate_capacity}"
            )
    except ValueError as exc:
        return False, f"select-pc-v2 guard: invalid env value: {exc}"

    def kernel_factory(
        topk: int,
        max_seq_len: int,
        score_stride: int,
        page_size: int,
        write_raw: bool,
        threads: int = 128,
    ):
        if threads_override is not None:
            threads = int(threads_override)
        return _tilelang_topk_transform_512_select_pc_kernel(
            topk,
            max_seq_len,
            score_stride,
            page_size,
            write_raw,
            threads=threads,
            candidate_capacity=candidate_capacity,
            direct_copy_refine=True,
        )

    return _try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        kernel_factory=kernel_factory,
    )

def _try_tilelang_topk_transform_512_select_warp_hist_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    try:
        candidate_capacity = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_WARP_HIST_CANDIDATE_CAPACITY", "2048"))
        threads_override = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SELECT_WARP_HIST_THREADS")
        min_candidate_capacity = out_page_indices.shape[1] * 2
        if candidate_capacity < min_candidate_capacity:
            return False, (
                "select-warp-hist guard: candidate capacity must cover higher-bin and threshold candidates, "
                f"capacity={candidate_capacity} min_capacity={min_candidate_capacity}"
            )
    except ValueError as exc:
        return False, f"select-warp-hist guard: invalid env value: {exc}"

    def kernel_factory(
        topk: int,
        max_seq_len: int,
        score_stride: int,
        page_size: int,
        write_raw: bool,
        threads: int = 128,
    ):
        if threads_override is not None:
            threads = int(threads_override)
        return _tilelang_topk_transform_512_select_pc_kernel(
            topk,
            max_seq_len,
            score_stride,
            page_size,
            write_raw,
            threads=threads,
            candidate_capacity=candidate_capacity,
            direct_copy_refine=False,
            warp_aggregated_hist=True,
        )

    return _try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        kernel_factory=kernel_factory,
    )

def _try_tilelang_topk_transform_512_single_hist12_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if out_raw_indices is not None:
        return False, "single-hist12 guard: raw indices are not implemented for this experimental path"
    try:
        candidate_capacity = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SINGLE_HIST12_CANDIDATE_CAPACITY", "2048"))
        threads_override = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SINGLE_HIST12_THREADS")
        min_candidate_capacity = out_page_indices.shape[1] * 2
        if candidate_capacity < min_candidate_capacity:
            return False, (
                "single-hist12 guard: candidate capacity must cover higher-bin and threshold candidates, "
                f"capacity={candidate_capacity} min_capacity={min_candidate_capacity}"
            )
        if candidate_capacity < scores.shape[1]:
            return False, (
                "single-hist12 guard: exact threshold-bin refine requires candidate capacity to cover max_seq_len, "
                f"capacity={candidate_capacity} max_seq_len={scores.shape[1]}"
            )
    except ValueError as exc:
        return False, f"single-hist12 guard: invalid env value: {exc}"

    def kernel_factory(
        topk: int,
        max_seq_len: int,
        score_stride: int,
        page_size: int,
        write_raw: bool,
        threads: int = 128,
    ):
        if threads_override is not None:
            threads = int(threads_override)
        return _tilelang_topk_transform_512_select_pc_kernel(
            topk,
            max_seq_len,
            score_stride,
            page_size,
            write_raw,
            threads=threads,
            candidate_capacity=candidate_capacity,
            direct_copy_refine=True,
            single_hist_bits=12,
        )

    return _try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        kernel_factory=kernel_factory,
    )

def _try_tilelang_topk_transform_512_streaming_refine_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ALLOW_UNSAFE_STREAMING_REFINE_TOPK512") != "1":
        return False, (
            "streaming-refine guard: disabled because bounded threshold ties can overflow; "
            "use streaming-refine-v2 for exact two-level refine"
        )
    if out_raw_indices is not None:
        return False, "streaming-refine guard: raw indices are not implemented for this experimental path"
    try:
        tie_capacity = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_TIE_CAPACITY", "1024"))
        threads_override = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_THREADS", "512"))
        if tie_capacity < out_page_indices.shape[1]:
            return False, (
                "streaming-refine guard: tie capacity must cover topk, "
                f"tie_capacity={tie_capacity} topk={out_page_indices.shape[1]}"
            )
    except ValueError as exc:
        return False, f"streaming-refine guard: invalid env value: {exc}"

    if out_page_indices.shape[1] != 512:
        return False, f"streaming-refine guard: expected topk=512, got {out_page_indices.shape[1]}"
    if threads_override not in (256, 512, 1024):
        return False, f"streaming-refine guard: expected threads in (256, 512, 1024), got {threads_override}"

    def kernel_factory(
        topk: int,
        max_seq_len: int,
        score_stride: int,
        page_size: int,
        write_raw: bool,
        threads: int = 128,
    ):
        return _tilelang_topk_transform_512_streaming_refine_kernel(
            topk,
            max_seq_len,
            score_stride,
            page_size,
            threads=threads_override,
            tie_capacity=tie_capacity,
        )

    return _try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        kernel_factory=kernel_factory,
    )

def _try_tilelang_topk_transform_512_streaming_refine_v2_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if out_raw_indices is not None:
        return False, "streaming-refine-v2 guard: raw indices are not implemented for this experimental path"
    try:
        candidate_capacity = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_V2_CANDIDATE_CAPACITY", "2048"))
        threads_override = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_STREAMING_REFINE_V2_THREADS", "512"))
        min_candidate_capacity = out_page_indices.shape[1] * 2
        if candidate_capacity < min_candidate_capacity:
            return False, (
                "streaming-refine-v2 guard: candidate capacity must cover higher-bin and threshold candidates, "
                f"capacity={candidate_capacity} min_capacity={min_candidate_capacity}"
            )
    except ValueError as exc:
        return False, f"streaming-refine-v2 guard: invalid env value: {exc}"

    if out_page_indices.shape[1] != 512:
        return False, f"streaming-refine-v2 guard: expected topk=512, got {out_page_indices.shape[1]}"
    if threads_override not in (256, 512, 1024):
        return False, f"streaming-refine-v2 guard: expected threads in (256, 512, 1024), got {threads_override}"

    def kernel_factory(
        topk: int,
        max_seq_len: int,
        score_stride: int,
        page_size: int,
        write_raw: bool,
        threads: int = 128,
    ):
        return _tilelang_topk_transform_512_select_pc_kernel(
            topk,
            max_seq_len,
            score_stride,
            page_size,
            write_raw,
            threads=threads_override,
            candidate_capacity=candidate_capacity,
            direct_copy_refine=True,
            single_hist_bits=12,
            half_coarse_hist=True,
        )

    return _try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        kernel_factory=kernel_factory,
    )

def _try_tilelang_topk_transform_512_mate_compat_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if out_page_indices.shape[1] != 512:
        return False, f"mate-compat guard: expected topk=512, got {out_page_indices.shape[1]}"
    if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_UNSAFE_TILELANG_MATE_COMPAT_TOPK512") != "1":
        return False, (
            "mate-compat guard: TileLang mate-compatible topk is disabled because its tie ordering "
            "and E2E behavior are not aligned with mate yet; set "
            "SGLANG_DEEPSEEK_V4_MUSA_ENABLE_UNSAFE_TILELANG_MATE_COMPAT_TOPK512=1 only for isolated experiments"
        )
    if out_raw_indices is not None and os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ALLOW_UNSAFE_TILELANG_MATE_COMPAT_RAW") != "1":
        return False, (
            "mate-compat guard: raw output is disabled because TileLang atomic tie ordering is not "
            "aligned with mate yet; set SGLANG_DEEPSEEK_V4_MUSA_ALLOW_UNSAFE_TILELANG_MATE_COMPAT_RAW=1 "
            "only for isolated experiments"
        )
    try:
        tie_capacity = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_MATE_COMPAT_TIE_CAPACITY", "8192"))
        threads_override = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_MATE_COMPAT_THREADS", "512"))
        if tie_capacity < out_page_indices.shape[1]:
            return False, (
                "mate-compat guard: tie capacity must cover topk, "
                f"tie_capacity={tie_capacity} topk={out_page_indices.shape[1]}"
            )
    except ValueError as exc:
        return False, f"mate-compat guard: invalid env value: {exc}"
    if threads_override not in (256, 512, 1024):
        return False, f"mate-compat guard: expected threads in (256, 512, 1024), got {threads_override}"

    def kernel_factory(
        topk: int,
        max_seq_len: int,
        score_stride: int,
        page_size: int,
        write_raw: bool,
        threads: int = 128,
    ):
        return _tilelang_topk_transform_512_mate_compat_kernel(
            topk,
            max_seq_len,
            score_stride,
            page_size,
            write_raw,
            threads=threads_override,
            tie_capacity=tie_capacity,
        )

    return _try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        kernel_factory=kernel_factory,
    )

def _try_tilelang_topk_transform_512_nv_v2_aligned_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if out_page_indices.shape[1] != 512:
        return False, f"nv-v2-aligned guard: expected topk=512, got {out_page_indices.shape[1]}"
    try:
        tie_capacity = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_NV_V2_ALIGNED_TIE_CAPACITY", "1024"))
        threads_override = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_NV_V2_ALIGNED_THREADS", "1024"))
        if tie_capacity < out_page_indices.shape[1]:
            return False, (
                "nv-v2-aligned guard: tie capacity must cover topk, "
                f"tie_capacity={tie_capacity} topk={out_page_indices.shape[1]}"
            )
    except ValueError as exc:
        return False, f"nv-v2-aligned guard: invalid env value: {exc}"
    if threads_override not in (512, 1024):
        return False, f"nv-v2-aligned guard: expected threads in (512, 1024), got {threads_override}"

    def kernel_factory(
        topk: int,
        max_seq_len: int,
        score_stride: int,
        page_size: int,
        write_raw: bool,
        threads: int = 128,
    ):
        return _tilelang_topk_transform_512_nv_v2_aligned_kernel(
            topk,
            max_seq_len,
            score_stride,
            page_size,
            write_raw,
            threads=threads_override,
            tie_capacity=tie_capacity,
        )

    return _try_tilelang_topk_transform_512_select_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
        kernel_factory=kernel_factory,
    )

def _try_tilelang_topk_transform_512_nv_v2_cache2stage_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if out_page_indices.shape[1] != 512:
        return False, f"nv-v2-cache2stage guard: expected topk=512, got {out_page_indices.shape[1]}"
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"nv-v2-cache2stage guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "nv-v2-cache2stage guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "nv-v2-cache2stage guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, "nv-v2-cache2stage guard: expected int32 seq_lens/page_tables/out_page_indices"
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"nv-v2-cache2stage guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if page_tables.shape[1] * page_size < scores.shape[1]:
        return False, "nv-v2-cache2stage guard: page table capacity is smaller than max_seq_len"
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or not page_tables.is_contiguous():
        return False, "nv-v2-cache2stage guard: expected scores stride(-1)=1 and contiguous metadata"
    if not out_page_indices.is_contiguous():
        return False, "nv-v2-cache2stage guard: expected contiguous out_page_indices"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, "nv-v2-cache2stage guard: expected contiguous out_raw_indices"

    try:
        tie_capacity = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_NV_V2_CACHE2STAGE_TIE_CAPACITY", "1024"))
        threads_override = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_NV_V2_CACHE2STAGE_THREADS", "1024"))
        if tie_capacity < out_page_indices.shape[1]:
            return False, (
                "nv-v2-cache2stage guard: tie capacity must cover topk, "
                f"tie_capacity={tie_capacity} topk={out_page_indices.shape[1]}"
            )
    except ValueError as exc:
        return False, f"nv-v2-cache2stage guard: invalid env value: {exc}"
    if threads_override not in (512, 1024):
        return False, f"nv-v2-cache2stage guard: expected threads in (512, 1024), got {threads_override}"

    try:
        batch_size, max_seq_len = scores.shape
        topk = out_page_indices.shape[1]
        counters = torch.empty((batch_size, 4), dtype=torch.int32, device=scores.device)
        above_indices = torch.empty((batch_size, topk), dtype=torch.int32, device=scores.device)
        tie_indices = torch.empty((batch_size, tie_capacity), dtype=torch.int32, device=scores.device)
        tie_scores = torch.empty((batch_size, tie_capacity), dtype=torch.float32, device=scores.device)
        stage1_kernel = _tilelang_topk_transform_512_nv_v2_cache2stage_stage1_kernel(
            topk,
            max_seq_len,
            scores.stride(0),
            tie_capacity=tie_capacity,
            threads=threads_override,
        )
        stage2_kernel = _tilelang_topk_transform_512_nv_v2_cache2stage_stage2_kernel(
            topk,
            page_size,
            out_raw_indices is not None,
            tie_capacity=tie_capacity,
            threads=threads_override,
        )
        stage1_kernel(scores, seq_lens, counters, above_indices, tie_indices, tie_scores)
        if out_raw_indices is None:
            stage2_kernel(seq_lens, page_tables, counters, above_indices, tie_indices, tie_scores, out_page_indices)
        else:
            stage2_kernel(
                seq_lens,
                page_tables,
                counters,
                above_indices,
                tie_indices,
                tie_scores,
                out_page_indices,
                out_raw_indices,
            )
    except Exception as exc:
        return False, f"nv-v2-cache2stage launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_v2_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if out_page_indices.shape[1] != 512:
        return False, f"topk-v2 guard: expected topk=512, got {out_page_indices.shape[1]}"
    if page_size != 64:
        return False, f"topk-v2 guard: expected page_size=64, got {page_size}"
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"topk-v2 guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"

    try:
        small_threshold = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_SMALL_THRESHOLD", "32768"))
        cluster_threshold = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_CLUSTER_THRESHOLD", "131072"))
        enable_small = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ENABLE_SMALL", "1") == "1"
        enable_medium = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ENABLE_MEDIUM", "1") == "1"
        enable_large = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ENABLE_LARGE", "1") == "1"
        allow_approx = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_ALLOW_NV_COMPAT_APPROX") == "1"
    except ValueError as exc:
        return False, f"topk-v2 guard: invalid env value: {exc}"

    max_seq_len = scores.shape[1]
    if max_seq_len <= out_page_indices.shape[1]:
        if not enable_small:
            return False, "topk-v2 guard: small path disabled"
        return _try_tilelang_topk_transform_512_sequential_musa(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )

    if max_seq_len <= small_threshold:
        if not enable_small:
            return False, "topk-v2 guard: small path disabled"
        exact_ok, exact_reason = _try_tilelang_topk_transform_512_split_radix_kth_musa(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )
        if exact_ok:
            return True, None
        return _try_tilelang_topk_transform_512_select_pc_musa(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )

    if max_seq_len <= cluster_threshold:
        if not enable_medium:
            return False, "topk-v2 guard: medium path disabled"
        medium_ok, _ = _try_tilelang_topk_transform_512_streaming_refine_v2_musa(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )
        if medium_ok:
            return True, None
        return _try_tilelang_topk_transform_512_select_pc_musa(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )

    if not enable_large:
        return False, "topk-v2 guard: large path disabled"
    if allow_approx:
        approx_backend = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_APPROX_BACKEND", "mate_compat")
        if approx_backend == "nv_v2_aligned":
            return _try_tilelang_topk_transform_512_nv_v2_aligned_musa(
                scores,
                seq_lens,
                page_tables,
                out_page_indices,
                page_size,
                out_raw_indices,
            )
        if approx_backend == "nv_v2_cache2stage":
            return _try_tilelang_topk_transform_512_nv_v2_cache2stage_musa(
                scores,
                seq_lens,
                page_tables,
                out_page_indices,
                page_size,
                out_raw_indices,
            )
        if approx_backend != "mate_compat":
            return False, f"topk-v2 guard: unsupported approximate backend {approx_backend!r}"
        return _try_tilelang_topk_transform_512_mate_compat_musa(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )
    exact_backend = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_EXACT_BACKEND", "v2_large")
    if exact_backend in ("v2_large", "v2_large_candidate"):
        v2_large_ok, v2_large_reason = _try_tilelang_topk_transform_512_v2_large_exact_musa(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
            prefer_candidate_refine=exact_backend == "v2_large_candidate",
        )
        if v2_large_ok:
            return True, None
        large_ok, large_reason = _try_tilelang_topk_transform_512_split_radix_kth_musa(
            scores,
            seq_lens,
            page_tables,
            out_page_indices,
            page_size,
            out_raw_indices,
        )
        if large_ok:
            return True, None
        return False, f"topk-v2 large exact path failed: {exact_backend}={v2_large_reason}; split_radix={large_reason}"
    if exact_backend == "split_hist":
        return False, "topk-v2 guard: split_hist backend is retired for v2 large exact; use v2_large, v2_large_candidate, or split_radix"
    if exact_backend != "split_radix":
        return False, f"topk-v2 guard: unsupported exact backend {exact_backend!r}"
    large_ok, large_reason = _try_tilelang_topk_transform_512_split_radix_kth_musa(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        page_size,
        out_raw_indices,
    )
    if large_ok:
        return True, None
    return False, f"topk-v2 large exact path failed: {large_reason}"

def _try_tilelang_topk_transform_512_v2_large_exact_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
    *,
    prefer_candidate_refine: bool = False,
    allow_candidate_refine: bool = True,
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"v2-large-exact guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "v2-large-exact guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "v2-large-exact guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "v2-large-exact guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"v2-large-exact guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "v2-large-exact guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "v2-large-exact guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "v2-large-exact guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0]:
        return False, f"v2-large-exact guard: out batch {out_page_indices.shape[0]} != seq_lens batch {seq_lens.shape[0]}"
    if page_tables.shape[1] * page_size < scores.shape[1]:
        return False, (
            "v2-large-exact guard: page table capacity is smaller than max_seq_len, "
            f"num_pages={page_tables.shape[1]} page_size={page_size} max_seq_len={scores.shape[1]}"
        )
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or not page_tables.is_contiguous():
        return False, (
            "v2-large-exact guard: expected scores stride(-1)=1 and contiguous seq_lens/page_tables, "
            f"got {scores.stride()}/{seq_lens.stride()}/{page_tables.stride()}"
        )
    if not out_page_indices.is_contiguous():
        return False, f"v2-large-exact guard: expected contiguous out_page_indices, got stride {out_page_indices.stride()}"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"v2-large-exact guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"

    batch_size, max_seq_len = scores.shape
    topk = out_page_indices.shape[1]
    if topk != 512:
        return False, f"v2-large-exact guard: unsupported topk={topk}"
    if page_size != 64:
        return False, f"v2-large-exact guard: unsupported page_size={page_size}"
    if max_seq_len < 16384:
        return False, f"v2-large-exact guard: max_seq_len={max_seq_len} is below long-shape threshold"
    if batch_size > 32:
        return False, f"v2-large-exact guard: batch_size={batch_size} exceeds experimental limit"

    try:
        chunk_size = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CHUNK_SIZE", "22528"))
        count_threads = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_COUNT_THREADS", "512"))
        write_threads = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_WRITE_THREADS", "1024"))
        if chunk_size <= 0:
            return False, f"v2-large-exact guard: invalid chunk_size={chunk_size}"
        if count_threads not in (128, 256, 512, 1024):
            return False, f"v2-large-exact guard: invalid count_threads={count_threads}"
        if write_threads not in (128, 256, 512, 1024):
            return False, f"v2-large-exact guard: invalid write_threads={write_threads}"
        num_chunks = (max_seq_len + chunk_size - 1) // chunk_size
        counts = torch.empty((batch_size, num_chunks, 256), dtype=torch.int32, device=scores.device)
        desired_digits = torch.empty((batch_size, 4), dtype=torch.int32, device=scores.device)
        k_to_find = torch.empty((batch_size,), dtype=torch.int32, device=scores.device)
        greater_counts = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=scores.device)
        equal_counts = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=scores.device)
        greater_offsets = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=scores.device)
        equal_offsets = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=scores.device)
        gather_meta = torch.empty((batch_size, 4), dtype=torch.int32, device=scores.device)
        use_direct_gather = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_DIRECT_GATHER") == "1"
        use_candidate_refine = (
            allow_candidate_refine
            and (
                prefer_candidate_refine
                or os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_REFINE") == "1"
            )
        )

        if use_candidate_refine:
            candidate_fast_clip = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_FAST_CLIP") == "1"
            candidate_capacity = int(
                os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_CAPACITY", "2048")
            )
            candidate_prefix_bytes = int(
                os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK_V2_LARGE_CANDIDATE_PREFIX_BYTES", "2")
            )
            if candidate_capacity < topk:
                return False, f"v2-large-candidate guard: candidate_capacity={candidate_capacity} < topk={topk}"
            if candidate_prefix_bytes not in (1, 2):
                return False, f"v2-large-candidate guard: invalid candidate_prefix_bytes={candidate_prefix_bytes}"
            candidate_page_indices = out_page_indices
            candidate_raw_indices = out_raw_indices
            if not candidate_fast_clip:
                exact_ok, exact_reason = _try_tilelang_topk_transform_512_v2_large_exact_musa(
                    scores,
                    seq_lens,
                    page_tables,
                    out_page_indices,
                    page_size,
                    out_raw_indices,
                    prefer_candidate_refine=False,
                    allow_candidate_refine=False,
                )
                if not exact_ok:
                    return False, f"v2-large-candidate guard: preserve fallback failed: {exact_reason}"
                candidate_page_indices = torch.empty_like(out_page_indices)
                if out_raw_indices is not None:
                    candidate_raw_indices = torch.empty_like(out_raw_indices)
            counters = torch.empty((batch_size, 3), dtype=torch.int32, device=scores.device)
            candidate_counts = torch.empty((batch_size, 256), dtype=torch.int32, device=scores.device)
            greater_candidates = torch.empty((batch_size, topk), dtype=torch.int32, device=scores.device)
            equal_candidates = torch.empty((batch_size, candidate_capacity), dtype=torch.int32, device=scores.device)
            init_kernel = _tilelang_topk_transform_512_v2_large_candidate_init_kernel(
                topk,
                candidate_capacity,
                out_raw_indices is not None,
                threads=256,
            )
            gather_kernel = _tilelang_topk_transform_512_v2_large_candidate_gather_kernel(
                topk,
                max_seq_len,
                scores.stride(0),
                candidate_capacity,
                prefix_bytes=candidate_prefix_bytes,
                chunk_size=chunk_size,
                threads=count_threads,
            )
            for current_bit in (24, 16) if candidate_prefix_bytes == 2 else (24,):
                count_kernel = _tilelang_topk_transform_512_split_radix_count_kernel(
                    max_seq_len,
                    scores.stride(0),
                    current_bit,
                    chunk_size=chunk_size,
                    threads=count_threads,
                    name_prefix="v2_large_candidate",
                )
                threshold_kernel = _tilelang_topk_transform_512_split_radix_threshold_kernel(
                    topk,
                    num_chunks,
                    current_bit,
                    threads=256,
                    name_prefix="v2_large_candidate",
                )
                count_kernel(scores, seq_lens, desired_digits, counts)
                threshold_kernel(counts, seq_lens, desired_digits, k_to_find)
            if candidate_raw_indices is None:
                init_kernel(counters, candidate_counts, greater_candidates, equal_candidates, candidate_page_indices)
            else:
                init_kernel(
                    counters,
                    candidate_counts,
                    greater_candidates,
                    equal_candidates,
                    candidate_page_indices,
                    candidate_raw_indices,
                )
            gather_kernel(scores, seq_lens, desired_digits, counters, greater_candidates, equal_candidates)
            for current_bit in (8, 0) if candidate_prefix_bytes == 2 else (16, 8, 0):
                candidate_count_kernel = _tilelang_topk_transform_512_v2_large_candidate_count_kernel(
                    max_seq_len,
                    scores.stride(0),
                    current_bit,
                    candidate_capacity,
                    threads=count_threads,
                )
                candidate_threshold_kernel = _tilelang_topk_transform_512_v2_large_candidate_threshold_kernel(
                    topk,
                    current_bit,
                    threads=256,
                )
                candidate_count_kernel(scores, desired_digits, counters, equal_candidates, candidate_counts)
                candidate_threshold_kernel(candidate_counts, desired_digits, k_to_find)
            finalize_kernel = _tilelang_topk_transform_512_v2_large_candidate_finalize_kernel(
                topk,
                max_seq_len,
                scores.stride(0),
                page_size,
                candidate_capacity,
                out_raw_indices is not None,
                threads=write_threads,
            )
            if candidate_raw_indices is None:
                finalize_kernel(
                    scores,
                    seq_lens,
                    page_tables,
                    desired_digits,
                    counters,
                    greater_candidates,
                    equal_candidates,
                    candidate_page_indices,
                )
            else:
                finalize_kernel(
                    scores,
                    seq_lens,
                    page_tables,
                    desired_digits,
                    counters,
                    greater_candidates,
                    equal_candidates,
                    candidate_page_indices,
                    candidate_raw_indices,
                )
            if not candidate_fast_clip:
                select_kernel = _tilelang_topk_transform_512_v2_large_candidate_select_kernel(
                    topk,
                    out_raw_indices is not None,
                    threads=256,
                )
                if out_raw_indices is None:
                    select_kernel(counters, candidate_page_indices, out_page_indices)
                else:
                    select_kernel(counters, candidate_page_indices, candidate_raw_indices, out_page_indices, out_raw_indices)
            return True, None

        for current_bit in (24, 16, 8, 0):
            count_kernel = _tilelang_topk_transform_512_split_radix_count_kernel(
                max_seq_len,
                scores.stride(0),
                current_bit,
                chunk_size=chunk_size,
                threads=count_threads,
                name_prefix="v2_large",
            )
            threshold_kernel = _tilelang_topk_transform_512_split_radix_threshold_kernel(
                topk,
                num_chunks,
                current_bit,
                threads=256,
                name_prefix="v2_large",
            )
            count_kernel(scores, seq_lens, desired_digits, counts)
            threshold_kernel(counts, seq_lens, desired_digits, k_to_find)

        if use_direct_gather:
            counters = torch.empty((batch_size, 2), dtype=torch.int32, device=scores.device)
            greater_candidates = torch.empty((batch_size, topk), dtype=torch.int32, device=scores.device)
            equal_candidates = torch.empty((batch_size, topk), dtype=torch.int32, device=scores.device)
            init_kernel = _tilelang_topk_transform_512_v2_large_direct_init_kernel(
                topk,
                out_raw_indices is not None,
                threads=256,
            )
            scatter_kernel = _tilelang_topk_transform_512_v2_large_direct_scatter_kernel(
                topk,
                max_seq_len,
                scores.stride(0),
                chunk_size=chunk_size,
                threads=count_threads,
            )
            finalize_kernel = _tilelang_topk_transform_512_v2_large_direct_finalize_kernel(
                topk,
                page_size,
                out_raw_indices is not None,
                threads=256,
            )
            if out_raw_indices is None:
                init_kernel(counters, greater_candidates, equal_candidates, out_page_indices)
                scatter_kernel(scores, seq_lens, desired_digits, counters, greater_candidates, equal_candidates)
                finalize_kernel(seq_lens, page_tables, counters, greater_candidates, equal_candidates, out_page_indices)
            else:
                init_kernel(counters, greater_candidates, equal_candidates, out_page_indices, out_raw_indices)
                scatter_kernel(scores, seq_lens, desired_digits, counters, greater_candidates, equal_candidates)
                finalize_kernel(
                    seq_lens,
                    page_tables,
                    counters,
                    greater_candidates,
                    equal_candidates,
                    out_page_indices,
                    out_raw_indices,
                )
            return True, None

        gather_count_kernel = _tilelang_topk_transform_512_split_radix_gather_count_kernel(
            max_seq_len,
            scores.stride(0),
            chunk_size=chunk_size,
            threads=count_threads,
            name_prefix="v2_large",
        )
        prefix_kernel = _tilelang_topk_transform_512_split_radix_prefix_kernel(
            topk,
            num_chunks,
            out_raw_indices is not None,
            threads=256,
            name_prefix="v2_large",
        )
        gather_write_kernel = _tilelang_topk_transform_512_split_radix_gather_write_kernel(
            topk,
            max_seq_len,
            scores.stride(0),
            page_size,
            out_raw_indices is not None,
            chunk_size=chunk_size,
            threads=write_threads,
            name_prefix="v2_large",
        )
        gather_count_kernel(scores, seq_lens, desired_digits, greater_counts, equal_counts)
        if out_raw_indices is None:
            prefix_kernel(seq_lens, greater_counts, equal_counts, greater_offsets, equal_offsets, gather_meta, out_page_indices)
            gather_write_kernel(
                scores,
                seq_lens,
                page_tables,
                desired_digits,
                greater_offsets,
                equal_offsets,
                gather_meta,
                out_page_indices,
            )
        else:
            prefix_kernel(
                seq_lens,
                greater_counts,
                equal_counts,
                greater_offsets,
                equal_offsets,
                gather_meta,
                out_page_indices,
                out_raw_indices,
            )
            gather_write_kernel(
                scores,
                seq_lens,
                page_tables,
                desired_digits,
                greater_offsets,
                equal_offsets,
                gather_meta,
                out_page_indices,
                out_raw_indices,
            )
    except Exception as exc:
        return False, f"v2-large-exact launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_split_hist_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"split-hist guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "split-hist guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "split-hist guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "split-hist guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"split-hist guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "split-hist guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "split-hist guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "split-hist guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0]:
        return False, f"split-hist guard: out batch {out_page_indices.shape[0]} != seq_lens batch {seq_lens.shape[0]}"
    if page_tables.shape[1] * page_size < scores.shape[1]:
        return False, (
            "split-hist guard: page table capacity is smaller than max_seq_len, "
            f"num_pages={page_tables.shape[1]} page_size={page_size} max_seq_len={scores.shape[1]}"
        )
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or not page_tables.is_contiguous():
        return False, (
            "split-hist guard: expected scores stride(-1)=1 and contiguous seq_lens/page_tables, "
            f"got {scores.stride()}/{seq_lens.stride()}/{page_tables.stride()}"
        )
    if not out_page_indices.is_contiguous():
        return False, f"split-hist guard: expected contiguous out_page_indices, got stride {out_page_indices.stride()}"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"split-hist guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"

    batch_size, max_seq_len = scores.shape
    topk = out_page_indices.shape[1]
    if topk != 512:
        return False, f"split-hist guard: unsupported topk={topk}"
    if page_size != 64:
        return False, f"split-hist guard: unsupported page_size={page_size}"
    if max_seq_len < 16384:
        return False, f"split-hist guard: max_seq_len={max_seq_len} is below long-shape threshold"
    if batch_size > 32:
        return False, f"split-hist guard: batch_size={batch_size} exceeds experimental limit"

    try:
        radix = 1024
        chunk_size = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SPLIT_HIST_CHUNK_SIZE", "2048"))
        if chunk_size <= 0:
            return False, f"split-hist guard: invalid chunk_size={chunk_size}"
        num_chunks = (max_seq_len + chunk_size - 1) // chunk_size
        histograms = torch.empty((batch_size, num_chunks, radix), dtype=torch.int32, device=scores.device)
        threshold_meta = torch.empty((batch_size, 8), dtype=torch.int32, device=scores.device)
        hist_kernel = _tilelang_topk_transform_512_split_histogram_kernel(
            max_seq_len, scores.stride(0), chunk_size=chunk_size, radix=radix, threads=256
        )
        threshold_kernel = _tilelang_topk_transform_512_split_threshold_kernel(
            topk, num_chunks, radix=radix, threads=256
        )
        sub_hist_kernel = _tilelang_topk_transform_512_split_sub_histogram_kernel(
            max_seq_len, scores.stride(0), chunk_size=chunk_size, radix=radix, threads=256
        )
        sub_threshold_kernel = _tilelang_topk_transform_512_split_sub_threshold_kernel(
            num_chunks, radix=radix, threads=256
        )
        collect_kernel = _tilelang_topk_transform_512_split_collect_kernel(
            topk,
            max_seq_len,
            scores.stride(0),
            page_size,
            out_raw_indices is not None,
            candidate_capacity=1024,
            radix=radix,
            threads=512,
        )
        hist_kernel(scores, seq_lens, histograms)
        threshold_kernel(histograms, seq_lens, threshold_meta)
        sub_hist_kernel(scores, seq_lens, threshold_meta, histograms)
        sub_threshold_kernel(histograms, threshold_meta)
        if out_raw_indices is None:
            collect_kernel(scores, seq_lens, page_tables, threshold_meta, out_page_indices)
        else:
            collect_kernel(scores, seq_lens, page_tables, threshold_meta, out_page_indices, out_raw_indices)
    except Exception as exc:
        return False, f"split-hist launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_split_radix_kth_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"split-radix-kth guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "split-radix-kth guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "split-radix-kth guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "split-radix-kth guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"split-radix-kth guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "split-radix-kth guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "split-radix-kth guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "split-radix-kth guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0]:
        return False, f"split-radix-kth guard: out batch {out_page_indices.shape[0]} != seq_lens batch {seq_lens.shape[0]}"
    if page_tables.shape[1] * page_size < scores.shape[1]:
        return False, (
            "split-radix-kth guard: page table capacity is smaller than max_seq_len, "
            f"num_pages={page_tables.shape[1]} page_size={page_size} max_seq_len={scores.shape[1]}"
        )
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or not page_tables.is_contiguous():
        return False, (
            "split-radix-kth guard: expected scores stride(-1)=1 and contiguous seq_lens/page_tables, "
            f"got {scores.stride()}/{seq_lens.stride()}/{page_tables.stride()}"
        )
    if not out_page_indices.is_contiguous():
        return False, f"split-radix-kth guard: expected contiguous out_page_indices, got stride {out_page_indices.stride()}"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"split-radix-kth guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"

    batch_size, max_seq_len = scores.shape
    topk = out_page_indices.shape[1]
    if topk != 512:
        return False, f"split-radix-kth guard: unsupported topk={topk}"
    if page_size != 64:
        return False, f"split-radix-kth guard: unsupported page_size={page_size}"
    if max_seq_len < 16384:
        return False, f"split-radix-kth guard: max_seq_len={max_seq_len} is below long-shape threshold"
    if batch_size > 32:
        return False, f"split-radix-kth guard: batch_size={batch_size} exceeds experimental limit"

    try:
        chunk_size = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SPLIT_RADIX_KTH_CHUNK_SIZE", "2048"))
        count_threads = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SPLIT_RADIX_KTH_COUNT_THREADS", "256"))
        write_threads = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_SPLIT_RADIX_KTH_WRITE_THREADS", "256"))
        if chunk_size <= 0:
            return False, f"split-radix-kth guard: invalid chunk_size={chunk_size}"
        if count_threads not in (128, 256, 512):
            return False, f"split-radix-kth guard: invalid count_threads={count_threads}"
        if write_threads not in (128, 256, 512, 1024):
            return False, f"split-radix-kth guard: invalid write_threads={write_threads}"
        num_chunks = (max_seq_len + chunk_size - 1) // chunk_size
        counts = torch.empty((batch_size, num_chunks, 256), dtype=torch.int32, device=scores.device)
        desired_digits = torch.empty((batch_size, 4), dtype=torch.int32, device=scores.device)
        k_to_find = torch.empty((batch_size,), dtype=torch.int32, device=scores.device)
        greater_counts = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=scores.device)
        equal_counts = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=scores.device)
        greater_offsets = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=scores.device)
        equal_offsets = torch.empty((batch_size, num_chunks), dtype=torch.int32, device=scores.device)
        gather_meta = torch.empty((batch_size, 4), dtype=torch.int32, device=scores.device)

        for current_bit in (24, 16, 8, 0):
            count_kernel = _tilelang_topk_transform_512_split_radix_count_kernel(
                max_seq_len,
                scores.stride(0),
                current_bit,
                chunk_size=chunk_size,
                threads=count_threads,
            )
            threshold_kernel = _tilelang_topk_transform_512_split_radix_threshold_kernel(
                topk,
                num_chunks,
                current_bit,
                threads=256,
            )
            count_kernel(scores, seq_lens, desired_digits, counts)
            threshold_kernel(counts, seq_lens, desired_digits, k_to_find)

        gather_count_kernel = _tilelang_topk_transform_512_split_radix_gather_count_kernel(
            max_seq_len,
            scores.stride(0),
            chunk_size=chunk_size,
            threads=count_threads,
        )
        prefix_kernel = _tilelang_topk_transform_512_split_radix_prefix_kernel(
            topk,
            num_chunks,
            out_raw_indices is not None,
            threads=256,
        )
        gather_write_kernel = _tilelang_topk_transform_512_split_radix_gather_write_kernel(
            topk,
            max_seq_len,
            scores.stride(0),
            page_size,
            out_raw_indices is not None,
            chunk_size=chunk_size,
            threads=write_threads,
        )
        gather_count_kernel(scores, seq_lens, desired_digits, greater_counts, equal_counts)
        if out_raw_indices is None:
            prefix_kernel(seq_lens, greater_counts, equal_counts, greater_offsets, equal_offsets, gather_meta, out_page_indices)
            gather_write_kernel(
                scores,
                seq_lens,
                page_tables,
                desired_digits,
                greater_offsets,
                equal_offsets,
                gather_meta,
                out_page_indices,
            )
        else:
            prefix_kernel(
                seq_lens,
                greater_counts,
                equal_counts,
                greater_offsets,
                equal_offsets,
                gather_meta,
                out_page_indices,
                out_raw_indices,
            )
            gather_write_kernel(
                scores,
                seq_lens,
                page_tables,
                desired_digits,
                greater_offsets,
                equal_offsets,
                gather_meta,
                out_page_indices,
                out_raw_indices,
            )
    except Exception as exc:
        return False, f"split-radix-kth launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_two_phase_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"two-phase guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "two-phase guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "two-phase guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "two-phase guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"two-phase guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "two-phase guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "two-phase guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "two-phase guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0]:
        return False, f"two-phase guard: out batch {out_page_indices.shape[0]} != seq_lens batch {seq_lens.shape[0]}"
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or not page_tables.is_contiguous():
        return False, (
            "two-phase guard: expected scores stride(-1)=1 and contiguous seq_lens/page_tables, "
            f"got {scores.stride()}/{seq_lens.stride()}/{page_tables.stride()}"
        )
    if not out_page_indices.is_contiguous():
        return False, f"two-phase guard: expected contiguous out_page_indices, got stride {out_page_indices.stride()}"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"two-phase guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"

    batch_size, max_seq_len = scores.shape
    topk = out_page_indices.shape[1]
    if max_seq_len < 1024:
        return False, f"two-phase guard: max_seq_len={max_seq_len} is below large-shape threshold"
    if topk not in (32, 64):
        return False, f"two-phase guard: unsupported topk={topk}"
    if page_tables.shape[1] * page_size < max_seq_len:
        return False, (
            "two-phase guard: page table capacity is smaller than max_seq_len, "
            f"num_pages={page_tables.shape[1]} page_size={page_size} max_seq_len={max_seq_len}"
        )

    try:
        chunk_size = 128
        num_chunks = (max_seq_len + chunk_size - 1) // chunk_size
        candidate_scores = torch.empty((batch_size, num_chunks, topk), dtype=torch.float32, device=scores.device)
        candidate_indices = torch.empty((batch_size, num_chunks, topk), dtype=torch.int32, device=scores.device)
        chunk_kernel = _tilelang_topk_transform_512_two_phase_chunk_kernel(
            topk, max_seq_len, scores.stride(0), chunk_size=chunk_size, threads=128
        )
        merge_kernel = _tilelang_topk_transform_512_two_phase_merge_kernel(
            topk, num_chunks, page_size, out_raw_indices is not None, threads=128
        )
        chunk_kernel(scores, seq_lens, candidate_scores, candidate_indices)
        if out_raw_indices is None:
            merge_kernel(candidate_scores, candidate_indices, seq_lens, page_tables, out_page_indices)
        else:
            merge_kernel(candidate_scores, candidate_indices, seq_lens, page_tables, out_page_indices, out_raw_indices)
    except Exception as exc:
        return False, f"two-phase launch failed: {exc}"
    return True, None

def _try_tilelang_topk_transform_512_chunk_merge_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor],
) -> tuple[bool, str | None]:
    if scores.device.type != "musa" or scores.dtype != torch.float32 or scores.dim() != 2:
        return False, f"chunk-merge guard: scores device={scores.device} dtype={scores.dtype} dim={scores.dim()}"
    if seq_lens.device != scores.device or page_tables.device != scores.device or out_page_indices.device != scores.device:
        return False, "chunk-merge guard: metadata devices must match scores device"
    if out_raw_indices is not None and out_raw_indices.device != scores.device:
        return False, "chunk-merge guard: out_raw_indices device must match scores device"
    if seq_lens.dtype != torch.int32 or page_tables.dtype != torch.int32 or out_page_indices.dtype != torch.int32:
        return False, (
            "chunk-merge guard: expected int32 seq_lens/page_tables/out_page_indices, "
            f"got {seq_lens.dtype}/{page_tables.dtype}/{out_page_indices.dtype}"
        )
    if out_raw_indices is not None and out_raw_indices.dtype != torch.int32:
        return False, f"chunk-merge guard: expected int32 out_raw_indices, got {out_raw_indices.dtype}"
    if seq_lens.dim() != 1 or page_tables.dim() != 2 or out_page_indices.dim() != 2:
        return False, (
            "chunk-merge guard: expected dims seq_lens=1/page_tables=2/out_page_indices=2, "
            f"got {seq_lens.dim()}/{page_tables.dim()}/{out_page_indices.dim()}"
        )
    if out_raw_indices is not None and out_raw_indices.shape != out_page_indices.shape:
        return False, (
            "chunk-merge guard: out_raw_indices shape must match out_page_indices shape, "
            f"got {tuple(out_raw_indices.shape)} vs {tuple(out_page_indices.shape)}"
        )
    if scores.shape[0] != seq_lens.shape[0] or page_tables.shape[0] != seq_lens.shape[0]:
        return False, (
            "chunk-merge guard: batch mismatch, "
            f"scores={tuple(scores.shape)} seq_lens={tuple(seq_lens.shape)} page_tables={tuple(page_tables.shape)}"
        )
    if out_page_indices.shape[0] != seq_lens.shape[0]:
        return False, f"chunk-merge guard: out batch {out_page_indices.shape[0]} != seq_lens batch {seq_lens.shape[0]}"
    if scores.stride(-1) != 1 or not seq_lens.is_contiguous() or not page_tables.is_contiguous():
        return False, (
            "chunk-merge guard: expected scores stride(-1)=1 and contiguous seq_lens/page_tables, "
            f"got {scores.stride()}/{seq_lens.stride()}/{page_tables.stride()}"
        )
    if not out_page_indices.is_contiguous():
        return False, f"chunk-merge guard: expected contiguous out_page_indices, got stride {out_page_indices.stride()}"
    if out_raw_indices is not None and not out_raw_indices.is_contiguous():
        return False, f"chunk-merge guard: expected contiguous out_raw_indices, got stride {out_raw_indices.stride()}"

    batch_size, max_seq_len = scores.shape
    topk = out_page_indices.shape[1]
    if topk != 512:
        return False, f"chunk-merge guard: unsupported topk={topk}"
    if page_size != 64:
        return False, f"chunk-merge guard: unsupported page_size={page_size}"
    if max_seq_len < 16384:
        return False, f"chunk-merge guard: max_seq_len={max_seq_len} is below long-shape threshold"
    if batch_size > 32:
        return False, f"chunk-merge guard: batch_size={batch_size} exceeds experimental limit"
    if page_tables.shape[1] * page_size < max_seq_len:
        return False, (
            "chunk-merge guard: page table capacity is smaller than max_seq_len, "
            f"num_pages={page_tables.shape[1]} page_size={page_size} max_seq_len={max_seq_len}"
        )

    try:
        chunk_size = int(os.getenv("SGLANG_DEEPSEEK_V4_MUSA_CHUNK_MERGE_TOPK512_CHUNK_SIZE", "8192"))
        if chunk_size < topk:
            return False, f"chunk-merge guard: chunk_size={chunk_size} must be >= topk={topk}"
        num_chunks = (max_seq_len + chunk_size - 1) // chunk_size
        candidate_scores = torch.empty((batch_size, num_chunks, topk), dtype=torch.float32, device=scores.device)
        candidate_indices = torch.empty((batch_size, num_chunks, topk), dtype=torch.int32, device=scores.device)
        chunk_kernel = _tilelang_topk_transform_512_two_phase_chunk_kernel(
            topk, max_seq_len, scores.stride(0), chunk_size=chunk_size, threads=128
        )
        merge_kernel = _tilelang_topk_transform_512_two_phase_merge_kernel(
            topk, num_chunks, page_size, out_raw_indices is not None, threads=128
        )
        chunk_kernel(scores, seq_lens, candidate_scores, candidate_indices)
        if out_raw_indices is None:
            merge_kernel(candidate_scores, candidate_indices, seq_lens, page_tables, out_page_indices)
        else:
            merge_kernel(candidate_scores, candidate_indices, seq_lens, page_tables, out_page_indices, out_raw_indices)
    except Exception as exc:
        return False, f"chunk-merge launch failed: {exc}"
    return True, None

def _torch_topk_transform_512_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    topk = out_page_indices.shape[1]
    batch_size, max_seq_len = scores.shape
    page_bits = (page_size - 1).bit_length() if page_size > 1 else 0
    page_mask = page_size - 1

    positions = torch.arange(max_seq_len, device=scores.device).unsqueeze(0)
    valid_mask = positions < seq_lens.view(-1, 1)
    masked_scores = scores.masked_fill(~valid_mask, float("-inf"))

    actual_k = min(topk, max_seq_len)
    _, raw_indices = torch.topk(masked_scores, k=actual_k, dim=1, largest=True, sorted=False)
    raw_indices = raw_indices.to(torch.int32)
    if actual_k < topk:
        raw_indices = torch.cat(
            [
                raw_indices,
                torch.zeros((batch_size, topk - actual_k), dtype=torch.int32, device=scores.device),
            ],
            dim=1,
        )

    # Build validity mask: actual top-k slots are valid; padded slots are invalid.
    # We do not rely on scores.gather here because padding indices (zeros) would
    # pull real score values and confuse the -inf check.
    valid_topk = torch.arange(topk, device=scores.device).view(1, -1) < actual_k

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
    out_page_indices.copy_(torch.where(valid_topk, page_indices, -1))
    if out_raw_indices is not None:
        out_raw_indices.copy_(torch.where(valid_topk, raw_indices, -1))

def topk_transform_512_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    out_raw_indices: Optional[torch.Tensor] = None,
) -> None:
    if page_size <= 0 or (page_size & (page_size - 1)) != 0:
        raise ValueError(f"DeepSeekV4 MUSA topk_transform_512 expects power-of-two page_size, got {page_size}")
    if scores.shape[1] <= 128 and scores.device.type != "musa":
        _torch_topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)
        return
    if scores.device.type == "musa":
        allow_nonexact_topk512 = _topk512_allow_nonexact()
        use_mate_topk = (
            scores.shape[1] <= out_page_indices.shape[1]
            or (allow_nonexact_topk512 and os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_MATE_TOPK512") == "1")
        )
        if use_mate_topk:
            mate_ok, _ = _try_mate_topk_transform_512_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if mate_ok:
                return
        sequential_ok, _ = _try_tilelang_topk_transform_512_sequential_musa(
            scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
        )
        if sequential_ok:
            return
        if out_page_indices.shape[1] <= 32 and scores.shape[1] <= 256:
            small_n_ok, _ = _try_tilelang_topk_transform_512_small_n_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if small_n_ok:
                return
        use_two_phase_topk = (
            scores.shape[1] >= 1024
            and out_page_indices.shape[1] == 32
            and scores.shape[0] >= 32
        )
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_TWO_PHASE_TOPK") == "1":
            use_two_phase_topk = True
        if use_two_phase_topk:
            two_phase_ok, _ = _try_tilelang_topk_transform_512_two_phase_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if two_phase_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_TOPK_V2_TILELANG") == "1":
            topk_v2_ok, _ = _try_tilelang_topk_transform_512_v2_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if topk_v2_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SPLIT_HIST_TOPK512") == "1":
            split_hist_ok, _ = _try_tilelang_topk_transform_512_split_hist_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if split_hist_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SPLIT_RADIX_KTH_TOPK512") == "1":
            split_radix_kth_ok, _ = _try_tilelang_topk_transform_512_split_radix_kth_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if split_radix_kth_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_CHUNK_MERGE_TOPK512") == "1":
            chunk_merge_ok, _ = _try_tilelang_topk_transform_512_chunk_merge_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if chunk_merge_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_WARP_HIST_TOPK512") == "1":
            select_warp_hist_ok, _ = _try_tilelang_topk_transform_512_select_warp_hist_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if select_warp_hist_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SINGLE_HIST12_TOPK512") == "1":
            single_hist12_ok, _ = _try_tilelang_topk_transform_512_single_hist12_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if single_hist12_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_STREAMING_REFINE_TOPK512") == "1":
            streaming_refine_ok, _ = _try_tilelang_topk_transform_512_streaming_refine_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if streaming_refine_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_STREAMING_REFINE_V2_TOPK512") == "1":
            streaming_refine_v2_ok, _ = _try_tilelang_topk_transform_512_streaming_refine_v2_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if streaming_refine_v2_ok:
                return
        use_long_topk512 = (
            os.getenv("SGLANG_DEEPSEEK_V4_MUSA_DISABLE_LONG_TOPK512") != "1"
            and out_page_indices.shape[1] == 512
            and scores.shape[1] > 512
        )
        if allow_nonexact_topk512 and use_long_topk512:
            # Keep mate as the default non-exact backend. The TileLang mate-compatible
            # port is fast at device level, but its atomic tie ordering is not yet
            # aligned with mate and can regress E2E routing/indexer behavior.
            nonexact_backend = os.getenv("SGLANG_DEEPSEEK_V4_MUSA_TOPK512_NONEXACT_BACKEND", "mate")
            if nonexact_backend == "tilelang_mate_compat":
                mate_compat_ok, _ = _try_tilelang_topk_transform_512_mate_compat_musa(
                    scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
                )
                if mate_compat_ok:
                    return
            if nonexact_backend in ("mate", "tilelang_mate_compat"):
                mate_ok, _ = _try_mate_topk_transform_512_musa(
                    scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
                )
                if mate_ok:
                    return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_V2_TOPK512") == "1":
            select_pc_v2_ok, _ = _try_tilelang_topk_transform_512_select_pc_v2_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if select_pc_v2_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_PC_TOPK512") == "1":
            select_pc_ok, _ = _try_tilelang_topk_transform_512_select_pc_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if select_pc_ok:
                return
        if use_long_topk512:
            select_pc_ok, _ = _try_tilelang_topk_transform_512_select_pc_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if select_pc_ok:
                return
            select_ok, _ = _try_tilelang_topk_transform_512_select_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if select_ok:
                return
        if os.getenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_SELECT_TOPK") == "1" and out_page_indices.shape[1] <= 64:
            select_ok, _ = _try_tilelang_topk_transform_512_select_musa(
                scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices
            )
            if select_ok:
                return
    has_musa = _has_musa_tensor(scores, seq_lens, page_tables, out_page_indices, out_raw_indices)
    if has_musa and _musa_graph_capture_enabled():
        raise NotImplementedError(
            "DeepSeekV4 MUSA topk_transform_512 has no torch fallback during graph capture; "
            "TileLang topk path is required"
        )
    if has_musa:
        if not _debug_musa_allow_torch_fallback():
            raise NotImplementedError(
                "DeepSeekV4 MUSA topk_transform_512 has no torch fallback by default; "
                "torch fallback is disabled on MUSA"
            )
        _debug_musa_torch_fallback("DeepSeekV4 MUSA topk_transform_512 using torch fallback after TileLang miss")
    _torch_topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size, out_raw_indices)

def _validate_topk_transform_512_v2_metadata_musa(metadata: torch.Tensor, seq_lens: torch.Tensor) -> None:
    batch_size = seq_lens.shape[0]
    expected_shape = (batch_size + 1, 4)
    if metadata.dim() != 2 or tuple(metadata.shape) != expected_shape:
        raise ValueError(
            f"DeepSeekV4 MUSA topk_transform_512_v2 expects metadata shape {expected_shape}, got {tuple(metadata.shape)}"
        )
    if metadata.dtype != torch.int32:
        raise ValueError(f"DeepSeekV4 MUSA topk_transform_512_v2 expects int32 metadata, got {metadata.dtype}")
    if metadata.device != seq_lens.device:
        raise ValueError("DeepSeekV4 MUSA topk_transform_512_v2 metadata and seq_lens must be on the same device")

def topk_transform_512_v2_musa(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    page_tables: torch.Tensor,
    out_page_indices: torch.Tensor,
    page_size: int,
    metadata: torch.Tensor,
) -> None:
    # NOTE: MUSA v2 is currently a compatibility wrapper around v1.
    # The cluster-based persistent scheduling from CUDA v2 (topk_v2.cuh) is
    # TODO(dsv4-musa): make v2 consume metadata instead of only validating it.
    # not implemented on MUSA yet. Metadata is validated but not consumed.
    _validate_topk_transform_512_v2_metadata_musa(metadata, seq_lens)
    topk_transform_512_musa(scores, seq_lens, page_tables, out_page_indices, page_size)

__all__ = [
    '_get_mate_topk_transform_512',
    '_try_mate_topk_transform_512_musa',
    '_try_tilelang_topk_transform_512_sequential_musa',
    '_try_tilelang_topk_transform_512_small_n_musa',
    '_try_tilelang_topk_transform_512_select_musa',
    '_try_tilelang_topk_transform_512_select_pc_musa',
    '_try_tilelang_topk_transform_512_select_pc_v2_musa',
    '_try_tilelang_topk_transform_512_select_warp_hist_musa',
    '_try_tilelang_topk_transform_512_single_hist12_musa',
    '_try_tilelang_topk_transform_512_streaming_refine_musa',
    '_try_tilelang_topk_transform_512_streaming_refine_v2_musa',
    '_try_tilelang_topk_transform_512_mate_compat_musa',
    '_try_tilelang_topk_transform_512_nv_v2_aligned_musa',
    '_try_tilelang_topk_transform_512_nv_v2_cache2stage_musa',
    '_try_tilelang_topk_transform_512_v2_musa',
    '_try_tilelang_topk_transform_512_v2_large_exact_musa',
    '_try_tilelang_topk_transform_512_chunk_merge_musa',
    '_try_tilelang_topk_transform_512_split_hist_musa',
    '_try_tilelang_topk_transform_512_split_radix_kth_musa',
    '_try_tilelang_topk_transform_512_two_phase_musa',
    '_torch_topk_transform_512_musa',
    'topk_transform_512_musa',
    '_validate_topk_transform_512_v2_metadata_musa',
    'topk_transform_512_v2_musa',
]
