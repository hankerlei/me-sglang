"""Per-query sparse-index combiner for the FlashMLA sparse prefill path.

Adapts vllm's ``combine_topk_swa_indices`` (vllm/v1/attention/ops/
deepseek_v4_ops/cache_utils.py) to sglang's flat-workspace layout. For each
query token in a prefill chunk, emits one row of combined indices into the
chunk's bf16 KV workspace:

    [ topk indices into compressed cache (rebased)   ]
    [ swa positional indices (rebased)               ]
    [ -1 padding up to a multiple of 128             ]

The workspace is a single flat ``(total_workspace_tokens, 512)`` tensor
formed by concatenating, per request, that request's compressed-region
gather followed by all requests' SWA-region gathers. Two per-request
offset tensors describe the layout:

  * ``compressed_base[r]`` — flat index where request r's compressed
    region begins. Topk indices ``topk_indices[token, j]`` are local to
    request r's compressed region (in ``[0, compressed_gather_len[r])``)
    and get rebased to flat space by adding ``compressed_base[r]``.
  * ``swa_base[r]`` — flat index where request r's SWA region begins.
    Per-query SWA indices are computed positionally as
    ``swa_base[r] + (pos - swa_len + 1 - gather_start) + j``.

This is the natural layout for ``flash_mla_sparse_fwd``'s ``kv: (s_kv, 1,
d_qk)`` argument, where ``s_kv`` is the total flat workspace length.

For SWA-only layers callers pass ``topk=0``, ``compressed_base = 0`` (the
compressed branch becomes a no-op) and any ``compress_ratio >= 1``.
"""

from dataclasses import dataclass, field
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.dsv4.dequant_k_cache import DIM_NOPE, DIM_ROPE
from sglang.srt.utils import ceil_align

# FlashMLA sparse prefill asserts ``params.topk % B_TOPK == 0``. B_TOPK is 64
# for the h_q=64 kernel and 128 for h_q=128; pad to 128 to satisfy both.
SPARSE_PREFILL_TOPK_ALIGNMENT = 128
# Bf16 workspace per-token width, matching ``dequantize_k_cache_paged``'s
# output: 448 fp8 nope (dequanted) + 64 bf16 rope = 512.
WORKSPACE_DIM = DIM_NOPE + DIM_ROPE


def combined_topk_width(topk: int, window_size: int) -> int:
    """Width of the padded combined_indices last dim that
    ``combine_topk_swa_indices`` would produce for these args."""
    return ceil_align(topk + window_size, SPARSE_PREFILL_TOPK_ALIGNMENT)


def pack_row_level_indices_for_pack8(
    row_indices: torch.Tensor,
    row_lens: torch.Tensor,
    pack_s: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack row-level sparse indices into pack-level candidates + row masks.

    ``flash_mla_sparse_fwd_pack8`` computes eight query rows as one BM64 tile.
    For multi-request or workspace-rebased layouts, KV indices no longer match
    a single global causal position.  The packed row mask therefore carries the
    exact per-row validity and must be used by the kernel as the source of
    truth.
    """
    assert row_indices.dtype == torch.int32
    assert row_lens.dtype == torch.int32
    assert row_indices.ndim == 3 and row_indices.shape[1] == 1
    assert row_lens.ndim == 1 and row_lens.shape[0] == row_indices.shape[0]
    assert row_indices.shape[0] % pack_s == 0

    num_rows, _, row_topk = row_indices.shape
    num_packs = num_rows // pack_s
    device = row_indices.device
    offsets = torch.arange(row_topk, dtype=torch.int32, device=device)

    pack_values = []
    pack_masks = []
    max_len = 0
    for pack_idx in range(num_packs):
        start = pack_idx * pack_s
        vals = row_indices[start : start + pack_s, 0, :]
        valid = (offsets[None, :] < row_lens[start : start + pack_s, None]) & (
            vals >= 0
        )
        flat = vals[valid]
        if flat.numel() == 0:
            uniq = torch.empty((0,), dtype=torch.int32, device=device)
            masks = torch.empty((0,), dtype=torch.int32, device=device)
        else:
            uniq = torch.unique(flat, sorted=True)
            row_has = ((vals[:, None, :] == uniq[None, :, None]) & valid[:, None, :]).any(
                dim=2
            )
            masks = torch.zeros((uniq.shape[0],), dtype=torch.int32, device=device)
            for row_idx in range(pack_s):
                masks = masks + row_has[row_idx].to(torch.int32) * (1 << row_idx)
        pack_values.append(uniq)
        pack_masks.append(masks)
        max_len = max(max_len, int(uniq.numel()))

    packed_topk = max(64, ceil_align(max_len, 64))
    packed_indices = torch.full(
        (num_packs, 1, packed_topk), -1, dtype=torch.int32, device=device
    )
    packed_row_masks = torch.zeros(
        (num_packs, 1, packed_topk), dtype=torch.int32, device=device
    )
    packed_lens = torch.empty((num_packs,), dtype=torch.int32, device=device)
    for pack_idx, (uniq, masks) in enumerate(zip(pack_values, pack_masks)):
        n = uniq.shape[0]
        if n > 0:
            packed_indices[pack_idx, 0, :n] = uniq
            packed_row_masks[pack_idx, 0, :n] = masks
        packed_lens[pack_idx] = n
    return packed_indices.contiguous(), packed_lens.contiguous(), packed_row_masks.contiguous()


def pack_structured_dsv4_indices_for_pack8(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    compressed_base: torch.Tensor,
    swa_base: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    num_tokens: int,
    max_pack_per_req: Optional[int],
    pack_s: int = 8,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fast path for DSV4 C0/C128 pack8 metadata.

    This avoids the generic Python ``unique`` loop by using the DSV4 sparse
    layout directly: each row is ``compressed prefix + contiguous SWA range``.
    Query lengths must be pack-aligned so a pack never crosses request
    boundaries; otherwise callers should use the generic reference packer.
    """
    assert pack_s == 8
    if max_pack_per_req is None:
        return None
    if num_tokens % pack_s != 0:
        return None

    num_packs = num_tokens // pack_s
    packed_topk = max(64, ceil_align(topk + window_size + (pack_s - 1), 64))
    device = seq_lens.device
    packed_indices = torch.empty(
        (num_packs, 1, packed_topk), dtype=torch.int32, device=device
    )
    packed_row_masks = torch.empty(
        (num_packs, 1, packed_topk), dtype=torch.int32, device=device
    )
    packed_lens = torch.empty((num_packs,), dtype=torch.int32, device=device)
    if num_packs == 0:
        return packed_indices, packed_lens, packed_row_masks

    BLOCK = triton.next_power_of_2(packed_topk)
    _pack_structured_dsv4_indices_for_pack8_kernel[
        (seq_lens.shape[0], max_pack_per_req)
    ](
        packed_indices,
        packed_indices.stride(0),
        packed_lens,
        packed_row_masks,
        packed_row_masks.stride(0),
        query_start_loc,
        seq_lens,
        gather_lens,
        compressed_base,
        swa_base,
        TOP_K=topk,
        COMPRESS_RATIO=compress_ratio,
        WINDOW_SIZE=window_size,
        PACKED_TOPK=packed_topk,
        BLOCK=BLOCK,
    )
    return packed_indices.contiguous(), packed_lens.contiguous(), packed_row_masks.contiguous()


@triton.jit
def _pack_structured_dsv4_indices_for_pack8_kernel(
    packed_indices_ptr,
    packed_indices_stride,
    packed_lens_ptr,
    packed_row_masks_ptr,
    packed_row_masks_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    compressed_base_ptr,
    swa_base_ptr,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    PACKED_TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req_idx = tl.program_id(0)
    local_pack_idx = tl.program_id(1)

    base = tl.load(query_start_loc_ptr)
    query_start = tl.load(query_start_loc_ptr + req_idx) - base
    query_end = tl.load(query_start_loc_ptr + req_idx + 1) - base
    query_len = query_end - query_start
    pack_row_start = local_pack_idx * 8
    if pack_row_start >= query_len:
        return

    pack_idx = (query_start + pack_row_start) // 8
    seq_len = tl.load(seq_lens_ptr + req_idx)
    gather_len = tl.load(gather_lens_ptr + req_idx)
    compressed_base = tl.load(compressed_base_ptr + req_idx)
    swa_base = tl.load(swa_base_ptr + req_idx)
    start_pos = seq_len - query_len
    gather_start = seq_len - gather_len
    row0_pos = start_pos + pack_row_start
    row7_pos = row0_pos + 7

    c_len = tl.minimum((row7_pos + 1) // COMPRESS_RATIO, TOP_K)
    swa_start = tl.maximum(row0_pos - WINDOW_SIZE + 1, 0)
    swa_end = row7_pos
    swa_len = tl.maximum(swa_end - swa_start + 1, 0)
    packed_len = c_len + swa_len

    offs = tl.arange(0, BLOCK)
    valid_col = offs < PACKED_TOPK
    values = tl.full((BLOCK,), -1, tl.int32)
    masks = tl.full((BLOCK,), 0, tl.int32)

    is_compressed = offs < c_len
    values = tl.where(is_compressed, compressed_base + offs, values)
    for row_j in tl.static_range(0, 8):
        row_pos = row0_pos + row_j
        row_c_len = tl.minimum((row_pos + 1) // COMPRESS_RATIO, TOP_K)
        row_has = is_compressed & (offs < row_c_len)
        masks += tl.where(row_has, 1 << row_j, 0)

    swa_offs = offs - c_len
    is_swa = (offs >= c_len) & (offs < packed_len)
    logical_pos = swa_start + swa_offs
    values = tl.where(is_swa, swa_base + logical_pos - gather_start, values)
    for row_j in tl.static_range(0, 8):
        row_pos = row0_pos + row_j
        row_has = (
            is_swa
            & (logical_pos <= row_pos)
            & (logical_pos > row_pos - WINDOW_SIZE)
        )
        masks += tl.where(row_has, 1 << row_j, 0)

    tl.store(
        packed_indices_ptr + pack_idx * packed_indices_stride + offs,
        values,
        mask=valid_col,
    )
    tl.store(
        packed_row_masks_ptr + pack_idx * packed_row_masks_stride + offs,
        masks,
        mask=valid_col,
    )
    tl.store(packed_lens_ptr + pack_idx, packed_len)


def _rebuild_topk_from_page_indices(
    c4_sparse_page_indices: torch.Tensor,
    c4_flat_token_ids: torch.Tensor,
    c4_page_size: int,
    num_reqs: int,
) -> torch.Tensor:
    """Rebuild workspace-coordinate topk indices from page-level indices.

    ``c4_flat_token_ids[k]`` gives the physical token id for the k-th
    compressed-region workspace entry for ONE request.  We invert this
    mapping for the per-request page indices and broadcast the result
    into per-query position indices.  Works as long as all queries
    in a request share the same page table (which holds for prefill).
    """
    num_qo_tokens, topk = c4_sparse_page_indices.shape
    c4_max_per_req = c4_flat_token_ids.shape[0] // num_reqs

    # Build physical-token-id → workspace-offset lookup.
    # Use a scatter on a large-enough buffer; max token id is typically
    # << 2M for chunked prefill, so this stays manageable.
    max_tid = int(c4_flat_token_ids.max().item()) + 1
    if max_tid <= 0:
        return c4_sparse_page_indices  # nothing to rebuild

    tid_to_ws = torch.full(
        (max_tid,), -1, dtype=torch.int32, device=c4_flat_token_ids.device
    )
    ws_offsets = torch.arange(
        c4_flat_token_ids.shape[0], dtype=torch.int32, device=c4_flat_token_ids.device
    )
    device = c4_flat_token_ids.device
    valid_mask = c4_flat_token_ids >= 0
    valid_tids = c4_flat_token_ids[valid_mask]
    valid_offsets = ws_offsets[valid_mask]
    tid_to_ws[valid_tids] = valid_offsets

    # Map page_index (physical token id) -> workspace_offset.
    invalid = c4_sparse_page_indices < 0
    clamped = c4_sparse_page_indices.clamp(min=0, max=max_tid - 1)
    ws_idx = tid_to_ws[clamped]
    local_idx = ws_idx % c4_max_per_req
    local_idx = torch.where(invalid, torch.tensor(-1, dtype=torch.int32, device=device), local_idx)
    return local_idx.to(torch.int32)


def combine_topk_swa_indices(
    topk_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: torch.Tensor,
    compressed_base: torch.Tensor,
    swa_base: torch.Tensor,
    window_size: int,
    compress_ratio: int,
    topk: int,
    out_indices: Optional[torch.Tensor] = None,
    out_lens: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine topk + SWA indices into a single ``flash_mla_sparse_fwd`` row.

    Args:
        topk_indices: (num_tokens, K) int32. Per-query indices into the
            compressed-cache region, **already in request-local space** —
            i.e. in ``[0, compressed_gather_len[r])`` for the request that
            owns each token. Pad entries can be any value; they are ignored
            beyond ``topk_len``.
        query_start_loc: (num_reqs+1,) int32. Cumulative query lengths; may
            be in global (cross-chunk) space — kernel rebases by subtracting
            ``query_start_loc[0]``.
        seq_lens: (num_reqs,) int32. Each request's full sequence length.
        gather_lens: (num_reqs,) int32. Trailing tokens dequanted into the
            SWA region for that request.
        compressed_base: (num_reqs,) int32. Flat workspace offset where
            request r's compressed region begins. Pass all-zeros (or any
            value) for SWA-only layers since topk=0 disables this branch.
        swa_base: (num_reqs,) int32. Flat workspace offset where request
            r's SWA region begins.
        window_size: SWA window size.
        compress_ratio: must be ``>= 1`` even when topk==0.
        topk: configured topk; pass 0 for SWA-only layers.
        out_indices: optional preallocated ``(num_tokens, combined_topk)``
            int32 buffer. If provided, the kernel writes the per-query prefix
            ``[0, topk_len + swa_len)``; positions beyond are not touched.
            Caller must pre-fill with ``-1`` sentinels (and the chunk-invariant
            valid-prefix length must hold across reuses).
        out_lens: optional preallocated ``(num_tokens,)`` int32 buffer; the
            kernel fully overwrites it, so any dtype-correct buffer works.

    Returns:
        combined_indices: (num_tokens, padded_topk_swa) int32, padded to a
            multiple of 128 with -1 sentinels.
        combined_lens: (num_tokens,) int32, valid prefix length per token.
    """
    assert topk_indices.dtype == torch.int32
    assert query_start_loc.dtype == torch.int32
    assert seq_lens.dtype == torch.int32
    assert gather_lens.dtype == torch.int32
    assert compressed_base.dtype == torch.int32
    assert swa_base.dtype == torch.int32
    assert compress_ratio >= 1, "COMPRESS_RATIO must be >= 1 (use TOP_K=0 for SWA-only)"

    num_tokens = topk_indices.shape[0]
    num_reqs = seq_lens.shape[0]
    combined_topk = combined_topk_width(topk, window_size)
    if out_indices is None:
        combined_indices = torch.full(
            (num_tokens, combined_topk),
            -1,
            dtype=torch.int32,
            device=topk_indices.device,
        )
    else:
        assert out_indices.shape == (num_tokens, combined_topk)
        assert out_indices.dtype == torch.int32
        combined_indices = out_indices
    if out_lens is None:
        combined_lens = torch.empty(
            num_tokens, dtype=torch.int32, device=topk_indices.device
        )
    else:
        assert out_lens.shape == (num_tokens,)
        assert out_lens.dtype == torch.int32
        combined_lens = out_lens

    NUM_WORKERS = 128
    _combine_topk_swa_indices_kernel[(num_reqs, NUM_WORKERS)](
        combined_indices,
        combined_indices.stride(0),
        combined_lens,
        topk_indices,
        topk_indices.stride(0),
        query_start_loc,
        seq_lens,
        gather_lens,
        compressed_base,
        swa_base,
        TOP_K=topk,
        COMPRESS_RATIO=compress_ratio,
        WINDOW_SIZE=window_size,
        PADDED_TOP_K=triton.next_power_of_2(topk_indices.shape[-1]),
    )
    return combined_indices, combined_lens


def build_swa_token_ids(
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    full_to_swa: torch.Tensor,
    swa_window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a flat list of physical SWA-cache token IDs covering each
    request's positional union of every query's SWA window.

    Per request, the union spans seq positions
    ``[max(0, seq_len - extend - W + 1), seq_len)``, of length
    ``min(seq_len, extend + W - 1)``. Each position is translated through
    ``req_to_token`` (full kv-cache id) and then ``full_to_swa`` (SWA
    cache id) to land in the SWA-cache token-id space that
    ``dequantize_k_cache_paged`` consumes.

    Args:
        seq_lens: (num_reqs,) int32, per-request total sequence length.
        extend_seq_lens: (num_reqs,) int32, per-request query length.
        req_pool_indices: (num_reqs,) int32, per-request row in
            ``req_to_token``.
        req_to_token: (num_reqs_max, max_seq_len) int32. Full kv-cache id
            per (request, seq position).
        full_to_swa: (full_pool_size + extra,) int64. Maps full kv id to
            SWA-cache id.
        swa_window: int. SWA window size.

    Returns:
        swa_token_ids: (total_swa,) int32, flat physical SWA-cache token IDs.
        swa_first_pos: (num_reqs,) int32, first seq position covered per req.
        swa_gather_lens: (num_reqs,) int32, gather length per request.
        swa_offsets: (num_reqs+1,) int32, exclusive cumsum of swa_gather_lens.
    """
    assert seq_lens.dtype == torch.int32
    assert extend_seq_lens.dtype == torch.int32
    assert req_pool_indices.dtype == torch.int32
    assert req_to_token.dtype == torch.int32
    assert full_to_swa.dtype == torch.int64

    num_reqs = seq_lens.shape[0]
    device = seq_lens.device

    swa_gather_lens = torch.minimum(seq_lens, extend_seq_lens + (swa_window - 1)).to(
        torch.int32
    )
    swa_first_pos = (seq_lens - swa_gather_lens).to(torch.int32)
    swa_offsets = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    swa_offsets[1:] = torch.cumsum(swa_gather_lens, dim=0).to(torch.int32)
    total_swa = int(swa_offsets[-1].item())  # one CPU sync per chunk

    swa_token_ids = torch.empty(total_swa, dtype=torch.int32, device=device)
    if total_swa == 0:
        return swa_token_ids, swa_first_pos, swa_gather_lens, swa_offsets

    NUM_WORKERS = 128
    _build_swa_token_ids_kernel[(num_reqs, NUM_WORKERS)](
        swa_token_ids,
        swa_first_pos,
        swa_gather_lens,
        swa_offsets,
        req_pool_indices,
        req_to_token,
        req_to_token.stride(0),
        full_to_swa,
    )
    return swa_token_ids, swa_first_pos, swa_gather_lens, swa_offsets


@triton.jit
def _build_swa_token_ids_kernel(
    out_ptr,
    swa_first_pos_ptr,
    swa_gather_lens_ptr,
    swa_offsets_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    req_to_token_stride,
    full_to_swa_ptr,
):
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    num_workers = tl.num_programs(1)

    first_pos = tl.load(swa_first_pos_ptr + batch_idx)
    gather_len = tl.load(swa_gather_lens_ptr + batch_idx)
    out_off = tl.load(swa_offsets_ptr + batch_idx)
    req_pool_idx = tl.load(req_pool_indices_ptr + batch_idx).to(tl.int64)

    for i in range(worker_id, gather_len, num_workers):
        pos = first_pos + i
        full_id = tl.load(
            req_to_token_ptr + req_pool_idx * req_to_token_stride + pos
        ).to(tl.int64)
        swa_id = tl.load(full_to_swa_ptr + full_id).to(tl.int32)
        tl.store(out_ptr + out_off + i, swa_id)


@triton.jit
def _combine_topk_swa_indices_kernel(
    combined_indices_ptr,
    combined_indices_stride,
    combined_lens_ptr,
    topk_indices_ptr,
    topk_indices_stride,
    query_start_loc_ptr,
    seq_lens_ptr,
    gather_lens_ptr,
    compressed_base_ptr,
    swa_base_ptr,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    PADDED_TOP_K: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    worker_id = tl.program_id(1)
    num_workers = tl.num_programs(1)

    # query_start_loc may be a global tensor; rebase to chunk-local offsets
    # by subtracting the chunk's starting value.
    base = tl.load(query_start_loc_ptr)
    query_start = tl.load(query_start_loc_ptr + batch_idx) - base
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1) - base
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    gather_len = tl.load(gather_lens_ptr + batch_idx)
    compressed_base = tl.load(compressed_base_ptr + batch_idx)
    swa_base = tl.load(swa_base_ptr + batch_idx)
    start_pos = seq_len - query_len
    # SWA portion of the gathered buffer starts from position
    # (seq_len - gather_len), not 0. The +pos-gather_start formula maps a
    # query's window back into the workspace's SWA region.
    gather_start = seq_len - gather_len

    for token_idx in range(query_start + worker_id, query_end, num_workers):
        token_idx_in_query = token_idx - query_start
        pos = start_pos + token_idx_in_query
        # Both the C4 indexer and the C128 metadata builder emit
        # min((pos+1)//compress_ratio, topk_tokens) valid entries. Caller
        # passes TOP_K=0 for SWA-only layers to zero this out.
        topk_len = tl.minimum((pos + 1) // COMPRESS_RATIO, TOP_K)
        swa_len = tl.minimum(pos + 1, WINDOW_SIZE)

        offset = tl.arange(0, PADDED_TOP_K)
        mask = offset < topk_len
        topk_vals = tl.load(
            topk_indices_ptr + token_idx * topk_indices_stride + offset,
            mask=mask,
        )
        tl.store(
            combined_indices_ptr + token_idx * combined_indices_stride + offset,
            topk_vals + compressed_base,
            mask=mask,
        )

        offset = tl.arange(0, WINDOW_SIZE)
        # Workspace SWA index: swa_base[r] + (gather_offset_in_buffer).
        # For positions [pos - swa_len + 1, pos], the buffer offsets are
        # [pos - swa_len + 1 - gather_start, pos - gather_start].
        tl.store(
            combined_indices_ptr
            + token_idx * combined_indices_stride
            + topk_len
            + offset,
            swa_base + offset + pos - swa_len + 1 - gather_start,
            mask=offset < swa_len,
        )

        tl.store(combined_lens_ptr + token_idx, topk_len + swa_len)


@dataclass
class SparsePrefillChunkCache:
    """Chunk-invariant scaffolding for ``_forward_prefill_sparse``.

    The fields here depend only on the prefill chunk (forward_batch,
    req_to_token, full_to_swa_index_mapping, and the c4/c128 page tables)
    and not on the per-layer k_cache. Reused across every layer in the
    chunk to avoid rebuilding tiny tensors 61 times per forward pass.
    """

    # Geometry computed once per chunk.
    num_reqs: int
    num_qo_tokens: int
    # Model's SWA window — the per-query attention range. Used by
    # combine_topk_swa_indices' WINDOW_SIZE and by build_swa_token_ids's
    # gather_lens. Must match SWA_WINDOW from the backend (e.g. 128), NOT
    # the SWA pool's storage page size (often 256).
    swa_window_size: int
    # SWA cache pool's storage page size — used as the dequant kernel's
    # ``page_size`` so that ``slot // page_size`` recovers the right page.
    swa_page_size: int
    seq_lens: torch.Tensor  # (num_reqs,) int32
    query_start_loc: torch.Tensor  # (num_reqs+1,) int32

    # SWA-side (every layer needs these, all chunk-invariant).
    swa_token_ids: torch.Tensor  # (total_swa,) int32
    swa_first_pos: torch.Tensor  # (num_reqs,) int32
    swa_gather_lens: torch.Tensor  # (num_reqs,) int32
    swa_offsets: torch.Tensor  # (num_reqs+1,) int32
    pack8_max_pack_per_req: Optional[int] = None

    # c0 pre-computed combine output (entire input set is chunk-invariant).
    c0_combined_indices: torch.Tensor = field(default=None)
    c0_combined_lens: torch.Tensor = field(default=None)
    c0_pack8_indices: Optional[torch.Tensor] = None
    c0_pack8_lens: Optional[torch.Tensor] = None
    c0_pack8_row_masks: Optional[torch.Tensor] = None
    # Preallocated workspace reused across layers — avoids per-layer
    # ``torch.cat`` and bf16 allocations. Shape (total_swa, 1, 512) bf16 for
    # c0, (total_compressed + total_swa, 1, 512) for c4/c128. Dequant kernels
    # write directly via ``out=workspace[slice]``.
    c0_workspace: torch.Tensor = field(default=None)

    # c128: positional layout of the c128 cache + pre-computed combine.
    c128_flat_token_ids: Optional[torch.Tensor] = None  # (num_reqs * c128_max,) int32
    c128_combined_indices: Optional[torch.Tensor] = None
    c128_combined_lens: Optional[torch.Tensor] = None
    c128_pack8_indices: Optional[torch.Tensor] = None
    c128_pack8_lens: Optional[torch.Tensor] = None
    c128_pack8_row_masks: Optional[torch.Tensor] = None
    c128_workspace: Optional[torch.Tensor] = None

    # c4: positional layout of the c4 cache (combine output is per-layer).
    c4_flat_token_ids: Optional[torch.Tensor] = None  # (num_reqs * c4_max,) int32
    c4_page_size: Optional[int] = None
    c4_compressed_base: Optional[torch.Tensor] = None  # (num_reqs,) int32
    c4_swa_base: Optional[torch.Tensor] = None  # (num_reqs,) int32
    c4_workspace: Optional[torch.Tensor] = None
    # Tail stays at the -1 sentinel because the valid prefix length is
    # chunk-invariant per request — subsequent layers only overwrite that prefix.
    c4_combined_indices: Optional[torch.Tensor] = None
    c4_combined_lens: Optional[torch.Tensor] = None

    @classmethod
    def build(
        cls,
        seq_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        req_to_token: torch.Tensor,
        full_to_swa: torch.Tensor,
        swa_window_size: int,
        swa_page_size: int,
        num_qo_tokens: int,
        extend_seq_lens_cpu: Optional[list[int]] = None,
    ) -> "SparsePrefillChunkCache":
        device = seq_lens.device
        num_reqs = seq_lens.shape[0]

        query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
        query_start_loc[1:] = torch.cumsum(extend_seq_lens, dim=0).to(torch.int32)
        pack8_max_pack_per_req = None
        if num_qo_tokens % 8 == 0:
            if extend_seq_lens_cpu is not None:
                lens = [int(x) for x in extend_seq_lens_cpu]
                if all(x % 8 == 0 for x in lens):
                    pack8_max_pack_per_req = max((x // 8 for x in lens), default=0)
            elif num_reqs == 1:
                pack8_max_pack_per_req = num_qo_tokens // 8

        swa_token_ids, swa_first_pos, swa_gather_lens, swa_offsets = (
            build_swa_token_ids(
                seq_lens=seq_lens,
                extend_seq_lens=extend_seq_lens,
                req_pool_indices=req_pool_indices,
                req_to_token=req_to_token,
                full_to_swa=full_to_swa,
                swa_window=swa_window_size,
            )
        )

        cache = cls(
            num_reqs=num_reqs,
            num_qo_tokens=num_qo_tokens,
            swa_window_size=swa_window_size,
            swa_page_size=swa_page_size,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            pack8_max_pack_per_req=pack8_max_pack_per_req,
            swa_token_ids=swa_token_ids,
            swa_first_pos=swa_first_pos,
            swa_gather_lens=swa_gather_lens,
            swa_offsets=swa_offsets,
        )

        # Pre-compute the c0 combine output: TOPK=0, compressed_base=0,
        # swa_base = swa_offsets[:-1]. All inputs are chunk-invariant.
        zero_topk = torch.zeros((num_qo_tokens, 1), dtype=torch.int32, device=device)
        zero_compressed_base = torch.zeros(num_reqs, dtype=torch.int32, device=device)
        c0_swa_base = swa_offsets[:-1].to(torch.int32)
        cache.c0_combined_indices, cache.c0_combined_lens = combine_topk_swa_indices(
            topk_indices=zero_topk,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            gather_lens=swa_gather_lens,
            compressed_base=zero_compressed_base,
            swa_base=c0_swa_base,
            window_size=swa_window_size,
            compress_ratio=1,
            topk=0,
        )
        cache.c0_workspace = torch.empty(
            (swa_token_ids.shape[0], 1, WORKSPACE_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        if num_qo_tokens % 8 == 0:
            packed = pack_structured_dsv4_indices_for_pack8(
                query_start_loc=query_start_loc,
                seq_lens=seq_lens,
                gather_lens=swa_gather_lens,
                compressed_base=zero_compressed_base,
                swa_base=c0_swa_base,
                window_size=swa_window_size,
                compress_ratio=1,
                topk=0,
                num_tokens=num_qo_tokens,
                max_pack_per_req=cache.pack8_max_pack_per_req,
            )
            if packed is None:
                packed = pack_row_level_indices_for_pack8(
                    cache.c0_combined_indices.unsqueeze(1),
                    cache.c0_combined_lens,
                )
            (
                cache.c0_pack8_indices,
                cache.c0_pack8_lens,
                cache.c0_pack8_row_masks,
            ) = packed
        return cache

    def ensure_c128(self, c128_page_indices: torch.Tensor) -> None:
        """Populate c128-side fields from per-query c128 page indices.

        ``c128_page_indices[q, j]`` carries slot ids derived from
        ``page_table[q]`` (request-keyed; same across queries of a request)
        but masked per-token by ``j < seq_lens_casual[q] // 128`` — entries
        beyond that are -1. We need a row whose mask covers every j the
        combine kernel might reference, i.e. up to ``seq_lens[r] // 128``;
        that's the *last* query's mask. Pulling the first query in a fresh
        prefill (``seq_lens_casual = 1``) yields an all-`-1` row that
        clamp_min(0) collapses to slot 0, sending dequant to a polluted
        slot and producing garbage c128 entries.
        """
        if self.c128_flat_token_ids is not None:
            return
        device = self.seq_lens.device
        c128_max = c128_page_indices.shape[-1]
        last_q_per_req = (self.query_start_loc[1:] - 1).long()
        per_req_c128 = c128_page_indices[last_q_per_req]
        # Clamp -1 -> 0 so dequant doesn't OOB; combine masks the invalid
        # tail via topk_len.
        flat_c128_ids = per_req_c128.reshape(-1).clamp_min(0).to(torch.int32)
        compressed_base = (
            torch.arange(self.num_reqs, dtype=torch.int32, device=device) * c128_max
        ).to(torch.int32)
        total_compressed = self.num_reqs * c128_max
        # Pre-compute the c128 combine output. topk_indices[q, j] = j is the
        # arange-broadcast pattern; we materialize it once here so the
        # combine kernel can read it like any other topk tensor.
        topk_indices = (
            torch.arange(c128_max, dtype=torch.int32, device=device)[None, :]
            .expand(self.num_qo_tokens, -1)
            .contiguous()
        )
        swa_base = (total_compressed + self.swa_offsets[:-1]).to(torch.int32)
        combined_indices, combined_lens = combine_topk_swa_indices(
            topk_indices=topk_indices,
            query_start_loc=self.query_start_loc,
            seq_lens=self.seq_lens,
            gather_lens=self.swa_gather_lens,
            compressed_base=compressed_base,
            swa_base=swa_base,
            window_size=self.swa_window_size,
            compress_ratio=128,
            topk=c128_max,
        )

        self.c128_flat_token_ids = flat_c128_ids
        self.c128_combined_indices = combined_indices
        self.c128_combined_lens = combined_lens
        if self.num_qo_tokens % 8 == 0:
            packed = pack_structured_dsv4_indices_for_pack8(
                query_start_loc=self.query_start_loc,
                seq_lens=self.seq_lens,
                gather_lens=self.swa_gather_lens,
                compressed_base=compressed_base,
                swa_base=swa_base,
                window_size=self.swa_window_size,
                compress_ratio=128,
                topk=c128_max,
                num_tokens=self.num_qo_tokens,
                max_pack_per_req=self.pack8_max_pack_per_req,
            )
            if packed is None:
                packed = pack_row_level_indices_for_pack8(
                    self.c128_combined_indices.unsqueeze(1),
                    self.c128_combined_lens,
                )
            (
                self.c128_pack8_indices,
                self.c128_pack8_lens,
                self.c128_pack8_row_masks,
            ) = packed
        self.c128_workspace = torch.empty(
            (total_compressed + self.swa_token_ids.shape[0], 1, WORKSPACE_DIM),
            dtype=torch.bfloat16,
            device=device,
        )

    def ensure_c4(
        self,
        page_table: torch.Tensor,
        c4_page_size: int,
    ) -> None:
        """Populate c4-side fields from the per-query page table.

        ``page_table`` is (num_qo_tokens, max_blocks); rows within a request
        are duplicates. The combine output is per-layer (depends on the
        layer's remapped topk_indices), so we only cache the gather-side
        scaffolding plus compressed/swa bases.
        """
        if self.c4_flat_token_ids is not None:
            return
        device = self.seq_lens.device
        max_blocks = page_table.shape[-1]
        c4_max = max_blocks * c4_page_size
        first_q_per_req = self.query_start_loc[:-1].long()
        per_req_page_table = page_table[first_q_per_req]

        k_arange = torch.arange(c4_max, dtype=torch.int32, device=device)
        block_idx = (k_arange // c4_page_size).long()
        in_page = (k_arange % c4_page_size).to(torch.int32)
        c4_token_ids_2d = (
            per_req_page_table.index_select(1, block_idx) * c4_page_size + in_page
        ).to(torch.int32)
        flat_c4_ids = c4_token_ids_2d.reshape(-1).clamp_min(0)
        total_compressed = self.num_reqs * c4_max
        compressed_base = (
            torch.arange(self.num_reqs, dtype=torch.int32, device=device) * c4_max
        ).to(torch.int32)
        swa_base = (total_compressed + self.swa_offsets[:-1]).to(torch.int32)

        self.c4_flat_token_ids = flat_c4_ids
        self.c4_page_size = c4_page_size
        self.c4_compressed_base = compressed_base
        self.c4_swa_base = swa_base
        self.c4_workspace = torch.empty(
            (total_compressed + self.swa_token_ids.shape[0], 1, WORKSPACE_DIM),
            dtype=torch.bfloat16,
            device=device,
        )

    def combine_c4_layer(
        self,
        c4_sparse_raw_indices: torch.Tensor,
        c4_sparse_page_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-layer combine for c4.

        If ``c4_sparse_raw_indices`` is valid (not all -1 sentinels),
        it is passed directly to ``combine_topk_swa_indices``. Otherwise
        (MUSA JIT kernel workaround) we rebuild workspace-coordinate
        topk indices from ``c4_sparse_page_indices`` by inverting the
        page-table mapping embedded in ``c4_flat_token_ids``.
        """
        # The MUSA prefill indexer populates request-local raw indices for
        # sparse prefill. Avoid a per-layer device sync to inspect/fallback.
        topk_indices = c4_sparse_raw_indices

        topk = topk_indices.shape[-1]
        if self.c4_combined_indices is None:
            device = self.seq_lens.device
            self.c4_combined_indices = torch.full(
                (self.num_qo_tokens, combined_topk_width(topk, self.swa_window_size)),
                -1,
                dtype=torch.int32,
                device=device,
            )
            self.c4_combined_lens = torch.empty(
                self.num_qo_tokens, dtype=torch.int32, device=device
            )
        return combine_topk_swa_indices(
            topk_indices=topk_indices,
            query_start_loc=self.query_start_loc,
            seq_lens=self.seq_lens,
            gather_lens=self.swa_gather_lens,
            compressed_base=self.c4_compressed_base,
            swa_base=self.c4_swa_base,
            window_size=self.swa_window_size,
            compress_ratio=4,
            topk=topk,
            out_indices=self.c4_combined_indices,
            out_lens=self.c4_combined_lens,
        )
