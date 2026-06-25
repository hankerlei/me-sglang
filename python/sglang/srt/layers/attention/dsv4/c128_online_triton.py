"""Triton online c128 decode/prefill — matches c128_online.cuh semantics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _c128_online_decode_kernel(
    kv_score_buffer_ptr,
    kv_score_input_ptr,
    kv_compressed_output_ptr,
    ape_ptr,
    indices_ptr,
    seq_lens_ptr,
    head_dim: tl.constexpr,
    stride_buf_slot,
    stride_input_row,
    stride_out_row,
    stride_ape_row,
    BLOCK: tl.constexpr,
    DISABLE_STATE_UPDATE: tl.constexpr,
):
    batch_id = tl.program_id(0)
    index = tl.load(indices_ptr + batch_id).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + batch_id).to(tl.int64)
    pos_in_chunk = (seq_len - 1) % 128

    offs = tl.arange(0, BLOCK)
    mask = offs < head_dim

    buf_base = kv_score_buffer_ptr + index * stride_buf_slot
    old_max = tl.load(buf_base + offs, mask=mask, other=0.0)
    old_sum = tl.load(buf_base + head_dim + offs, mask=mask, other=0.0)
    old_kv = tl.load(buf_base + 2 * head_dim + offs, mask=mask, other=0.0)

    in_base = kv_score_input_ptr + batch_id * stride_input_row
    new_kv = tl.load(in_base + offs, mask=mask, other=0.0)
    new_score_raw = tl.load(in_base + head_dim + offs, mask=mask, other=0.0)

    bias_base = ape_ptr + pos_in_chunk * stride_ape_row
    bias = tl.load(bias_base + offs, mask=mask, other=0.0)
    new_score = new_score_raw + bias

    new_max_mid = tl.maximum(old_max, new_score)
    old_sum_scaled = old_sum * tl.exp(old_max - new_max_mid)
    new_exp = tl.exp(new_score - new_max_mid)
    new_sum_mid = old_sum_scaled + new_exp
    out_kv_mid = (old_kv * old_sum_scaled + new_kv * new_exp) / new_sum_mid

    out_kv_first = new_kv
    out_max_first = new_score
    out_sum_first = 1.0

    is_mid = pos_in_chunk != 0
    out_kv = tl.where(is_mid, out_kv_mid, out_kv_first)
    out_max = tl.where(is_mid, new_max_mid, out_max_first)
    out_sum = tl.where(is_mid, new_sum_mid, out_sum_first)

    is_emit = pos_in_chunk == 127
    out_base = kv_compressed_output_ptr + batch_id * stride_out_row
    tl.store(out_base + offs, out_kv, mask=mask & is_emit)

    # DISABLE_STATE_UPDATE is tl.constexpr; ~False is -1 in Python and breaks
    # tl.store mask typing. Branch at compile time instead.
    if not DISABLE_STATE_UPDATE:
        is_persist = pos_in_chunk != 127
        tl.store(buf_base + offs, out_max, mask=mask & is_persist)
        tl.store(buf_base + head_dim + offs, out_sum, mask=mask & is_persist)
        tl.store(buf_base + 2 * head_dim + offs, out_kv, mask=mask & is_persist)


def _flatten_online_state_buffer(
    kv_score_buffer: torch.Tensor, head_dim: int
) -> torch.Tensor:
    slot_bytes = head_dim * 3
    if kv_score_buffer.dim() == 3 and kv_score_buffer.shape[-1] == slot_bytes:
        return kv_score_buffer.reshape(-1, slot_bytes)
    if kv_score_buffer.dim() == 2 and kv_score_buffer.shape[-1] == slot_bytes:
        return kv_score_buffer
    raise ValueError(
        f"online c128 decode expects kv_score_buffer with trailing dim {slot_bytes}, "
        f"got shape {tuple(kv_score_buffer.shape)}"
    )


def c128_online_decode_triton(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    kv_compressed_output: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
    *,
    disable_state_update: bool = False,
) -> None:
    batch_size = kv_score_input.shape[0]
    if batch_size == 0:
        return

    kv_score_buffer = _flatten_online_state_buffer(kv_score_buffer, head_dim)
    if kv_score_input.shape != (batch_size, head_dim * 2):
        raise ValueError(
            f"online c128 decode expects kv_score_input [B,{head_dim * 2}], "
            f"got {tuple(kv_score_input.shape)}"
        )
    if ape.shape != (128, head_dim):
        raise ValueError(f"online c128 decode expects ape [128,{head_dim}], got {tuple(ape.shape)}")

    indices = indices.to(torch.int32).contiguous()
    seq_lens = seq_lens.to(torch.int32).contiguous()

    block = triton.next_power_of_2(head_dim)
    grid = (batch_size,)
    _c128_online_decode_kernel[grid](
        kv_score_buffer,
        kv_score_input,
        kv_compressed_output,
        ape,
        indices,
        seq_lens,
        head_dim=head_dim,
        stride_buf_slot=kv_score_buffer.stride(0),
        stride_input_row=kv_score_input.stride(0),
        stride_out_row=kv_compressed_output.stride(0),
        stride_ape_row=ape.stride(0),
        BLOCK=block,
        DISABLE_STATE_UPDATE=disable_state_update,
    )


def _compress_plan_int32_view(plan: torch.Tensor) -> torch.Tensor:
    if plan.dim() != 2 or plan.shape[1] != 16 or plan.dtype != torch.uint8:
        raise ValueError(
            f"online c128 prefill verify expects uint8 plan [N,16], got {tuple(plan.shape)} {plan.dtype}"
        )
    if plan.stride(1) == 1 and plan.stride(0) > 0 and plan.storage_offset() % 4 == 0 and plan.stride(0) % 4 == 0:
        return plan.view(torch.int32).reshape(plan.shape[0], 4)
    return plan.contiguous().view(torch.int32).reshape(-1, 4)


@triton.jit
def _c128_online_prefill_verify_kernel(
    kv_score_buffer_ptr,
    kv_score_input_ptr,
    kv_compressed_output_ptr,
    ape_ptr,
    load_indices_ptr,
    compress_plan_ptr,
    head_dim: tl.constexpr,
    stride_buf_slot,
    stride_input_row,
    stride_out_row,
    stride_ape_row,
    BLOCK: tl.constexpr,
):
    """Online c128 TARGET_VERIFY compress pass: read state, write out only (no buffer write)."""
    plan_id = tl.program_id(0)
    plan_base = compress_plan_ptr + plan_id * 4
    ragged_id = tl.load(plan_base + 0).to(tl.int32)
    if ragged_id == 0xFFFFFFFF:
        return

    batch_id = tl.load(plan_base + 1).to(tl.int64)
    position = tl.load(plan_base + 2).to(tl.int32)
    window_len = tl.load(plan_base + 3).to(tl.int32)

    pos_mod = position % 128
    chunk_offset = pos_mod + 1 - window_len
    segment_start = ragged_id - pos_mod

    offs = tl.arange(0, BLOCK)
    mask = offs < head_dim

    seg_max = tl.full([BLOCK], -1.0e9, tl.float32)
    seg_sum = tl.zeros([BLOCK], tl.float32)
    seg_kv = tl.zeros([BLOCK], tl.float32)

    for j in tl.static_range(128):
        j32 = j
        in_window = (j32 >= chunk_offset) & (j32 < chunk_offset + window_len)
        row = segment_start + j32
        in_base = kv_score_input_ptr + row.to(tl.int64) * stride_input_row
        kv = tl.load(in_base + offs, mask=mask & in_window, other=0.0)
        score_raw = tl.load(in_base + head_dim + offs, mask=mask & in_window, other=0.0)
        bias = tl.load(ape_ptr + j32.to(tl.int64) * stride_ape_row + offs, mask=mask, other=0.0)
        score = score_raw + bias

        new_max = tl.maximum(seg_max, score)
        old_scale = tl.exp(seg_max - new_max)
        new_scale = tl.exp(score - new_max)
        new_sum = seg_sum * old_scale + new_scale
        new_kv = (seg_kv * seg_sum * old_scale + kv * new_scale) / tl.maximum(new_sum, 1e-9)

        seg_max = tl.where(in_window, new_max, seg_max)
        seg_sum = tl.where(in_window, new_sum, seg_sum)
        seg_kv = tl.where(in_window, new_kv, seg_kv)

    do_merge = chunk_offset != 0
    load_index = tl.load(load_indices_ptr + batch_id).to(tl.int64)
    buf_base = kv_score_buffer_ptr + load_index * stride_buf_slot
    old_max = tl.load(buf_base + offs, mask=mask, other=0.0)
    old_sum = tl.load(buf_base + head_dim + offs, mask=mask, other=0.0)
    old_kv = tl.load(buf_base + 2 * head_dim + offs, mask=mask, other=0.0)

    merged_max = tl.maximum(old_max, seg_max)
    old_sum_scaled = old_sum * tl.exp(old_max - merged_max)
    new_sum_scaled = seg_sum * tl.exp(seg_max - merged_max)
    merged_sum = old_sum_scaled + new_sum_scaled
    merged_kv = (old_kv * old_sum_scaled + seg_kv * new_sum_scaled) / tl.maximum(
        merged_sum, 1e-9
    )

    seg_kv = tl.where(do_merge, merged_kv, seg_kv)

    out_base = kv_compressed_output_ptr + ragged_id.to(tl.int64) * stride_out_row
    tl.store(out_base + offs, seg_kv, mask=mask)


def c128_online_prefill_verify_triton(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    kv_compressed_output: torch.Tensor,
    ape: torch.Tensor,
    load_indices: torch.Tensor,
    compress_plan: torch.Tensor,
    head_dim: int,
) -> None:
    num_plans = compress_plan.shape[0]
    if num_plans == 0:
        return

    kv_score_buffer = _flatten_online_state_buffer(kv_score_buffer, head_dim)
    if kv_score_input.shape[1] != head_dim * 2:
        raise ValueError(
            f"online c128 prefill verify expects kv_score_input [*,{head_dim * 2}], "
            f"got {tuple(kv_score_input.shape)}"
        )
    if ape.shape != (128, head_dim):
        raise ValueError(
            f"online c128 prefill verify expects ape [128,{head_dim}], got {tuple(ape.shape)}"
        )

    load_indices = load_indices.to(torch.int32).contiguous()
    plan_i32 = _compress_plan_int32_view(compress_plan).contiguous()

    block = triton.next_power_of_2(head_dim)
    grid = (num_plans,)
    _c128_online_prefill_verify_kernel[grid](
        kv_score_buffer,
        kv_score_input,
        kv_compressed_output,
        ape,
        load_indices,
        plan_i32,
        head_dim=head_dim,
        stride_buf_slot=kv_score_buffer.stride(0),
        stride_input_row=kv_score_input.stride(0),
        stride_out_row=kv_compressed_output.stride(0),
        stride_ape_row=ape.stride(0),
        BLOCK=block,
    )


def compress_online_prefill_verify_forward(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    plan,
    extra_data: torch.Tensor | None,
    out: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Online c128 TARGET_VERIFY prefill: compress pass only (no state write)."""
    load_indices = indices if extra_data is None else extra_data.reshape(-1)
    out.zero_()
    c128_online_prefill_verify_triton(
        kv_score_buffer,
        kv_score_input,
        out,
        ape,
        load_indices,
        plan.compress_plan,
        head_dim,
    )
    return out


@triton.jit
def _c128_online_prefill_write_kernel(
    kv_score_buffer_ptr,
    kv_score_input_ptr,
    ape_ptr,
    load_indices_ptr,
    store_indices_ptr,
    write_plan_ptr,
    head_dim: tl.constexpr,
    stride_buf_slot,
    stride_input_row,
    stride_ape_row,
    BLOCK: tl.constexpr,
):
    """Online c128 prefill write pass: update (max, sum, kv) state, no compressed output."""
    plan_id = tl.program_id(0)
    plan_base = write_plan_ptr + plan_id * 4
    ragged_id = tl.load(plan_base + 0).to(tl.int32)
    if ragged_id == 0xFFFFFFFF:
        return

    batch_id = tl.load(plan_base + 1).to(tl.int64)
    position = tl.load(plan_base + 2).to(tl.int32)
    window_len = tl.load(plan_base + 3).to(tl.int32)

    pos_mod = position % 128
    chunk_offset = pos_mod + 1 - window_len
    segment_start = ragged_id - pos_mod

    offs = tl.arange(0, BLOCK)
    mask = offs < head_dim

    seg_max = tl.full([BLOCK], -1.0e9, tl.float32)
    seg_sum = tl.zeros([BLOCK], tl.float32)
    seg_kv = tl.zeros([BLOCK], tl.float32)

    for j in tl.static_range(128):
        j32 = j
        in_window = (j32 >= chunk_offset) & (j32 < chunk_offset + window_len)
        row = segment_start + j32
        in_base = kv_score_input_ptr + row.to(tl.int64) * stride_input_row
        kv = tl.load(in_base + offs, mask=mask & in_window, other=0.0)
        score_raw = tl.load(in_base + head_dim + offs, mask=mask & in_window, other=0.0)
        bias = tl.load(ape_ptr + j32.to(tl.int64) * stride_ape_row + offs, mask=mask, other=0.0)
        score = score_raw + bias

        new_max = tl.maximum(seg_max, score)
        old_scale = tl.exp(seg_max - new_max)
        new_scale = tl.exp(score - new_max)
        new_sum = seg_sum * old_scale + new_scale
        new_kv = (seg_kv * seg_sum * old_scale + kv * new_scale) / tl.maximum(new_sum, 1e-9)

        seg_max = tl.where(in_window, new_max, seg_max)
        seg_sum = tl.where(in_window, new_sum, seg_sum)
        seg_kv = tl.where(in_window, new_kv, seg_kv)

    do_merge = chunk_offset != 0
    load_index = tl.load(load_indices_ptr + batch_id).to(tl.int64)
    load_base = kv_score_buffer_ptr + load_index * stride_buf_slot
    old_max = tl.load(load_base + offs, mask=mask, other=0.0)
    old_sum = tl.load(load_base + head_dim + offs, mask=mask, other=0.0)
    old_kv = tl.load(load_base + 2 * head_dim + offs, mask=mask, other=0.0)

    merged_max = tl.maximum(old_max, seg_max)
    old_sum_scaled = old_sum * tl.exp(old_max - merged_max)
    new_sum_scaled = seg_sum * tl.exp(seg_max - merged_max)
    merged_sum = old_sum_scaled + new_sum_scaled
    merged_kv = (old_kv * old_sum_scaled + seg_kv * new_sum_scaled) / tl.maximum(
        merged_sum, 1e-9
    )

    out_max = tl.where(do_merge, merged_max, seg_max)
    out_sum = tl.where(do_merge, merged_sum, seg_sum)
    out_kv = tl.where(do_merge, merged_kv, seg_kv)

    store_index = tl.load(store_indices_ptr + batch_id).to(tl.int64)
    store_base = kv_score_buffer_ptr + store_index * stride_buf_slot
    tl.store(store_base + offs, out_max, mask=mask)
    tl.store(store_base + head_dim + offs, out_sum, mask=mask)
    tl.store(store_base + 2 * head_dim + offs, out_kv, mask=mask)


def c128_online_prefill_write_triton(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    load_indices: torch.Tensor,
    store_indices: torch.Tensor,
    write_plan: torch.Tensor,
    head_dim: int,
) -> None:
    num_plans = write_plan.shape[0]
    if num_plans == 0:
        return

    kv_score_buffer = _flatten_online_state_buffer(kv_score_buffer, head_dim)
    load_indices = load_indices.to(torch.int32).contiguous()
    store_indices = store_indices.to(torch.int32).contiguous()
    plan_i32 = _compress_plan_int32_view(write_plan).contiguous()

    block = triton.next_power_of_2(head_dim)
    grid = (num_plans,)
    _c128_online_prefill_write_kernel[grid](
        kv_score_buffer,
        kv_score_input,
        ape,
        load_indices,
        store_indices,
        plan_i32,
        head_dim=head_dim,
        stride_buf_slot=kv_score_buffer.stride(0),
        stride_input_row=kv_score_input.stride(0),
        stride_ape_row=ape.stride(0),
        BLOCK=block,
    )


def compress_online_prefill_forward(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    plan,
    extra_data: torch.Tensor | None,
    out: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Online c128 prefill on MUSA: compress pass then write pass (matches CUDA JIT order)."""
    load_indices = indices if extra_data is None else extra_data.reshape(-1)
    out.zero_()
    c128_online_prefill_verify_triton(
        kv_score_buffer,
        kv_score_input,
        out,
        ape,
        load_indices,
        plan.compress_plan,
        head_dim,
    )
    c128_online_prefill_write_triton(
        kv_score_buffer,
        kv_score_input,
        ape,
        load_indices,
        indices,
        plan.write_plan,
        head_dim,
    )
    return out


def compress_online_decode_forward(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    plan,
    out: torch.Tensor,
    head_dim: int,
    *,
    disable_state_update: bool = False,
) -> torch.Tensor:
    assert plan.compress_ratio == 128 and plan.is_decode
    c128_online_decode_triton(
        kv_score_buffer,
        kv_score_input,
        out,
        ape,
        indices,
        plan.seq_lens,
        head_dim,
        disable_state_update=disable_state_update,
    )
    return out
