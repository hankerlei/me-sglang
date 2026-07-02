"""EAGLE + online c128: deferred state commit via decode replay after verify."""

from __future__ import annotations

from typing import Optional, Tuple, TYPE_CHECKING

import torch

from sglang.jit_kernel.deepseek_v4 import CompressorDecodePlan, compress_fused_norm_rope_inplace
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.c128_online_triton import c128_online_decode_triton
from sglang.srt.layers.attention.nsa.nsa_indexer import rotate_activation
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

if TYPE_CHECKING:
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM


def reset_c128_verify_kv_cache(attn_backend: DeepseekV4AttnBackend) -> None:
    attn_backend.c128_verify_kv_score_by_layer = {}


def cache_c128_verify_kv_score(
    attn_backend: DeepseekV4AttnBackend, layer_id: int, kv_score: torch.Tensor
) -> None:
    if not hasattr(attn_backend, "c128_verify_kv_score_by_layer"):
        attn_backend.c128_verify_kv_score_by_layer = {}
    attn_backend.c128_verify_kv_score_by_layer[layer_id] = kv_score


def _flatten_accept_index_for_replay(
    accept_index: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens_pre_verify: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Flatten EAGLE ``accept_index`` into GPU replay rows without D2H."""
    if accept_index.dim() != 2:
        raise RuntimeError(
            "online c128 EAGLE replay requires 2D accept_index from EAGLE V2; "
            f"got shape={tuple(accept_index.shape)}"
        )
    bs, ncols = accept_index.shape
    device = accept_index.device
    flat = accept_index.reshape(-1)
    valid = flat >= 0
    flat_indices = flat[valid]
    if flat_indices.numel() == 0:
        return None

    req_rows = (
        torch.arange(bs, device=device, dtype=torch.int64)
        .unsqueeze(1)
        .expand(-1, ncols)
        .reshape(-1)[valid]
    )
    valid_2d = accept_index >= 0
    steps = (valid_2d.cumsum(dim=1) - 1).reshape(-1)[valid]
    req_pool_gathered = req_pool_indices[req_rows]
    seq_lens = seq_lens_pre_verify[req_rows] + steps + 1
    return flat_indices, req_pool_gathered, seq_lens


def _online_state_index_batch(
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    swa_page_size = token_to_kv_pool.swa_page_size
    ring_size = token_to_kv_pool.get_ring_size(compress_ratio=128)
    position = (seq_lens - 1).clamp(min=0) // 128 * 128
    loc = req_to_token[req_pool_indices, position]
    swa_loc = token_to_kv_pool.translate_loc_from_full_to_swa(loc)
    swa_pages = swa_loc // swa_page_size
    state_loc = swa_pages * ring_size + swa_loc % ring_size
    # ring_size=1: state_loc is the SWA page index (matches PD state transfer).
    if ring_size == 1:
        return state_loc
    return state_loc // 128


def _store_c128_compressed_kv_batch(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    layer_id: int,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    compressed_kv: torch.Tensor,
) -> None:
    raw_loc = req_to_token[req_pool_indices, seq_lens - 1]
    c128_loc = (raw_loc // 128).to(torch.int32)
    if envs.SGLANG_OPT_USE_FUSED_STORE_CACHE.get():
        token_to_kv_pool.set_extra_key_buffer_fused(
            layer_id=layer_id,
            loc=c128_loc,
            cache_k=compressed_kv,
        )
    else:
        from sglang.srt.layers.attention.dsv4.quant_k_cache import (
            quant_to_nope_fp8_rope_bf16_pack_triton,
        )

        pack = quant_to_nope_fp8_rope_bf16_pack_triton(compressed_kv.bfloat16())
        token_to_kv_pool.set_extra_key_buffer(layer_id, c128_loc, pack)


def _replay_c128_online_decode_batch_for_layer(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    layer_id: int,
    kv_scores: torch.Tensor,
    state_buffer: torch.Tensor,
    ape: torch.Tensor,
    head_dim: int,
    flat_indices: torch.Tensor,
    req_pool_gathered: torch.Tensor,
    seq_lens: torch.Tensor,
    compressor,
) -> None:
    # Online c128 state for a SWA page must be updated in token order. The batched
    # triton launch runs one program per token in parallel, so concurrent accepts
    # within the same 128-chunk race on the same state slot.
    sort_stride = seq_lens.max() + 1
    order = torch.argsort(req_pool_gathered.to(torch.int64) * sort_stride + seq_lens)
    flat_indices = flat_indices[order]
    req_pool_gathered = req_pool_gathered[order]
    seq_lens = seq_lens[order]

    out_buf = kv_scores.new_empty(1, head_dim)
    for i in range(flat_indices.shape[0]):
        state_index = _online_state_index_batch(
            token_to_kv_pool,
            req_to_token,
            req_pool_gathered[i : i + 1],
            seq_lens[i : i + 1],
        )
        c128_online_decode_triton(
            state_buffer,
            kv_scores[flat_indices[i : i + 1]],
            out_buf,
            ape,
            state_index.to(torch.int32),
            seq_lens[i : i + 1].to(torch.int32),
            head_dim,
            disable_state_update=False,
        )
        if int(seq_lens[i].item()) % 128 != 0:
            continue

        kv_out = out_buf.clone()
        rope_plan = CompressorDecodePlan(
            128,
            seq_lens[i : i + 1].to(torch.int32),
        )
        compress_fused_norm_rope_inplace(
            kv_out,
            compressor.norm.weight,
            compressor.norm.variance_epsilon,
            compressor.freqs_cis,
            rope_plan,
        )
        if compressor.rotate:
            kv_out = rotate_activation(kv_out)
        _store_c128_compressed_kv_batch(
            token_to_kv_pool=token_to_kv_pool,
            req_to_token=req_to_token,
            layer_id=layer_id,
            req_pool_indices=req_pool_gathered[i : i + 1],
            seq_lens=seq_lens[i : i + 1],
            compressed_kv=kv_out,
        )


def update_c128_online_state_after_mtp_verify(
    *,
    attn_backend: DeepseekV4AttnBackend,
    model: DeepseekV4ForCausalLM,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    seq_lens_pre_verify: torch.Tensor,
    accept_index: torch.Tensor,
) -> None:
    """Replay online c128 decode updates for accepted verify tokens (topk=1).

    ``accept_index`` has shape ``[bs, spec_steps + 1]`` with global flat rows into
    the cached verify ``kv_score`` tensor (same layout as EAGLE verify output).
    Valid entries are ``>= 0``; ``-1`` marks padding after the last accepted token.
    """
    if not envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get():
        return
    kv_cache = getattr(attn_backend, "c128_verify_kv_score_by_layer", None)
    if not kv_cache:
        return

    batch = _flatten_accept_index_for_replay(
        accept_index, req_pool_indices, seq_lens_pre_verify
    )
    if batch is None:
        reset_c128_verify_kv_cache(attn_backend)
        return
    flat_indices, req_pool_gathered, seq_lens = batch

    token_to_kv_pool = attn_backend.token_to_kv_pool
    assert isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
    head_dim = model.model.config.head_dim

    for layer in model.model.layers:
        mqa = layer.self_attn
        compressor = mqa.compressor
        if compressor is None or compressor.ratio != 128:
            continue
        layer_id = mqa.layer_id
        kv_scores = kv_cache.get(layer_id)
        if kv_scores is None:
            continue

        state_buffer = token_to_kv_pool.get_attention_compress_states(
            layer_id
        ).kv_score_buffer.kv_score
        ape = compressor.ape.view(-1, head_dim)

        _replay_c128_online_decode_batch_for_layer(
            token_to_kv_pool=token_to_kv_pool,
            req_to_token=req_to_token,
            layer_id=layer_id,
            kv_scores=kv_scores,
            state_buffer=state_buffer,
            ape=ape,
            head_dim=head_dim,
            flat_indices=flat_indices,
            req_pool_gathered=req_pool_gathered,
            seq_lens=seq_lens,
            compressor=compressor,
        )

    reset_c128_verify_kv_cache(attn_backend)
