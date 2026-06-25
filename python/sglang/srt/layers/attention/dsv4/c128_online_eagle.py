"""EAGLE + online c128: deferred state commit via decode replay after verify."""

from __future__ import annotations

from typing import List, TYPE_CHECKING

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


def _online_state_index(
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    req_pool_index: int,
    seq_len: int,
) -> int:
    swa_page_size = token_to_kv_pool.swa_page_size
    ring_size = token_to_kv_pool.get_ring_size(compress_ratio=128)
    position = max(seq_len - 1, 0) // 128 * 128
    loc = req_to_token[req_pool_index, position]
    swa_loc = token_to_kv_pool.translate_loc_from_full_to_swa(loc.unsqueeze(0))[0]
    swa_pages = swa_loc // swa_page_size
    state_loc = swa_pages * ring_size + swa_loc % ring_size
    return int((state_loc // 128).item())


def _store_c128_compressed_kv(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    layer_id: int,
    req_pool_index: int,
    seq_len: int,
    compressed_kv: torch.Tensor,
) -> None:
    raw_loc = req_to_token[req_pool_index, seq_len - 1]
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


def update_c128_online_state_after_mtp_verify(
    *,
    attn_backend: DeepseekV4AttnBackend,
    model: DeepseekV4ForCausalLM,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    seq_lens_pre_verify: torch.Tensor,
    accepted_kv_score_indices_per_req_cpu: List[List[int]],
) -> None:
    """Replay online c128 decode updates for accepted verify tokens (topk=1).

    ``accepted_kv_score_indices_per_req_cpu`` must list the global flat rows in
    the cached verify ``kv_score`` tensor (same layout as ``accept_index`` in
    EAGLE verify), in commit order including the bonus token.
    """
    if not envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get():
        return
    kv_cache = getattr(attn_backend, "c128_verify_kv_score_by_layer", None)
    if not kv_cache:
        return

    token_to_kv_pool = attn_backend.token_to_kv_pool
    assert isinstance(token_to_kv_pool, DeepSeekV4TokenToKVPool)
    head_dim = model.model.config.head_dim
    bs = len(accepted_kv_score_indices_per_req_cpu)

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
        out_buf = kv_scores.new_empty(1, head_dim)

        for req_idx in range(bs):
            accepted_flat = accepted_kv_score_indices_per_req_cpu[req_idx]
            if not accepted_flat:
                continue
            req_pool_index = int(req_pool_indices[req_idx].item())
            base_seq = int(seq_lens_pre_verify[req_idx].item())

            for step, flat_idx in enumerate(accepted_flat):
                seq_len = base_seq + step + 1
                state_index = _online_state_index(
                    token_to_kv_pool, req_to_token, req_pool_index, seq_len
                )
                c128_online_decode_triton(
                    state_buffer,
                    kv_scores[flat_idx : flat_idx + 1],
                    out_buf,
                    ape,
                    torch.tensor(
                        [state_index], device=kv_scores.device, dtype=torch.int32
                    ),
                    torch.tensor([seq_len], device=kv_scores.device, dtype=torch.int32),
                    head_dim,
                    disable_state_update=False,
                )
                if seq_len % 128 == 0:
                    kv_out = out_buf[0:1].clone()
                    rope_plan = CompressorDecodePlan(
                        128,
                        torch.tensor([seq_len], device=kv_scores.device, dtype=torch.int32),
                    )
                    compress_fused_norm_rope_inplace(
                        kv_out,
                        compressor.norm.weight,
                        compressor.norm.variance_epsilon,
                        compressor.freqs_cis,
                        rope_plan,
                    )
                    kv_out = rotate_activation(kv_out) if compressor.rotate else kv_out
                    _store_c128_compressed_kv(
                        token_to_kv_pool=token_to_kv_pool,
                        req_to_token=req_to_token,
                        layer_id=layer_id,
                        req_pool_index=req_pool_index,
                        seq_len=seq_len,
                        compressed_kv=kv_out,
                    )

    reset_c128_verify_kv_cache(attn_backend)
