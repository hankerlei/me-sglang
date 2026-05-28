import os
from typing import Literal

import torch

from ..kernels.cache_kernels import (
    _tilelang_pack_store_flashmla_cache_kernel,
    _tilelang_pack_store_flashmla_cache_decode_x4_flat_i32_kernel,
    _tilelang_pack_store_flashmla_cache_decode_x4_fp32_kernel,
    _tilelang_pack_store_flashmla_cache_decode_vec2_kernel,
    _tilelang_pack_store_flashmla_cache_decode_x4_kernel,
    _tilelang_pack_store_indexer_cache_kernel,
    _tilelang_pack_store_indexer_cache_decode_x4_kernel,
    _tilelang_pack_store_indexer_cache_prefill_x8_kernel,
    _tilelang_pack_store_flashmla_cache_nv_block_kernel,
    _tilelang_pack_store_flashmla_cache_vector_kernel,
    _tilelang_pack_store_flashmla_cache_c128_kernel,
    _tilelang_pack_store_flashmla_cache_c128_flat_kernel,
    _tilelang_pack_store_flashmla_cache_c128_page_tile_kernel,
    _tilelang_pack_store_flashmla_cache_vector_x4_remap_kernel,
    _tilelang_pack_store_flashmla_cache_vector_x4_tile_fused_kernel,
    _tilelang_pack_store_flashmla_cache_prefill_subwarp16_kernel,
    _tilelang_pack_store_flashmla_cache_warp_col_fused_kernel,
    _tilelang_pack_store_flashmla_cache_warp_token_kernel,
    _tilelang_pack_store_flashmla_cache_warp_col_kernel,
    _tilelang_pack_store_flashmla_cache_warp_col_split_kernel,
    _tilelang_store_flashmla_cache_kernel,
)
from .ops_common import _debug_musa_allow_torch_fallback, _debug_musa_torch_fallback

_FLASHMLA_PACK_IMPL_ENV = "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_PACK_IMPL"
_FLASHMLA_DEFAULT_DECODE_IMPL = "decode_x4"
_FLASHMLA_DECODE_IMPLS = {
    "decode_x4",
    "decode_x4_fp32",
    "decode_x4_i32addr",
    "decode_x4_flat_i32addr",
    "decode_x4_dsa_flags",
    "decode_vec2_nvstyle",
    "decode_vec2_i32addr",
    "decode_vec2_dsa_flags",
    "cpp_nvstyle",
    "nv_block",
}
_FLASHMLA_VECTOR_IMPLS = {
    "vector",
    "vector4",
    "vector4_stg32",
}
_FLASHMLA_VECTOR_X4_IMPLS = {
    "vector_x4_remap",
    "vector_x4_fulltile",
}
_FLASHMLA_C128_CONTIG_IMPLS = {
    "c128_contig",
    "c128_contig_dsa_flags",
    "c128_contig_dsa_full_flags",
}
_FLASHMLA_C128_FLAT_IMPLS = {
    "c128_flat",
    "c128_flat_contig",
    "c128_flat_rope128",
    "c128_flat_packstore",
}
_FLASHMLA_C128_PAGE2_IMPLS = (
    {
        "c128",
        "c128_pair",
        "c128_page_tile",
    }
    | _FLASHMLA_C128_CONTIG_IMPLS
    | _FLASHMLA_C128_FLAT_IMPLS
)
_FLASHMLA_WARP_COL_IMPLS = {
    "warp_col",
    "warp_col_split",
}
_FLASHMLA_PACK_IMPLS = (
    {
        "auto",
        "row",
        "warp_token",
        "warp_col_fused",
        "vector_x4_tile_fused",
    }
    | _FLASHMLA_DECODE_IMPLS
    | _FLASHMLA_VECTOR_IMPLS
    | _FLASHMLA_VECTOR_X4_IMPLS
    | _FLASHMLA_C128_PAGE2_IMPLS
    | _FLASHMLA_WARP_COL_IMPLS
)
_FLASHMLA_PREFILL_SUBWARP16_TOKENS_PER_CTA = 8
_flashmla_x4_auto_disabled_keys = set()
_flashmla_x4_tile_fused_auto_disabled_keys = set()
_flashmla_c128_auto_disabled = False
_flashmla_c128_pair_auto_disabled = False

def _flashmla_env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return int(value)

def _flashmla_auto_tile_fused_min_tokens(page_size: int) -> int:
    # C128 extra cache (page_size=2) and SWA cache (page_size=256) both
    # benefit from the x4 tile-fused path on long-context serving shapes.
    if page_size in {2, 256}:
        default = 8192
    else:
        default = 65536
    return _flashmla_env_int(
        "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_TILE_FUSED_MIN_TOKENS",
        default,
    )

def _flashmla_auto_x4_remap_min_tokens(page_size: int) -> int:
    # If tile-fused is disabled for a shape, remap is still a better fallback
    # for long C128/SWA stores than the generic row/warp-col paths.
    if page_size in {2, 256}:
        default = 8192
    else:
        default = 131072
    return _flashmla_env_int(
        "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_REMAP_MIN_TOKENS",
        default,
    )

def _flashmla_auto_c128_min_tokens() -> int:
    return _flashmla_env_int(
        "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_C128_MIN_TOKENS",
        32768,
    )

def _flashmla_auto_c128_contig_min_tokens() -> int:
    return _flashmla_env_int(
        "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_C128_CONTIG_MIN_TOKENS",
        8192,
    )

def _flashmla_auto_c128_pair_min_tokens() -> int:
    return _flashmla_env_int(
        "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_C128_PAIR_MIN_TOKENS",
        8192,
    )

def _flashmla_auto_decode_max_tokens() -> int:
    return _flashmla_env_int(
        "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_DECODE_MAX_TOKENS",
        128,
    )

def _flashmla_auto_decode_impl() -> str:
    # Keep the auto decode path on the TileLang block-per-token x4 kernel. Its
    # generated MUSA device body matches the native NV-style reference; remaining
    # latency is host/runtime dispatch overhead, not device-code structure.
    impl = os.environ.get(
        "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_DECODE_IMPL",
        _FLASHMLA_DEFAULT_DECODE_IMPL,
    ).strip().lower()
    if impl in {"", "auto", "default"}:
        return _FLASHMLA_DEFAULT_DECODE_IMPL
    if impl not in _FLASHMLA_DECODE_IMPLS:
        _flashmla_trace_dispatch(
            f"decode_auto_invalid_impl impl={impl!r}; fallback={_FLASHMLA_DEFAULT_DECODE_IMPL}"
        )
        return _FLASHMLA_DEFAULT_DECODE_IMPL
    return impl


def _flashmla_auto_decode_fp32_impl(page_size: int) -> str:
    impl = os.environ.get(
        "SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_DECODE_FP32_IMPL",
        "decode_x4_fp32",
    ).strip().lower()
    if impl in {"", "auto", "default"}:
        return "decode_x4_fp32"
    if impl != "decode_x4_fp32":
        _flashmla_trace_dispatch(
            f"decode_auto_invalid_fp32_impl impl={impl!r}; fallback=decode_x4_fp32 page_size={page_size}"
        )
        return "decode_x4_fp32"
    return impl


def _flashmla_trace_dispatch_enabled() -> bool:
    return os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_TRACE_DISPATCH") == "1"


def _flashmla_trace_dispatch(message: str) -> None:
    if _flashmla_trace_dispatch_enabled():
        print(f"FLASHMLA_DISPATCH {message}", flush=True)


def _flashmla_dispatch_context(
    input: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    page_size: int,
    input_dtype: str,
    pack_impl: str,
) -> str:
    return (
        f"pack_impl={pack_impl} dtype={input_dtype} tokens={input.shape[0]} "
        f"input_shape={tuple(input.shape)} input_stride={tuple(input.stride())} "
        f"input_offset={int(input.storage_offset())} input_contig={input.is_contiguous()} "
        f"cache_shape={tuple(cache.shape)} page_size={page_size} "
        f"indices_shape={tuple(indices.shape)} indices_stride={tuple(indices.stride())} "
        f"indices_contig={indices.is_contiguous()}"
    )

def _flashmla_i32_address_safe(input: torch.Tensor, cache: torch.Tensor) -> bool:
    if input.dim() != 2 or input.shape[0] == 0:
        return False
    max_input_offset = int(input.storage_offset()) + (int(input.shape[0]) - 1) * int(input.stride(0)) + 511
    return (
        max_input_offset < (1 << 31)
        and input.untyped_storage().nbytes() // input.element_size() < (1 << 31)
        and cache.numel() < (1 << 31)
    )

def _flashmla_pack_impl() -> str:
    impl = os.environ.get(_FLASHMLA_PACK_IMPL_ENV, "auto").strip().lower()
    if impl in {"", "default"}:
        return "auto"
    if impl not in _FLASHMLA_PACK_IMPLS:
        raise ValueError(
            f"Unsupported {_FLASHMLA_PACK_IMPL_ENV}={impl!r}; "
            f"expected one of {sorted(_FLASHMLA_PACK_IMPLS)}"
        )
    return impl

def _compute_grouped_fp8_scale(value: torch.Tensor, quant_group_size: int) -> torch.Tensor:
    return value.float().reshape(value.shape[0], -1, quant_group_size).abs().amax(dim=-1).clamp(min=1e-4) / 448.0

def _pack_uint8_rows(values: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.reshape(v.shape[0], -1).to(torch.uint8) for v in values], dim=1)

def _flashmla_scale_pow2(value: torch.Tensor) -> torch.Tensor:
    """
    Compute 2^ceil(log2(clamp_min(value, 1e-4))) entirely on GPU.
    Uses bit manipulation for CUDA Graph compatibility.

    For 2^n in IEEE 754 float32:
    - exponent field (bits 23-30) = n + 127 (bias)
    - mantissa field (bits 0-22) = 0
    - sign bit (bit 31) = 0

    So the binary representation is (n + 127) << 23.
    """
    # Clamp, log2, ceil all on GPU
    clamped = torch.clamp_min(value, 1e-4)
    log2_val = torch.log2(clamped)
    ceil_val = torch.ceil(log2_val)

    # Convert to int32 for bit manipulation (ceil_val is always integer)
    n_int = ceil_val.to(torch.int32)

    # Construct IEEE 754 float32 representation of 2^n
    # exponent = n + 127 (float32 bias), shifted to bits 23-30
    exponent_bits = (n_int + 127) << 23

    # View as float32 to get the actual 2^n value
    scale = exponent_bits.view(torch.float32)

    return scale

def _pack_pow2_scales_to_ue8m0(scale_pow2_fp32: torch.Tensor) -> torch.Tensor:
    return (scale_pow2_fp32.contiguous().view(torch.int32) >> 23).to(torch.uint8)

def _pack_flashmla_cache_rows(input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    k_nope, k_rope = input.split([448, 64], dim=-1)
    nope_tiles = k_nope.contiguous().view(-1, 7, 64)
    scale_pow2_fp32 = _flashmla_scale_pow2(nope_tiles.abs().amax(dim=-1).float() / 448.0)
    k_nope_fp8 = (nope_tiles.float() / scale_pow2_fp32.unsqueeze(-1)).to(torch.float8_e4m3fn).view(-1, 448)
    scale_k_nope_ue8m0 = _pack_pow2_scales_to_ue8m0(scale_pow2_fp32)
    return k_nope_fp8, k_rope.to(torch.bfloat16).contiguous(), scale_k_nope_ue8m0

def _try_tilelang_pack_store_indexer_cache_musa(
    input: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    page_size: int,
) -> bool:
    if input.device.type != "musa" or cache.device.type != "musa" or indices.device.type != "musa":
        return False
    if input.device != cache.device or indices.device != cache.device:
        raise NotImplementedError("DeepSeekV4 MUSA indexer fused_store_cache expects input/cache/indices on the same device")
    if input.dtype == torch.float32:
        input_dtype = "float32"
    elif input.dtype == torch.bfloat16:
        input_dtype = "bfloat16"
    else:
        return False
    if input.dim() != 2 or input.shape[-1] != 128 or input.stride(-1) != 1:
        return False
    if cache.dtype != torch.uint8 or cache.dim() != 2 or not cache.is_contiguous():
        return False
    if indices.dtype != torch.int32 or indices.dim() != 1 or indices.shape[0] != input.shape[0]:
        return False
    if not indices.is_contiguous():
        return False
    input_storage = input.as_strided((input.untyped_storage().nbytes() // input.element_size(),), (1,), storage_offset=0)
    # The x4/x8 paths avoid the shared-memory AllReduce used by the legacy
    # prefill kernel. Keep decode on x4; use half-warp/token x8 only for
    # larger prefill rows to avoid decode TPOT regressions.
    use_vectorized_pack = page_size > 0 and cache.shape[1] % 4 == 0
    use_prefill_x8 = use_vectorized_pack and input.shape[0] >= 128
    if use_prefill_x8:
        kernel = _tilelang_pack_store_indexer_cache_prefill_x8_kernel(
            input_dtype,
            cache.shape[1],
            page_size,
        )
        kernel_args = (
            input_storage,
            cache,
            cache.view(torch.uint32),
            indices,
            int(input.storage_offset()),
            int(input.stride(0)),
        )
    elif use_vectorized_pack:
        kernel = _tilelang_pack_store_indexer_cache_decode_x4_kernel(
            input_dtype,
            cache.shape[1],
            page_size,
        )
        kernel_args = (
            input_storage,
            cache,
            cache.view(torch.uint32),
            indices,
            int(input.storage_offset()),
            int(input.stride(0)),
        )
    else:
        kernel = _tilelang_pack_store_indexer_cache_kernel(
            input_dtype,
            cache.shape[1],
            page_size,
            threads=128,
        )
        kernel_args = (
            input_storage,
            cache,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.uint32),
            indices,
            int(input.storage_offset()),
            int(input.stride(0)),
        )
    try:
        kernel(*kernel_args)
    except Exception:
        return False
    return True

def _tilelang_pack_store_flashmla_cache_musa(
    input: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    page_size: int,
) -> bool:
    # The bf16 warp-column path uses warp-level max reduction for each 64-wide
    # NoPE tile; keep the row-wise path as a compatibility fallback.
    if input.device.type != "musa" or cache.device.type != "musa" or indices.device.type != "musa":
        return False
    if input.device != cache.device or indices.device != cache.device:
        raise NotImplementedError("DeepSeekV4 MUSA flashmla fused_store_cache expects input/cache/indices on the same device")
    if input.dtype == torch.float32:
        input_dtype = "float32"
    elif input.dtype == torch.bfloat16:
        input_dtype = "bfloat16"
    else:
        return False
    if input.dim() != 2 or input.shape[-1] != 512:
        return False
    if cache.dtype != torch.uint8 or cache.dim() != 2 or not cache.is_contiguous():
        return False
    if indices.dtype != torch.int32 or indices.dim() != 1 or indices.shape[0] != input.shape[0]:
        return False
    if not indices.is_contiguous():
        return False
    if input.stride(-1) != 1:
        return False
    input_storage = input.as_strided((input.untyped_storage().nbytes() // input.element_size(),), (1,), storage_offset=0)
    # bf16 uses one row per lane. A 128-thread launch with blk_m=64 lowers to
    # threadIdx.x & 63 plus a half-block guard, wasting half the block on MUSA.
    threads = 64 if input_dtype == "bfloat16" else (256 if input.shape[0] >= 8192 else 128)
    blk_m = 64
    input_base_offset = int(input.storage_offset())
    input_row_stride = int(input.stride(0))
    rope_128_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_BF16_ROPE_128")
    rope_store_128_aligned = (
        input_dtype == "bfloat16"
        and (input_base_offset + 448) % 8 == 0
        and input_row_stride % 8 == 0
    )
    # Hardware supports 128-bit bf16 rope stores. On the current TileLang MUSA
    # image this helps large FlashMLA pack/store shapes, but it regresses small
    # 8K/32K-token shapes and older TileLang builds may fail to lower ldg128/stg128.
    rope_store_128 = rope_store_128_aligned and (
        rope_128_env == "1" or (rope_128_env != "0" and input.shape[0] >= 65536)
    )
    pack_impl = _flashmla_pack_impl()
    if input_dtype != "bfloat16" and pack_impl not in {"auto", "row", "warp_col", "decode_x4_fp32"}:
        raise NotImplementedError(
            f"{_FLASHMLA_PACK_IMPL_ENV}={pack_impl!r} is only supported for bf16 FlashMLA input "
            "or the fp32 auto/row/warp_col/decode_x4_fp32 paths"
        )
    if pack_impl in _FLASHMLA_C128_PAGE2_IMPLS and page_size != 2:
        raise NotImplementedError(
            f"{_FLASHMLA_PACK_IMPL_ENV}={pack_impl!r} requires FlashMLA page_size=2, got {page_size}"
        )
    def run_decode_impl(decode_impl: str) -> bool:
        if decode_impl == "decode_x4_fp32":
            if input_dtype != "float32":
                raise NotImplementedError(
                    f"FlashMLA decode impl {decode_impl!r} is only supported for fp32 input"
                )
            if not input.is_contiguous():
                raise NotImplementedError(
                    f"FlashMLA decode impl {decode_impl!r} requires contiguous input"
                )
            if page_size not in {2, 64}:
                raise NotImplementedError(
                    f"FlashMLA decode impl {decode_impl!r} is only enabled for page_size=2/64"
                )
            decode_x4_fp32_kernel = _tilelang_pack_store_flashmla_cache_decode_x4_fp32_kernel(
                cache.shape[1],
                page_size,
                input_base_offset,
                input_row_stride,
            )
            decode_x4_fp32_kernel(
                input_storage,
                cache,
                cache.view(torch.uint32),
                indices,
            )
            return True
        if input_dtype != "bfloat16":
            raise NotImplementedError(
                f"FlashMLA decode impl {decode_impl!r} is only supported for bf16 input"
            )
        if not input.is_contiguous():
            raise NotImplementedError(
                f"FlashMLA decode impl {decode_impl!r} requires contiguous input"
            )
        if decode_impl == "cpp_nvstyle":
            try:
                import sgl_kernel  # noqa: F401

                torch.ops.sgl_kernel.musa_flashmla_pack_store_cache(
                    input,
                    cache,
                    indices,
                    int(page_size),
                )
            except (AttributeError, RuntimeError) as exc:
                if pack_impl == "cpp_nvstyle":
                    raise
                _flashmla_trace_dispatch(f"cpp_nvstyle_fallback reason={exc}")
                return run_decode_impl("decode_x4")
            return True
        use_i32_addresses = decode_impl in {
            "decode_x4_i32addr",
            "decode_x4_flat_i32addr",
            "decode_vec2_i32addr",
        }
        if use_i32_addresses and not _flashmla_i32_address_safe(input, cache):
            _flashmla_trace_dispatch(
                f"decode_i32addr_fallback impl={decode_impl} tokens={input.shape[0]} "
                f"page_size={page_size} cache_numel={cache.numel()}"
            )
            decode_impl = "decode_vec2_nvstyle" if decode_impl == "decode_vec2_i32addr" else "decode_x4"
            use_i32_addresses = False
        dsa_compile_flags = "dsa" if decode_impl in {"decode_x4_dsa_flags", "decode_vec2_dsa_flags"} else "0"
        if decode_impl == "decode_x4_flat_i32addr":
            decode_x4_flat_i32_kernel = _tilelang_pack_store_flashmla_cache_decode_x4_flat_i32_kernel(
                cache.shape[1],
                page_size,
                input_base_offset,
                input_row_stride,
            )
            decode_x4_flat_i32_kernel(
                input_storage,
                cache.view(torch.uint8).flatten(),
                cache.view(torch.uint32).flatten(),
                indices,
            )
            return True
        if decode_impl.startswith("decode_x4"):
            decode_x4_kernel = _tilelang_pack_store_flashmla_cache_decode_x4_kernel(
                cache.shape[1],
                page_size,
                input_base_offset,
                input_row_stride,
                use_i32_addresses=use_i32_addresses,
                dsa_compile_flags=dsa_compile_flags,
            )
            decode_x4_kernel(
                input_storage,
                cache,
                cache.view(torch.uint32),
                indices,
            )
            return True
        if decode_impl.startswith("decode_vec2"):
            decode_vec2_kernel = _tilelang_pack_store_flashmla_cache_decode_vec2_kernel(
                cache.shape[1],
                page_size,
                input_base_offset,
                input_row_stride,
                use_i32_addresses=use_i32_addresses,
                dsa_compile_flags=dsa_compile_flags,
            )
            decode_vec2_kernel(
                input_storage,
                cache,
                cache.view(torch.float8_e4m3fn),
                cache.view(torch.uint32),
                indices,
            )
            return True
        if decode_impl == "nv_block":
            nv_block_kernel = _tilelang_pack_store_flashmla_cache_nv_block_kernel(
                cache.shape[1],
                page_size,
                input_base_offset,
                input_row_stride,
            )
            nv_block_kernel(
                input_storage,
                cache,
                cache.view(torch.float8_e4m3fn),
                cache.view(torch.uint32),
                indices,
            )
            return True
        raise ValueError(
            "Unsupported FlashMLA decode impl="
            f"{decode_impl!r}; expected one of {sorted(_FLASHMLA_DECODE_IMPLS)}"
        )

    if pack_impl in _FLASHMLA_DECODE_IMPLS:
        run_decode_impl(pack_impl)
        return True

    decode_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_DECODE", "auto")
    fp32_decode_supported = input_dtype == "float32" and page_size in {2, 64}
    dtype_decode_supported = input_dtype == "bfloat16" or fp32_decode_supported
    decode_reasons = []
    if pack_impl != "auto":
        decode_reasons.append(f"pack_impl={pack_impl}")
    if input_dtype == "float32" and page_size not in {2, 64}:
        decode_reasons.append(f"fp32_page_size={page_size}")
    elif not dtype_decode_supported:
        decode_reasons.append(f"dtype={input_dtype}")
    if not input.is_contiguous():
        decode_reasons.append(f"input_not_contiguous_stride={tuple(input.stride())}")
    if decode_env in {"0", "false", "False"}:
        decode_reasons.append(f"decode_env={decode_env}")
    decode_max_tokens = _flashmla_auto_decode_max_tokens()
    if input.shape[0] > decode_max_tokens:
        decode_reasons.append(f"tokens>{decode_max_tokens}")
    auto_decode = (
        pack_impl == "auto"
        and dtype_decode_supported
        and input.is_contiguous()
        and decode_env not in {"0", "false", "False"}
        and input.shape[0] <= decode_max_tokens
    )
    if auto_decode:
        decode_impl = (
            _flashmla_auto_decode_fp32_impl(page_size)
            if input_dtype == "float32"
            else _flashmla_auto_decode_impl()
        )
        if _flashmla_trace_dispatch_enabled():
            _flashmla_trace_dispatch(
                f"path=decode_auto impl={decode_impl} "
                f"{_flashmla_dispatch_context(input, cache, indices, page_size, input_dtype, pack_impl)}"
            )
        run_decode_impl(decode_impl)
        return True
    if _flashmla_trace_dispatch_enabled():
        _flashmla_trace_dispatch(
            f"path=decode_auto_skip reasons={decode_reasons} "
            f"{_flashmla_dispatch_context(input, cache, indices, page_size, input_dtype, pack_impl)}"
        )
    prefill_tokens_per_cta = _FLASHMLA_PREFILL_SUBWARP16_TOKENS_PER_CTA
    use_prefill_subwarp16 = (
        pack_impl == "auto"
        and input.shape[0] >= 128
        and page_size > 0
        and cache.shape[1] % 4 == 0
        and input_dtype in {"bfloat16", "float32"}
    )
    if use_prefill_subwarp16:
        if _flashmla_trace_dispatch_enabled():
            _flashmla_trace_dispatch(
                f"path=prefill_subwarp16_x{prefill_tokens_per_cta} "
                f"{_flashmla_dispatch_context(input, cache, indices, page_size, input_dtype, pack_impl)}"
            )
        prefill_kernel = _tilelang_pack_store_flashmla_cache_prefill_subwarp16_kernel(
            input_dtype,
            cache.shape[1],
            page_size,
            tokens_per_cta=prefill_tokens_per_cta,
            full_tiles=(input.shape[0] % prefill_tokens_per_cta == 0),
        )
        try:
            prefill_kernel(
                input_storage,
                cache,
                cache.view(torch.uint32),
                indices,
                int(input_base_offset),
                int(input_row_stride),
            )
            return True
        except Exception as exc:
            if _flashmla_trace_dispatch_enabled():
                _flashmla_trace_dispatch(
                    f"prefill_subwarp16_fallback reason={type(exc).__name__}: {exc}"
                )
            pass
    if pack_impl == "warp_token":
        warp_token_kernel = _tilelang_pack_store_flashmla_cache_warp_token_kernel(
            cache.shape[1],
            page_size,
            tokens_per_block=8,
            full_tiles=(input.shape[0] % 8 == 0),
        )
        warp_token_kernel(
            input[:, :448],
            input[:, 448:],
            cache,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.uint32),
            indices,
        )
        return True
    if pack_impl == "warp_col_fused":
        fused_tokens_per_warp_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FUSED_TPW", "8")
        fused_tokens_per_warp = int(fused_tokens_per_warp_env) if fused_tokens_per_warp_env.strip() else 8
        warp_col_fused_kernel = _tilelang_pack_store_flashmla_cache_warp_col_fused_kernel(
            cache.shape[1],
            page_size,
            tokens_per_warp=fused_tokens_per_warp,
            rope_store_128=False,
            full_tiles=(input.shape[0] % (8 * fused_tokens_per_warp) == 0),
        )
        warp_col_fused_kernel(
            input[:, :448],
            input[:, 448:],
            cache,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.uint32),
            indices,
        )
        return True
    col_store_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_COL_STORE")
    vector_pack_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_VECTOR_PACK", "auto")
    vector_pack = vector_pack_env == "1" or (
        vector_pack_env == "auto" and input_dtype == "bfloat16" and input.shape[0] >= 32768
    )
    fp8x4_remap_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_REMAP", "auto")
    force_vector = pack_impl in _FLASHMLA_VECTOR_IMPLS
    force_vector_x4 = pack_impl in _FLASHMLA_VECTOR_X4_IMPLS
    force_vector_x4_tile_fused = pack_impl == "vector_x4_tile_fused"
    auto_vector = pack_impl == "auto" and input_dtype == "bfloat16" and col_store_env != "0" and vector_pack
    global _flashmla_c128_auto_disabled, _flashmla_c128_pair_auto_disabled
    c128_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_C128", "auto")
    c128_contig_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_C128_CONTIG", "0")
    c128_pair_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_C128_PAIR", "0")
    # The even-base variant removes loc&1 from the hot path. Keep it explicitly
    # opt-in because real cache indices are not guaranteed to start on page offset 0.
    c128_pair_assume_even = (
        os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_C128_PAIR_ASSUME_EVEN_BASE", "0")
        in {"1", "true", "True"}
    )
    force_c128 = pack_impl == "c128"
    force_c128_contig = pack_impl in _FLASHMLA_C128_CONTIG_IMPLS
    force_c128_pair = pack_impl == "c128_pair"
    force_c128_page_tile = pack_impl == "c128_page_tile"
    if force_c128_page_tile:
        _flashmla_trace_dispatch(
            f"c128_page_tile pack_impl={pack_impl} dtype={input_dtype} tokens={input.shape[0]} "
            f"page_size={page_size}"
        )
        c128_page_tile_kernel = _tilelang_pack_store_flashmla_cache_c128_page_tile_kernel(
            cache.shape[1],
            full_tiles=(input.shape[0] % 8 == 0),
        )
        c128_page_tile_kernel(
            input[:, :448],
            input[:, 448:],
            cache,
            cache.view(torch.uint32),
            indices,
        )
        return True
    force_c128_flat = pack_impl in _FLASHMLA_C128_FLAT_IMPLS
    if force_c128_flat:
        flat_rope128 = pack_impl == "c128_flat_rope128"
        flat_contiguous = pack_impl != "c128_flat"
        if flat_rope128 and not rope_store_128_aligned:
            raise NotImplementedError(
                f"{_FLASHMLA_PACK_IMPL_ENV}={pack_impl!r} requires aligned bf16 RoPE storage, "
                f"input_base_offset={input_base_offset} input_row_stride={input_row_stride}"
            )
        _flashmla_trace_dispatch(
            f"{pack_impl} dtype={input_dtype} tokens={input.shape[0]} page_size={page_size} "
            f"contiguous_indices={flat_contiguous} rope128={flat_rope128}"
        )
        c128_flat_kernel = _tilelang_pack_store_flashmla_cache_c128_flat_kernel(
            cache.shape[1],
            input_base_offset,
            contiguous_indices=flat_contiguous,
            rope_store_128=flat_rope128,
            packstore_variant=(pack_impl == "c128_flat_packstore"),
            full_tiles=(input.shape[0] % 8 == 0),
        )
        c128_flat_kernel(
            input_storage,
            input[:, :448],
            input[:, 448:],
            cache.view(torch.uint8).flatten(),
            cache.view(torch.uint32).flatten(),
            indices,
        )
        return True
    auto_c128_pair = (
        pack_impl == "auto"
        and input_dtype == "bfloat16"
        and page_size == 2
        and col_store_env != "0"
        and c128_pair_env not in {"0", "false", "False"}
        and not _flashmla_c128_pair_auto_disabled
        and (
            c128_pair_env == "1"
            or (
                c128_pair_env in {"", "auto", "Auto", "AUTO"}
                and input.shape[0] >= _flashmla_auto_c128_pair_min_tokens()
            )
        )
    )
    if force_c128_pair or auto_c128_pair:
        _flashmla_trace_dispatch(
            f"c128_pair pack_impl={pack_impl} dtype={input_dtype} tokens={input.shape[0]} "
            f"page_size={page_size} assume_even_base={c128_pair_assume_even}"
        )
        c128_pair_kernel = _tilelang_pack_store_flashmla_cache_c128_kernel(
            cache.shape[1],
            contiguous_indices=True,
            pair_pages=True,
            assume_even_base=c128_pair_assume_even,
            full_tiles=(input.shape[0] % 8 == 0),
        )
        try:
            c128_pair_kernel(
                input[:, :448],
                input[:, 448:],
                cache,
                cache.view(torch.uint32),
                indices,
            )
            return True
        except Exception:
            if force_c128_pair or c128_pair_env == "1":
                raise
            _flashmla_c128_pair_auto_disabled = True
    auto_c128_contig = (
        pack_impl == "auto"
        and input_dtype == "bfloat16"
        and page_size == 2
        and col_store_env != "0"
        and c128_contig_env not in {"0", "false", "False"}
        and (
            c128_contig_env == "1"
            or (
                c128_contig_env in {"", "auto", "Auto", "AUTO"}
                and input.shape[0] >= _flashmla_auto_c128_contig_min_tokens()
            )
        )
    )
    if force_c128_contig or auto_c128_contig:
        c128_dsa_compile_flags = (
            "dsa_full"
            if pack_impl == "c128_contig_dsa_full_flags"
            else ("dsa" if pack_impl == "c128_contig_dsa_flags" else "0")
        )
        _flashmla_trace_dispatch(
            f"c128_contig pack_impl={pack_impl} dtype={input_dtype} tokens={input.shape[0]} "
            f"page_size={page_size} dsa_compile_flags={c128_dsa_compile_flags}"
        )
        c128_contig_kernel = _tilelang_pack_store_flashmla_cache_c128_kernel(
            cache.shape[1],
            contiguous_indices=True,
            full_tiles=(input.shape[0] % 8 == 0),
            dsa_compile_flags=c128_dsa_compile_flags,
        )
        c128_contig_kernel(
            input[:, :448],
            input[:, 448:],
            cache,
            cache.view(torch.uint32),
            indices,
        )
        return True
    auto_c128 = (
        pack_impl == "auto"
        and input_dtype == "bfloat16"
        and page_size == 2
        and col_store_env != "0"
        and c128_env not in {"0", "false", "False"}
        and not _flashmla_c128_auto_disabled
        and (
            c128_env == "1"
            or (
                c128_env in {"", "auto", "Auto", "AUTO"}
                and input.shape[0] >= _flashmla_auto_c128_min_tokens()
            )
        )
    )
    if force_c128 or auto_c128:
        _flashmla_trace_dispatch(
            f"c128 pack_impl={pack_impl} dtype={input_dtype} tokens={input.shape[0]} "
            f"page_size={page_size}"
        )
        c128_kernel = _tilelang_pack_store_flashmla_cache_c128_kernel(
            cache.shape[1],
            contiguous_indices=False,
            full_tiles=(input.shape[0] % 8 == 0),
        )
        try:
            c128_kernel(
                input[:, :448],
                input[:, 448:],
                cache,
                cache.view(torch.uint32),
                indices,
            )
            return True
        except Exception:
            if force_c128 or c128_env == "1":
                raise
            _flashmla_c128_auto_disabled = True
    tile_fused_disable_key = (
        page_size,
        input_dtype,
        input_base_offset % 8,
        input_row_stride % 8,
        rope_store_128_aligned,
    )
    x4_remap_disable_key = (
        page_size,
        input_dtype,
    )
    fp8x4_tile_fused_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_TILE_FUSED", "auto")
    auto_vector_x4_tile_fused = (
        auto_vector
        and tile_fused_disable_key not in _flashmla_x4_tile_fused_auto_disabled_keys
        and fp8x4_tile_fused_env not in {"0", "false", "False"}
        and (
            fp8x4_tile_fused_env == "1"
            or (
                fp8x4_tile_fused_env in {"", "auto", "Auto", "AUTO"}
                and input.shape[0] >= _flashmla_auto_tile_fused_min_tokens(page_size)
            )
        )
    )
    if force_vector_x4_tile_fused or auto_vector_x4_tile_fused:
        _flashmla_trace_dispatch(
            f"vector_x4_tile_fused pack_impl={pack_impl} dtype={input_dtype} "
            f"tokens={input.shape[0]} page_size={page_size}"
        )
        fp8x4_warps_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_WARPS", "auto")
        if fp8x4_warps_env in {"", "auto", "Auto", "AUTO"}:
            fp8x4_warps = 4
        else:
            fp8x4_warps = int(fp8x4_warps_env)
        fp8x4_tphw_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_TPHW", "auto")
        if fp8x4_tphw_env in {"", "auto", "Auto", "AUTO"}:
            fp8x4_tokens_per_half_warp = 1
        else:
            fp8x4_tokens_per_half_warp = int(fp8x4_tphw_env)
        fp8x4_blk_m = fp8x4_warps * fp8x4_tokens_per_half_warp * 2
        fp8x4_rope128_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_ROPE128", "0")
        fp8x4_rope_store_128 = (
            fp8x4_rope128_env == "1"
            and rope_store_128_aligned
            and page_size == 64
        )
        vector_x4_tile_fused_kernel = _tilelang_pack_store_flashmla_cache_vector_x4_tile_fused_kernel(
            cache.shape[1],
            page_size,
            input_base_offset,
            tokens_per_half_warp=fp8x4_tokens_per_half_warp,
            warps=fp8x4_warps,
            rope_store_128=fp8x4_rope_store_128,
            full_tiles=(input.shape[0] % fp8x4_blk_m == 0),
        )
        try:
            vector_x4_tile_fused_kernel(
                input_storage,
                input[:, :448],
                input[:, 448:],
                cache,
                cache.view(torch.uint32),
                indices,
            )
            return True
        except Exception:
            if force_vector_x4_tile_fused or fp8x4_tile_fused_env == "1":
                raise
            _flashmla_x4_tile_fused_auto_disabled_keys.add(tile_fused_disable_key)
    if force_vector_x4 or (auto_vector and x4_remap_disable_key not in _flashmla_x4_auto_disabled_keys):
        fp8x4_remap = (
            force_vector_x4
            or fp8x4_remap_env == "1"
            or (
                fp8x4_remap_env in {"", "auto", "Auto", "AUTO"}
                and input.shape[0] >= _flashmla_auto_x4_remap_min_tokens(page_size)
            )
        )
        if fp8x4_remap:
            _flashmla_trace_dispatch(
                f"vector_x4_remap pack_impl={pack_impl} dtype={input_dtype} "
                f"tokens={input.shape[0]} page_size={page_size}"
            )
            fp8x4_reduce_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_REDUCE", "shuffle")
            fp8x4_warps_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_WARPS", "auto")
            if fp8x4_warps_env in {"", "auto", "Auto", "AUTO"}:
                fp8x4_warps = 8
            else:
                fp8x4_warps = int(fp8x4_warps_env)
            fp8x4_tphw_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP8X4_TPHW", "auto")
            if fp8x4_tphw_env in {"", "auto", "Auto", "AUTO"}:
                fp8x4_tokens_per_half_warp = 4
            else:
                fp8x4_tokens_per_half_warp = int(fp8x4_tphw_env)
            fp8x4_blk_m = fp8x4_warps * fp8x4_tokens_per_half_warp * 2
            fp8x4_full_tiles = (
                pack_impl in {"auto", "vector_x4_fulltile"} and input.shape[0] % fp8x4_blk_m == 0
            )
            vector_x4_remap_kernel = _tilelang_pack_store_flashmla_cache_vector_x4_remap_kernel(
                cache.shape[1],
                page_size,
                tokens_per_half_warp=fp8x4_tokens_per_half_warp,
                warps=fp8x4_warps,
                use_shuffle_reduce=fp8x4_reduce_env not in {"shared", "0", "false", "False"},
                full_tiles=fp8x4_full_tiles,
            )
            try:
                vector_x4_remap_kernel(
                    input[:, :448],
                    input[:, 448:],
                    cache,
                    cache.view(torch.float8_e4m3fn),
                    cache.view(torch.uint32),
                    indices,
                )
                return True
            except Exception:
                if force_vector_x4 or fp8x4_remap_env == "1":
                    raise
                _flashmla_x4_auto_disabled_keys.add(x4_remap_disable_key)
        if force_vector_x4:
            raise NotImplementedError(
                f"{_FLASHMLA_PACK_IMPL_ENV}={pack_impl!r} requires the bf16 vector_x4_remap TileLang path"
            )
    use_vector_fallback = auto_vector and (
        vector_pack_env == "1" or fp8x4_remap_env in {"0", "false", "False"} and input.shape[0] < 32768
    )
    if force_vector or use_vector_fallback:
        _flashmla_trace_dispatch(
            f"vector pack_impl={pack_impl} dtype={input_dtype} "
            f"tokens={input.shape[0]} page_size={page_size}"
        )
        vector_tokens_per_warp_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_VECTOR_TPW", "auto")
        if vector_tokens_per_warp_env in {"", "auto", "Auto", "AUTO"}:
            vector_tokens_per_warp = 16 if input.shape[0] >= 131072 else 8
        else:
            vector_tokens_per_warp = int(vector_tokens_per_warp_env)
        vector_warps_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_VECTOR_WARPS", "auto")
        if vector_warps_env in {"", "auto", "Auto", "AUTO"}:
            vector_warps = 4
        else:
            vector_warps = int(vector_warps_env)
        vector_kernel = _tilelang_pack_store_flashmla_cache_vector_kernel(
            cache.shape[1],
            page_size,
            vector_elems=4 if pack_impl in {"vector4", "vector4_stg32"} else 2,
            tokens_per_warp=vector_tokens_per_warp,
            warps=vector_warps,
            use_stg32=(pack_impl == "vector4_stg32"),
            full_tiles=(input.shape[0] % (vector_warps * vector_tokens_per_warp) == 0),
        )
        vector_kernel(
            input[:, :448],
            input[:, 448:],
            cache,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.uint32),
            indices,
        )
        return True
    fused_col_store_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FUSED_TENSOR", "auto")
    auto_fused_col_store = (
        pack_impl == "auto"
        and fused_col_store_env != "0"
        and col_store_env != "0"
        and input_dtype == "bfloat16"
        and input.shape[0] >= 131072
    )
    if auto_fused_col_store:
        _flashmla_trace_dispatch(
            f"warp_col_fused_auto dtype={input_dtype} tokens={input.shape[0]} "
            f"page_size={page_size}"
        )
        warp_col_fused_kernel = _tilelang_pack_store_flashmla_cache_warp_col_fused_kernel(
            cache.shape[1],
            page_size,
            tokens_per_warp=8,
            rope_store_128=False,
            full_tiles=(input.shape[0] % 64 == 0),
        )
        warp_col_fused_kernel(
            input[:, :448],
            input[:, 448:],
            cache,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.uint32),
            indices,
        )
        return True
    split_col_store_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_SPLIT_TENSOR")
    split_col_store = (
        pack_impl == "warp_col_split"
        or split_col_store_env == "1"
        or (pack_impl == "auto" and split_col_store_env != "0" and input.shape[0] >= 32768)
    )
    force_warp_col = pack_impl in _FLASHMLA_WARP_COL_IMPLS
    fp32_warp_col_env = os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_FLASHMLA_FP32_WARP_COL", "auto")
    auto_warp_col = pack_impl == "auto" and col_store_env != "0" and input.is_contiguous() and (
        input_dtype == "bfloat16"
        or (
            input_dtype == "float32"
            and fp32_warp_col_env not in {"0", "false", "False"}
        )
    )
    if force_warp_col or auto_warp_col:
        try:
            if input_dtype == "bfloat16" and split_col_store:
                _flashmla_trace_dispatch(
                    f"warp_col_split pack_impl={pack_impl} dtype={input_dtype} "
                    f"tokens={input.shape[0]} page_size={page_size}"
                )
                col_kernel = _tilelang_pack_store_flashmla_cache_warp_col_split_kernel(
                    cache.shape[1],
                    page_size,
                    rope_store_128=False,
                    full_tiles=(input.shape[0] % 64 == 0),
                )
                col_kernel(
                    input[:, :448],
                    input[:, 448:],
                    cache,
                    cache.view(torch.float8_e4m3fn),
                    cache.view(torch.uint32),
                    indices,
                )
            else:
                if _flashmla_trace_dispatch_enabled():
                    _flashmla_trace_dispatch(
                        f"path=warp_col "
                        f"{_flashmla_dispatch_context(input, cache, indices, page_size, input_dtype, pack_impl)}"
                    )
                col_kernel = _tilelang_pack_store_flashmla_cache_warp_col_kernel(
                    input_dtype,
                    cache.shape[1],
                    page_size,
                    input_base_offset,
                    input_row_stride,
                    rope_store_128=rope_store_128 if input_dtype == "bfloat16" else False,
                    full_tiles=(input.shape[0] % 64 == 0),
                )
                col_kernel(
                    input_storage,
                    cache,
                    cache.view(torch.float8_e4m3fn),
                    cache.view(torch.uint32),
                    indices,
                )
            return True
        except Exception:
            if force_warp_col or col_store_env in {"1", "warp"}:
                raise
    _flashmla_trace_dispatch(
        f"row pack_impl={pack_impl} dtype={input_dtype} tokens={input.shape[0]} "
        f"page_size={page_size}"
    )
    kernel = _tilelang_pack_store_flashmla_cache_kernel(
        input_dtype,
        cache.shape[1],
        page_size,
        input_base_offset,
        input_row_stride,
        threads=threads,
        blk_m=blk_m,
        rope_store_128=rope_store_128,
        full_tiles=(input.shape[0] % blk_m == 0),
    )
    try:
        kernel(
            input_storage,
            cache,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.bfloat16),
            cache.view(torch.uint32),
            indices,
        )
    except Exception:
        if not rope_store_128 or rope_128_env == "1":
            raise
        fallback_kernel = _tilelang_pack_store_flashmla_cache_kernel(
            input_dtype,
            cache.shape[1],
            page_size,
            input_base_offset,
            input_row_stride,
            threads=threads,
            blk_m=blk_m,
            rope_store_128=False,
            full_tiles=(input.shape[0] % blk_m == 0),
        )
        fallback_kernel(
            input_storage,
            cache,
            cache.view(torch.float8_e4m3fn),
            cache.view(torch.bfloat16),
            cache.view(torch.uint32),
            indices,
        )
    return True

def _try_tilelang_store_flashmla_cache_musa(
    cache: torch.Tensor,
    indices: torch.Tensor,
    k_nope_fp8: torch.Tensor,
    k_rope_bf16: torch.Tensor,
    scale_k_nope_ue8m0: torch.Tensor,
    page_size: int,
) -> bool:
    if cache.device.type != "musa" or cache.dtype != torch.uint8 or not cache.is_contiguous():
        return False
    if indices.device != cache.device or indices.dtype != torch.int32 or indices.dim() != 1:
        return False
    if k_nope_fp8.device != cache.device or k_nope_fp8.dtype != torch.float8_e4m3fn:
        return False
    if k_rope_bf16.device != cache.device or k_rope_bf16.dtype != torch.bfloat16:
        return False
    if scale_k_nope_ue8m0.device != cache.device or scale_k_nope_ue8m0.dtype != torch.uint8:
        return False
    if k_nope_fp8.shape != (indices.shape[0], 448):
        return False
    if k_rope_bf16.shape != (indices.shape[0], 64):
        return False
    if scale_k_nope_ue8m0.shape != (indices.shape[0], 7):
        return False
    try:
        kernel = _tilelang_store_flashmla_cache_kernel(
            cache.shape[1],
            page_size,
            full_tiles=(indices.shape[0] % 64 == 0),
        )
        kernel(
            cache,
            cache.view(torch.bfloat16),
            indices.contiguous(),
            k_nope_fp8.contiguous().view(torch.uint8),
            k_rope_bf16.contiguous(),
            scale_k_nope_ue8m0.contiguous(),
        )
    except Exception:
        return False
    return True

def _store_flashmla_cache_rows(
    cache: torch.Tensor,
    indices: torch.Tensor,
    k_nope_fp8: torch.Tensor,
    k_rope_bf16: torch.Tensor,
    scale_k_nope_ue8m0: torch.Tensor,
    page_size: int,
) -> None:
    nope_dim = k_nope_fp8.shape[1]
    rope_dim = k_rope_bf16.shape[1]
    scale_dim = scale_k_nope_ue8m0.shape[1]
    buf_numel_per_page = cache.shape[1]

    buf_fp8_u8 = cache.view(torch.uint8).flatten()
    buf_bf16 = cache.view(torch.bfloat16).flatten()
    buf_scale = cache.view(torch.uint8).flatten()

    loc = indices.to(torch.int64).contiguous()
    loc_page_index = loc // page_size
    loc_token_offset_in_page = loc % page_size
    s_offset_nbytes_in_page = page_size * (nope_dim + rope_dim * 2)

    nope_offset = loc_page_index * buf_numel_per_page + loc_token_offset_in_page * (nope_dim + rope_dim * 2)
    rope_offset = loc_page_index * buf_numel_per_page // 2 + (
        loc_token_offset_in_page * (nope_dim + rope_dim * 2) + nope_dim
    ) // 2
    s_offset = loc_page_index * buf_numel_per_page + s_offset_nbytes_in_page + loc_token_offset_in_page * (scale_dim + 1)

    nope_cols = torch.arange(nope_dim, device=cache.device, dtype=torch.int64)
    rope_cols = torch.arange(rope_dim, device=cache.device, dtype=torch.int64)
    scale_cols = torch.arange(scale_dim, device=cache.device, dtype=torch.int64)

    buf_fp8_u8[(nope_offset[:, None] + nope_cols).reshape(-1)] = k_nope_fp8.contiguous().view(torch.uint8).reshape(-1)
    buf_bf16[(rope_offset[:, None] + rope_cols).reshape(-1)] = k_rope_bf16.contiguous().reshape(-1)
    buf_scale[(s_offset[:, None] + scale_cols).reshape(-1)] = scale_k_nope_ue8m0.contiguous().reshape(-1)

def _flashmla_no_copy_fallback_message(
    input: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    page_size: int,
) -> str:
    return (
        "DeepSeekV4 MUSA flashmla fused_store_cache TileLang fused pack/store path unsupported or failed; "
        "no copy fallback on MUSA. "
        f"input=device:{input.device},dtype:{input.dtype},shape:{tuple(input.shape)},stride:{tuple(input.stride())},"
        f"contiguous:{input.is_contiguous()},storage_offset:{input.storage_offset()}; "
        f"cache=device:{cache.device},dtype:{cache.dtype},shape:{tuple(cache.shape)},stride:{tuple(cache.stride())},"
        f"contiguous:{cache.is_contiguous()},storage_offset:{cache.storage_offset()}; "
        f"indices=device:{indices.device},dtype:{indices.dtype},shape:{tuple(indices.shape)},stride:{tuple(indices.stride())},"
        f"contiguous:{indices.is_contiguous()},storage_offset:{indices.storage_offset()}; "
        f"page_size={page_size}"
    )

def fused_store_cache_musa(
    input: torch.Tensor,
    cache: torch.Tensor,
    indices: torch.Tensor,
    *,
    page_size: int,
    type: Literal["flashmla", "indexer"],
) -> None:
    if type == "indexer":
        if input.shape[-1] != 128:
            raise NotImplementedError(
                f"DeepSeekV4 MUSA indexer fused_store_cache expects head_dim=128, got {input.shape[-1]}"
            )
        if _try_tilelang_pack_store_indexer_cache_musa(input, cache, indices, page_size):
            return
        if input.device.type == "musa" or cache.device.type == "musa" or indices.device.type == "musa":
            message = (
                "DeepSeekV4 MUSA indexer fused_store_cache has no torch fallback by default; "
                "set SGLANG_MUSA_ALLOW_TORCH_FALLBACK=1 to enable the torch fallback. "
                f"input=device:{input.device},dtype:{input.dtype},shape:{tuple(input.shape)},"
                f"stride:{input.stride()},contiguous:{input.is_contiguous()}; "
                f"cache=device:{cache.device},dtype:{cache.dtype},shape:{tuple(cache.shape)},"
                f"stride:{cache.stride()},contiguous:{cache.is_contiguous()}; "
                f"indices=device:{indices.device},dtype:{indices.dtype},shape:{tuple(indices.shape)},"
                f"stride:{indices.stride()},contiguous:{indices.is_contiguous()}; page_size={page_size}"
            )
            if not _debug_musa_allow_torch_fallback():
                raise NotImplementedError(message)
            _debug_musa_torch_fallback(message)
        values = input.float()
        scale = _compute_grouped_fp8_scale(values, quant_group_size=128)
        quantized = torch.clamp(
            values.reshape(values.shape[0], -1, 128) / scale.unsqueeze(-1), -448.0, 448.0
        ).to(torch.float8_e4m3fn)
        packed = _pack_uint8_rows(
            [quantized.reshape(values.shape[0], 128).view(torch.uint8), scale.to(torch.float32).view(torch.uint8)]
        )
    elif type == "flashmla":
        if input.dtype not in (torch.bfloat16, torch.float32):
            raise NotImplementedError(
                f"DeepSeekV4 MUSA flashmla fused_store_cache expects bf16/fp32 input, got {input.dtype}"
            )
        if input.dim() != 2 or input.shape[-1] != 512:
            raise NotImplementedError(
                f"DeepSeekV4 MUSA flashmla fused_store_cache expects [N,512] input, got {tuple(input.shape)}"
            )
        if cache.dtype != torch.uint8:
            raise NotImplementedError(
                f"DeepSeekV4 MUSA flashmla fused_store_cache expects uint8 cache, got {cache.dtype}"
            )
        if cache.dim() != 2:
            raise NotImplementedError(
                f"DeepSeekV4 MUSA flashmla fused_store_cache expects [num_pages,page_bytes] cache, got {tuple(cache.shape)}"
            )
        if not cache.is_contiguous():
            raise NotImplementedError(
                "DeepSeekV4 MUSA flashmla fused_store_cache expects contiguous cache layout"
            )
        if _tilelang_pack_store_flashmla_cache_musa(input, cache, indices, page_size):
            return
        if input.device.type == "musa" or cache.device.type == "musa" or indices.device.type == "musa":
            message = _flashmla_no_copy_fallback_message(input, cache, indices, page_size)
            if not _debug_musa_allow_torch_fallback():
                raise NotImplementedError(message)
            _debug_musa_torch_fallback(message)
        k_nope_fp8, k_rope_bf16, scale_k_nope_ue8m0 = _pack_flashmla_cache_rows(input.contiguous())
        if _try_tilelang_store_flashmla_cache_musa(
            cache,
            indices,
            k_nope_fp8,
            k_rope_bf16,
            scale_k_nope_ue8m0,
            page_size,
        ):
            return
        _store_flashmla_cache_rows(
            cache,
            indices.contiguous(),
            k_nope_fp8,
            k_rope_bf16,
            scale_k_nope_ue8m0,
            page_size,
        )
        return
    else:
        raise ValueError(f"Unsupported DeepSeekV4 MUSA fused_store_cache type={type!r}")

    page_idx = torch.div(indices.to(torch.int64), page_size, rounding_mode="floor")
    offset = torch.remainder(indices.to(torch.int64), page_size)
    row_bytes = packed.shape[1]
    columns = offset.view(-1, 1) * row_bytes + torch.arange(row_bytes, device=packed.device, dtype=torch.int64).view(1, -1)
    cache[page_idx.view(-1, 1), columns] = packed

__all__ = [
    '_compute_grouped_fp8_scale',
    '_pack_uint8_rows',
    '_flashmla_scale_pow2',
    '_pack_pow2_scales_to_ue8m0',
    '_pack_flashmla_cache_rows',
    '_try_tilelang_pack_store_indexer_cache_musa',
    '_tilelang_pack_store_flashmla_cache_musa',
    '_try_tilelang_store_flashmla_cache_musa',
    '_store_flashmla_cache_rows',
    'fused_store_cache_musa',
]
