"""DeepSeekV4 MUSA operator wrappers used by the local DSV4 port."""

from .cache_ops import fused_store_cache_musa

from .swiglu_quant_ops import (
    silu_and_mul_clamp_musa,
    silu_and_mul_contig_post_quant_musa,
    silu_and_mul_masked_post_quant_musa,
    silu_and_mul_musa,
)
from .hc_head_ops import (
    HcHeadTileLangConfig,
    hc_head_linear_tilelang,
    hc_head_tilelang,
    try_hc_head_linear_tilelang,
    try_hc_head_tilelang,
)
from .mhc_ops import mhc_post, mhc_pre_big_fuse
from .mhc_prenorm_ops import (
    MHC_PRENORM_BACKEND_AUTO,
    MHC_PRENORM_BACKEND_DEEPGEMM,
    MHC_PRENORM_BACKEND_TILELANG,
    MHC_PRENORM_BACKEND_TORCH,
    mhc_prenorm_gemm_sqrsum,
    mhc_prenorm_gemm_sqrsum_deepgemm,
    mhc_prenorm_gemm_sqrsum_tilelang,
    mhc_prenorm_gemm_sqrsum_torch,
)

__all__ = [name for name in globals() if not name.startswith("_")]
