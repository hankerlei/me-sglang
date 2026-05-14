import math

import torch

from ..kernels.mhc_kernels import (
    _tilelang_mhc_prenorm_splitk_fn_tme_kernel,
    _tilelang_mhc_prenorm_splitk_fn_tme_atomic_castwg_kernel,
    _tilelang_mhc_prenorm_splitk_fn_tme_atomic_castwg_mma_sqsum_inline_kernel,
    _tilelang_mhc_prenorm_splitk_fn_tme_atomic_kernel,
    _tilelang_mhc_prenorm_splitk_fn_tme_atomic_mma_sqsum_inline_kernel,
    _tilelang_mhc_prenorm_splitk_fn_tme_atomic_mma_sqsum_kernel,
    _tilelang_mhc_prenorm_splitk_atomic_kernel,
    _tilelang_mhc_prenorm_splitk_barrierpipe_kernel,
    _tilelang_mhc_prenorm_splitk_kernel,
    round_to_tf32,
)
from sglang.srt.environ import envs

MHC_PRENORM_BACKEND_AUTO = "auto"
MHC_PRENORM_BACKEND_DEEPGEMM = "deepgemm"
MHC_PRENORM_BACKEND_TILELANG = "tilelang"
MHC_PRENORM_BACKEND_TORCH = "torch"
_MHC_PRENORM_BACKENDS = {
    MHC_PRENORM_BACKEND_AUTO,
    MHC_PRENORM_BACKEND_DEEPGEMM,
    MHC_PRENORM_BACKEND_TILELANG,
    MHC_PRENORM_BACKEND_TORCH,
}
__all__ = [
    "MHC_PRENORM_BACKEND_AUTO",
    "MHC_PRENORM_BACKEND_DEEPGEMM",
    "MHC_PRENORM_BACKEND_TILELANG",
    "MHC_PRENORM_BACKEND_TORCH",
    "mhc_prenorm_gemm_sqrsum",
    "mhc_prenorm_gemm_sqrsum_tilelang",
    "mhc_prenorm_gemm_sqrsum_deepgemm",
    "mhc_prenorm_gemm_sqrsum_torch",
]


def _get_mhc_prenorm_backend() -> str:
    backend = envs.SGLANG_OPT_MHC_PRENORM_BACKEND.get().strip().lower()
    if backend not in _MHC_PRENORM_BACKENDS:
        raise ValueError(
            f"Unsupported SGLANG_OPT_MHC_PRENORM_BACKEND={backend!r}. "
            f"Supported values are {sorted(_MHC_PRENORM_BACKENDS)}."
        )
    return backend


def _get_mhc_prenorm_split_k(*, default: int) -> int:
    split_k = envs.SGLANG_OPT_MHC_PRENORM_SPLIT_K.get()
    if split_k == 0:
        split_k = envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM_SPLIT_K.get()
    if split_k == 0:
        split_k = default
    if split_k < 0:
        raise ValueError(f"MHC prenorm split-K must be >= 0, got {split_k}")
    return split_k


def mhc_prenorm_gemm_sqrsum_tilelang(
    residual_flat: torch.Tensor,
    fn: torch.Tensor,
    *,
    split_k: int,
    impl: str | None = None,
    return_partials: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert residual_flat.dtype == torch.bfloat16
    assert fn.dtype == torch.float32

    num_tokens = residual_flat.shape[0]
    hc_hidden_size = residual_flat.shape[-1]
    mhc_mult3 = fn.shape[0]
    assert fn.shape == (mhc_mult3, hc_hidden_size)
    if split_k <= 0:
        raise ValueError(f"TileLang MHC prenorm split_k must be > 0, got {split_k}")
    impl = (impl or envs.SGLANG_OPT_MHC_PRENORM_TILELANG_IMPL.get()).strip().lower()
    if impl not in (
        "auto",
        "barrierpipe",
        "fn_tme",
        "fn_tme_partial",
        "fn_tme_atomic",
        "fn_tme_atomic_castwg",
        "fn_tme_atomic_castwg_mma_sqsum_inline",
        "fn_tme_atomic_fastload",
        "fn_tme_atomic_autotuned",
        "fn_tme_atomic_mma_sqsum",
        "fn_tme_atomic_mma_sqsum_inline",
        "atomic",
        "scalar",
    ):
        raise ValueError(
            "SGLANG_OPT_MHC_PRENORM_TILELANG_IMPL must be one of "
            f"'auto', 'barrierpipe', 'fn_tme', 'fn_tme_partial', "
            f"'fn_tme_atomic', "
            f"'fn_tme_atomic_castwg', "
            f"'fn_tme_atomic_castwg_mma_sqsum_inline', "
            f"'fn_tme_atomic_fastload', "
            f"'fn_tme_atomic_autotuned', "
            f"'fn_tme_atomic_mma_sqsum', 'fn_tme_atomic_mma_sqsum_inline', "
            f"'atomic', or 'scalar', got {impl!r}"
        )
    if (
        impl == "fn_tme_atomic_autotuned"
        and envs.SGLANG_OPT_MHC_PRENORM_SPLIT_K.get() == 0
        and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM_SPLIT_K.get() == 0
        and hc_hidden_size == 16384
    ):
        split_k = 16 if num_tokens <= 32 else split_k
        split_k = 32 if num_tokens >= 2048 else split_k
    if hc_hidden_size % split_k != 0:
        raise ValueError(
            f"TileLang MHC prenorm requires K divisible by split_k, "
            f"got K={hc_hidden_size}, split_k={split_k}"
        )

    split_size = hc_hidden_size // split_k
    hidden_block = math.gcd(256, split_size)
    if hidden_block < 4 or hidden_block % 4 != 0:
        raise ValueError(
            "TileLang MHC prenorm requires per-split K to have a >=4 "
            f"multiple-of-4 hidden block, got split_size={split_size}"
        )
    tilelang_stages = envs.SGLANG_OPT_MHC_PRENORM_TILELANG_STAGES.get()
    if tilelang_stages <= 0:
        tilelang_stages = 2
    if tilelang_stages not in (2, 3, 4):
        raise ValueError(
            "SGLANG_OPT_MHC_PRENORM_TILELANG_STAGES must be one of "
            f"0, 2, 3, or 4, got {tilelang_stages}"
        )

    tilelang_token_block = envs.SGLANG_OPT_MHC_PRENORM_TILELANG_TOKEN_BLOCK.get()
    if tilelang_token_block <= 0:
        tilelang_token_block = (
            16
            if impl
            in (
                "fn_tme_atomic_mma_sqsum",
                "fn_tme_atomic_mma_sqsum_inline",
                "fn_tme_atomic_castwg_mma_sqsum_inline",
            )
            and num_tokens <= 16
            else 32
        )
    if tilelang_token_block not in (16, 32, 64):
        raise ValueError(
            "SGLANG_OPT_MHC_PRENORM_TILELANG_TOKEN_BLOCK must be one of "
            f"0, 16, 32, or 64, got {tilelang_token_block}"
        )
    if (
        impl
        in (
            "fn_tme_atomic_mma_sqsum",
            "fn_tme_atomic_mma_sqsum_inline",
            "fn_tme_atomic_castwg_mma_sqsum_inline",
        )
        and tilelang_token_block == 64
    ):
        raise ValueError(
            f"{impl} supports token_block 16 or 32; "
            "set SGLANG_OPT_MHC_PRENORM_TILELANG_TOKEN_BLOCK to 0, 16, or 32"
        )

    def _run_stage_reduce(
        factory,
        *,
        hidden_block_value: int,
        num_stages_value: int | None = None,
        partial_width: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_out = torch.empty(
            num_tokens, mhc_mult3, dtype=torch.float32, device=residual_flat.device
        )
        s_out = torch.empty(
            num_tokens, dtype=torch.float32, device=residual_flat.device
        )
        d_part = torch.empty(
            split_k,
            num_tokens,
            partial_width,
            dtype=torch.float32,
            device=residual_flat.device,
        )
        s_part = torch.empty(
            split_k, num_tokens, dtype=torch.float32, device=residual_flat.device
        )
        kwargs = {}
        if num_stages_value is not None:
            kwargs["num_stages"] = num_stages_value
        kernel_0, kernel_1 = factory(
            mhc_mult3,
            hc_hidden_size,
            split_k=split_k,
            token_block=tilelang_token_block,
            hidden_block=hidden_block_value,
            **kwargs,
        )
        kernel_0(residual_flat, round_to_tf32(fn).contiguous(), d_part, s_part)
        if return_partials:
            if partial_width != mhc_mult3:
                return d_part[:, :, :mhc_mult3].contiguous(), s_part
            return d_part, s_part
        kernel_1(d_part, s_part, d_out, s_out)
        return d_out, s_out

    def _run_direct_atomic(
        factory, *, fastload: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_out = torch.empty(
            num_tokens, mhc_mult3, dtype=torch.float32, device=residual_flat.device
        )
        s_out = torch.empty(
            num_tokens, dtype=torch.float32, device=residual_flat.device
        )
        # Atomic split-K accumulates directly into final outputs, so the
        # destination must be initialized before the kernel launch.
        d_out.zero_()
        s_out.zero_()
        kwargs = {}
        if factory is _tilelang_mhc_prenorm_splitk_fn_tme_atomic_kernel:
            kwargs["no_tail"] = fastload and (num_tokens % tilelang_token_block) == 0
        kernel = factory(
            mhc_mult3,
            hc_hidden_size,
            split_k=split_k,
            token_block=tilelang_token_block,
            hidden_block=32,
            num_stages=tilelang_stages,
            **kwargs,
        )
        kernel(residual_flat, round_to_tf32(fn).contiguous(), d_out, s_out)
        return d_out, s_out

    def _run_direct_atomic_mma_sqsum(factory) -> tuple[torch.Tensor, torch.Tensor]:
        d_out = torch.empty(
            num_tokens, mhc_mult3, dtype=torch.float32, device=residual_flat.device
        )
        s_out = torch.empty(
            num_tokens, dtype=torch.float32, device=residual_flat.device
        )
        gram_part = torch.empty(
            split_k, num_tokens, 32, dtype=torch.float32, device=residual_flat.device
        )
        d_out.zero_()
        kernel_0, kernel_1 = factory(
            mhc_mult3,
            hc_hidden_size,
            split_k=split_k,
            token_block=tilelang_token_block,
            hidden_block=32,
            num_stages=tilelang_stages,
            no_tail=(num_tokens % tilelang_token_block) == 0,
        )
        kernel_0(residual_flat, round_to_tf32(fn).contiguous(), d_out, gram_part)
        kernel_1(gram_part, s_out)
        return d_out, s_out

    def _run_direct_atomic_mma_sqsum_inline(
        factory,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_out = torch.empty(
            num_tokens, mhc_mult3, dtype=torch.float32, device=residual_flat.device
        )
        s_out = torch.empty(
            num_tokens, dtype=torch.float32, device=residual_flat.device
        )
        d_out.zero_()
        s_out.zero_()
        kernel = factory(
            mhc_mult3,
            hc_hidden_size,
            split_k=split_k,
            token_block=tilelang_token_block,
            hidden_block=32,
            num_stages=tilelang_stages,
            no_tail=(num_tokens % tilelang_token_block) == 0,
        )
        kernel(residual_flat, round_to_tf32(fn).contiguous(), d_out, s_out)
        return d_out, s_out

    if impl == "atomic":
        return _run_direct_atomic(_tilelang_mhc_prenorm_splitk_atomic_kernel)

    if impl in ("fn_tme", "fn_tme_partial"):
        return _run_stage_reduce(
            _tilelang_mhc_prenorm_splitk_fn_tme_kernel,
            hidden_block_value=32,
            num_stages_value=tilelang_stages,
            partial_width=mhc_mult3,
        )

    if impl == "fn_tme_atomic":
        return _run_direct_atomic(_tilelang_mhc_prenorm_splitk_fn_tme_atomic_kernel)

    if impl == "fn_tme_atomic_castwg":
        return _run_direct_atomic(
            _tilelang_mhc_prenorm_splitk_fn_tme_atomic_castwg_kernel
        )

    if impl == "fn_tme_atomic_castwg_mma_sqsum_inline":
        return _run_direct_atomic_mma_sqsum_inline(
            _tilelang_mhc_prenorm_splitk_fn_tme_atomic_castwg_mma_sqsum_inline_kernel
        )

    if impl == "fn_tme_atomic_fastload":
        return _run_direct_atomic(
            _tilelang_mhc_prenorm_splitk_fn_tme_atomic_kernel, fastload=True
        )

    if impl == "fn_tme_atomic_autotuned":
        return _run_direct_atomic(_tilelang_mhc_prenorm_splitk_fn_tme_atomic_kernel)

    if impl == "fn_tme_atomic_mma_sqsum":
        return _run_direct_atomic_mma_sqsum(
            _tilelang_mhc_prenorm_splitk_fn_tme_atomic_mma_sqsum_kernel
        )

    if impl == "fn_tme_atomic_mma_sqsum_inline":
        return _run_direct_atomic_mma_sqsum_inline(
            _tilelang_mhc_prenorm_splitk_fn_tme_atomic_mma_sqsum_inline_kernel
        )

    if impl in ("auto", "barrierpipe"):
        if return_partials:
            return _run_stage_reduce(
                _tilelang_mhc_prenorm_splitk_fn_tme_kernel,
                hidden_block_value=32,
                num_stages_value=tilelang_stages,
                partial_width=mhc_mult3,
            )
        try:
            return _run_stage_reduce(
                _tilelang_mhc_prenorm_splitk_barrierpipe_kernel,
                hidden_block_value=32,
                num_stages_value=tilelang_stages,
            )
        except Exception:
            if impl == "barrierpipe":
                raise

    return _run_stage_reduce(
        _tilelang_mhc_prenorm_splitk_kernel, hidden_block_value=hidden_block
    )


def mhc_prenorm_gemm_sqrsum_deepgemm(
    residual_flat: torch.Tensor,
    fn: torch.Tensor,
    *,
    split_k: int,
    return_partials: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get():
        raise RuntimeError("SGLANG_OPT_DEEPGEMM_HC_PRENORM is disabled")

    try:
        from deep_gemm.interface import tf32_hc_prenorm_gemm
    except ImportError:
        from deep_gemm import tf32_hc_prenorm_gemm

    x_flat = residual_flat.view(residual_flat.shape[0], -1).bfloat16()
    num_tokens, _ = x_flat.shape
    mhc_mult3 = fn.shape[0]
    if split_k < 0:
        raise ValueError(f"DeepGEMM MHC prenorm split_k must be >= 0, got {split_k}")

    if split_k <= 1:
        d_out = torch.empty(
            num_tokens, mhc_mult3, dtype=torch.float32, device=residual_flat.device
        )
        s_out = torch.empty(num_tokens, dtype=torch.float32, device=residual_flat.device)
        tf32_hc_prenorm_gemm(
            x_flat,
            fn.float().contiguous(),
            d_out,
            s_out,
            num_splits=split_k if split_k > 0 else None,
        )
        return d_out, s_out

    d_part = torch.empty(
        split_k, num_tokens, mhc_mult3, dtype=torch.float32, device=residual_flat.device
    )
    s_part = torch.empty(
        split_k, num_tokens, dtype=torch.float32, device=residual_flat.device
    )
    tf32_hc_prenorm_gemm(
        x_flat,
        fn.float().contiguous(),
        d_part,
        s_part,
        num_splits=split_k,
    )
    if return_partials:
        return d_part, s_part
    return d_part.sum(dim=0), s_part.sum(dim=0)


def mhc_prenorm_gemm_sqrsum_torch(
    residual_flat: torch.Tensor,
    fn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_flat = residual_flat.view(residual_flat.shape[0], -1).float()
    return torch.mm(x_flat, fn.float().t()), x_flat.square().sum(dim=-1)


def mhc_prenorm_gemm_sqrsum(
    residual_flat: torch.Tensor,
    fn: torch.Tensor,
    *,
    backend: str | None = None,
    split_k: int | None = None,
    return_backend: bool = False,
    return_partials: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, str]:
    backend = _get_mhc_prenorm_backend() if backend is None else backend.lower()
    if backend not in _MHC_PRENORM_BACKENDS:
        raise ValueError(
            f"Unsupported MHC prenorm backend={backend!r}. "
            f"Supported values are {sorted(_MHC_PRENORM_BACKENDS)}."
        )

    errors: list[str] = []

    def _finish(
        d_out: torch.Tensor, s_out: torch.Tensor, used_backend: str
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, str]:
        if return_backend:
            return d_out, s_out, used_backend
        return d_out, s_out

    if backend in (MHC_PRENORM_BACKEND_AUTO, MHC_PRENORM_BACKEND_TILELANG):
        tilelang_split_k = (
            split_k if split_k is not None else _get_mhc_prenorm_split_k(default=8)
        )
        try:
            d_out, s_out = mhc_prenorm_gemm_sqrsum_tilelang(
                residual_flat,
                fn,
                split_k=tilelang_split_k,
                return_partials=return_partials,
            )
            return _finish(d_out, s_out, MHC_PRENORM_BACKEND_TILELANG)
        except Exception as exc:
            if backend == MHC_PRENORM_BACKEND_TILELANG:
                raise
            errors.append(f"tilelang: {type(exc).__name__}: {exc}")

    if backend in (MHC_PRENORM_BACKEND_AUTO, MHC_PRENORM_BACKEND_DEEPGEMM):
        deepgemm_split_k = (
            split_k if split_k is not None else _get_mhc_prenorm_split_k(default=0)
        )
        try:
            d_out, s_out = mhc_prenorm_gemm_sqrsum_deepgemm(
                residual_flat,
                fn,
                split_k=deepgemm_split_k,
                return_partials=return_partials,
            )
            return _finish(d_out, s_out, MHC_PRENORM_BACKEND_DEEPGEMM)
        except Exception as exc:
            if backend == MHC_PRENORM_BACKEND_DEEPGEMM:
                raise
            errors.append(f"deepgemm: {type(exc).__name__}: {exc}")

    if backend in (MHC_PRENORM_BACKEND_AUTO, MHC_PRENORM_BACKEND_TORCH):
        d_out, s_out = mhc_prenorm_gemm_sqrsum_torch(residual_flat, fn)
        return _finish(d_out, s_out, MHC_PRENORM_BACKEND_TORCH)

    raise RuntimeError("No MHC prenorm backend succeeded: " + "; ".join(errors))
