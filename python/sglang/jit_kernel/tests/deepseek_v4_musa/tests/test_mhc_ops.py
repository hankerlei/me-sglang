from __future__ import annotations

import os

import pytest
import torch

from ..utils import get_musa_device
from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.mhc_kernels import (
    _tilelang_mhc_pre_big_fuse_decode_split_kernel,
    _tilelang_mhc_pre_big_fuse_kernel,
)
from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_ops import (
    _resolve_big_fuse_config,
)
from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
    mhc_prenorm_gemm_sqrsum_tilelang,
)


def _sinkhorn_ref(
    logits: torch.Tensor,
    *,
    eps: float,
    repeats: int,
) -> torch.Tensor:
    cm = logits.float()
    cm = torch.exp(cm - cm.amax(dim=-1, keepdim=True))
    cm = cm / cm.sum(dim=-1, keepdim=True) + eps
    cm = cm / (cm.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeats - 1):
        cm = cm / (cm.sum(dim=-1, keepdim=True) + eps)
        cm = cm / (cm.sum(dim=-2, keepdim=True) + eps)
    return cm


def _mhc_pre_big_fuse_ref(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
    residual: torch.Tensor,
    *,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, mhc_mult, hidden_size = residual.shape
    mhc_mult3 = mhc_mult * (2 + mhc_mult)
    mixes = gemm_out_mul.float().sum(dim=0)
    sqrsum = gemm_out_sqrsum.float().sum(dim=0)
    rms = torch.rsqrt(sqrsum / (mhc_mult * hidden_size) + rms_eps)
    mixes = mixes * rms[:, None]
    assert mixes.shape == (num_tokens, mhc_mult3)

    pre = (
        torch.sigmoid(mixes[:, :mhc_mult] * mhc_scale[0] + mhc_base[:mhc_mult])
        + mhc_pre_eps
    )
    post = (
        torch.sigmoid(
            mixes[:, mhc_mult : 2 * mhc_mult] * mhc_scale[1]
            + mhc_base[mhc_mult : 2 * mhc_mult]
        )
        * mhc_post_mult_value
    )
    comb_logits = (
        mixes[:, 2 * mhc_mult :].reshape(num_tokens, mhc_mult, mhc_mult) * mhc_scale[2]
        + mhc_base[2 * mhc_mult :].reshape(mhc_mult, mhc_mult)
    )
    comb = _sinkhorn_ref(comb_logits, eps=mhc_sinkhorn_eps, repeats=sinkhorn_repeat)
    layer_input = (pre[:, :, None] * residual.float()).sum(dim=1).to(residual.dtype)
    return post, comb, layer_input


@pytest.mark.parametrize("num_tokens", [32, 64, 65, 129, 513])
def test_mhc_pre_big_fuse_kernel_matches_reference_on_musa(
    num_tokens: int,
) -> None:
    if os.environ.get("SGLANG_RUN_REAL_TILELANG_MUSA_TEST") != "1":
        pytest.skip(
            "set SGLANG_RUN_REAL_TILELANG_MUSA_TEST=1 "
            "to run real TileLang MUSA kernel validation"
        )
    pytest.importorskip("tilelang")
    device = get_musa_device()
    torch.manual_seed(20260525 + num_tokens)

    hidden_size = 4096
    mhc_mult = 4
    mhc_mult3 = mhc_mult * (2 + mhc_mult)
    n_splits = 32
    rms_eps = 1.0e-6
    mhc_pre_eps = 1.0e-6
    mhc_sinkhorn_eps = 1.0e-6
    mhc_post_mult_value = 2.0
    sinkhorn_repeat = 4

    residual = (
        torch.randn((num_tokens, mhc_mult, hidden_size), device=device) * 0.2
    ).to(torch.bfloat16)
    gemm_out_mul = (
        torch.randn(
            (n_splits, num_tokens, mhc_mult3), device=device, dtype=torch.float32
        )
        * 0.03
    )
    gemm_out_sqrsum = (
        torch.rand((n_splits, num_tokens), device=device, dtype=torch.float32) * 64
        + 512
    )
    mhc_scale = torch.tensor([1.0, 0.7, 0.5], device=device, dtype=torch.float32)
    mhc_base = torch.linspace(
        -0.2, 0.2, steps=mhc_mult3, device=device, dtype=torch.float32
    )
    post_mix = torch.empty((num_tokens, mhc_mult), device=device, dtype=torch.float32)
    comb_mix = torch.empty(
        (num_tokens, mhc_mult * mhc_mult), device=device, dtype=torch.float32
    )
    layer_input = torch.empty(
        (num_tokens, hidden_size), device=device, dtype=torch.bfloat16
    )

    threads, hidden_block, pass_config = _resolve_big_fuse_config(
        num_tokens, n_splits
    )
    kernel_factory = (
        _tilelang_mhc_pre_big_fuse_decode_split_kernel
        if num_tokens <= 64
        else _tilelang_mhc_pre_big_fuse_kernel
    )
    kernel = kernel_factory(
        hidden_size,
        rms_eps,
        mhc_pre_eps,
        mhc_sinkhorn_eps,
        mhc_post_mult_value,
        sinkhorn_repeat,
        n_splits=n_splits,
        mhc_mult=mhc_mult,
        threads=threads,
        hidden_block=hidden_block,
        pass_config=pass_config,
    )
    kernel(
        gemm_out_mul,
        gemm_out_sqrsum,
        mhc_scale,
        mhc_base,
        residual,
        post_mix,
        comb_mix,
        layer_input,
    )

    ref_post, ref_comb, ref_layer_input = _mhc_pre_big_fuse_ref(
        gemm_out_mul.cpu(),
        gemm_out_sqrsum.cpu(),
        mhc_scale.cpu(),
        mhc_base.cpu(),
        residual.cpu(),
        rms_eps=rms_eps,
        mhc_pre_eps=mhc_pre_eps,
        mhc_sinkhorn_eps=mhc_sinkhorn_eps,
        mhc_post_mult_value=mhc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
    )

    torch.testing.assert_close(post_mix.cpu(), ref_post, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(
        comb_mix.cpu().reshape(num_tokens, mhc_mult, mhc_mult),
        ref_comb,
        rtol=2e-3,
        atol=2e-3,
    )
    torch.testing.assert_close(
        layer_input.cpu().float(), ref_layer_input.float(), rtol=0, atol=2e-3
    )


def test_mhc_prenorm_x_tme_cast_stage0_handles_9216_tokens_on_musa() -> None:
    if os.environ.get("SGLANG_RUN_REAL_TILELANG_MUSA_TEST") != "1":
        pytest.skip(
            "set SGLANG_RUN_REAL_TILELANG_MUSA_TEST=1 "
            "to run real TileLang MUSA kernel validation"
        )
    pytest.importorskip("tilelang")
    device = get_musa_device()
    torch.manual_seed(20260525)

    num_tokens = 9216
    hc_hidden_size = 16384
    mhc_mult3 = 24
    split_k = 32

    residual_flat = (
        torch.randn((num_tokens, hc_hidden_size), device=device) * 0.1
    ).to(torch.bfloat16)
    fn = torch.randn(
        (mhc_mult3, hc_hidden_size), device=device, dtype=torch.float32
    ) * 0.01

    d_part, s_part = mhc_prenorm_gemm_sqrsum_tilelang(
        residual_flat,
        fn,
        split_k=split_k,
        impl="h200_splitk_x_tme_bk128",
        return_partials=True,
    )

    assert d_part.shape == (split_k, num_tokens, mhc_mult3)
    assert s_part.shape == (split_k, num_tokens)
    assert torch.isfinite(d_part).all()
    assert torch.isfinite(s_part).all()

    split_size = hc_hidden_size // split_k
    sample_tokens = torch.tensor([0, 31, 32, num_tokens - 1], device=device)
    for split_id in (0, split_k - 1):
        start = split_id * split_size
        end = start + split_size
        x_ref = residual_flat[sample_tokens, start:end].float().cpu()
        fn_ref = fn[:, start:end].float().cpu()
        d_ref = x_ref @ fn_ref.t()
        s_ref = (x_ref * x_ref).sum(dim=1)

        torch.testing.assert_close(
            d_part[split_id, sample_tokens, :].cpu(),
            d_ref,
            rtol=2e-3,
            atol=2e-3,
        )
        torch.testing.assert_close(
            s_part[split_id, sample_tokens].cpu(),
            s_ref,
            rtol=2e-3,
            atol=2e-3,
        )
