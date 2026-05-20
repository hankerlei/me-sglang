# DeepSeek V4 MUSA FP8 quant microbenchmarks.

from __future__ import annotations

import os
import time
from typing import Callable

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner import deep_gemm as deep_gemm_runner
from sglang.srt.layers.quantization import fp8_kernel

from ..utils import get_musa_device


def _require_benchmark_env() -> torch.device:
    if os.environ.get("SGLANG_RUN_DEEPSEEK_V4_MUSA_BENCHMARK") != "1":
        pytest.skip(
            "set SGLANG_RUN_DEEPSEEK_V4_MUSA_BENCHMARK=1 to run DeepSeek V4 MUSA benchmarks"
        )
    pytest.importorskip("tile_kernels")
    return get_musa_device()


def _sync() -> None:
    getattr(torch, "musa").synchronize()


def _bench_host_ms(fn: Callable[[], object], *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync()
    return (time.perf_counter() - start) * 1.0e3 / iters


def _bench_device_ms(fn: Callable[[], object], *, warmup: int, iters: int) -> float:
    musa = getattr(torch, "musa")
    for _ in range(warmup):
        fn()
    _sync()
    values = []
    for _ in range(iters):
        start = musa.Event(enable_timing=True)
        end = musa.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        _sync()
        values.append(start.elapsed_time(end))
    values.sort()
    return values[len(values) // 2]


def _case_filter(default_cases: tuple[tuple[str, int, int], ...]) -> list[tuple[str, int, int]]:
    selected = os.environ.get("SGLANG_DSV4_MUSA_QUANT_BENCH_CASES")
    if not selected:
        return list(default_cases)
    allow = {item.strip() for item in selected.split(",") if item.strip()}
    return [case for case in default_cases if case[0] in allow]


def _report(
    name: str,
    baseline_device_ms: float,
    candidate_device_ms: float,
    baseline_host_ms: float,
    candidate_host_ms: float,
    bytes_rw: int,
) -> None:
    device_speedup = baseline_device_ms / candidate_device_ms
    host_speedup = baseline_host_ms / candidate_host_ms
    candidate_gbps = bytes_rw / (candidate_device_ms * 1.0e-3) / 1.0e9
    baseline_gbps = bytes_rw / (baseline_device_ms * 1.0e-3) / 1.0e9
    print(
        f"BENCH {name}: "
        f"baseline_device={baseline_device_ms:.4f} ms "
        f"candidate_device={candidate_device_ms:.4f} ms "
        f"device_speedup={device_speedup:.2f}x "
        f"baseline_host={baseline_host_ms:.4f} ms "
        f"candidate_host={candidate_host_ms:.4f} ms "
        f"host_speedup={host_speedup:.2f}x "
        f"baseline_bw={baseline_gbps:.2f} GB/s "
        f"candidate_bw={candidate_gbps:.2f} GB/s "
        f"bytes_rw={bytes_rw}"
    )


def _fp8_exact_rate(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.view(torch.uint8).cpu() == b.view(torch.uint8).cpu()).float().mean().item()


def _quant_bytes(rows: int, hidden: int, dtype_size: int = 2) -> int:
    # Read bf16/fp16 input, write fp8 output and fp32 per-128 scale.
    return rows * hidden * dtype_size + rows * hidden + rows * (hidden // 128) * 4


def _swiglu_quant_bytes(rows: int, hidden2: int, dtype_size: int = 2) -> int:
    hidden = hidden2 // 2
    return rows * hidden2 * dtype_size + rows * hidden + rows * (hidden // 128) * 4


def test_per_token_group_fp8_quant_tilekernels_vs_sglang_fallback() -> None:
    device = _require_benchmark_env()
    import tile_kernels.quant as tile_quant

    cases = _case_filter(
        (
            ("decode_b1_hc_k4096", 1, 4096),
            ("decode_b16_hc_k4096", 16, 4096),
            ("decode_b32_hc_k4096", 32, 4096),
            ("decode_b64_hc_k4096", 64, 4096),
            ("decode_b96_hc_k4096", 96, 4096),
            ("decode_b192_hc_k4096", 192, 4096),
            ("decode_b64_large_k7168", 64, 7168),
            ("decode_b96_large_k7168", 96, 7168),
            ("prefill_b16_i128_hc_k4096", 2048, 4096),
            ("prefill_b1_i8192_hc_k4096", 8192, 4096),
            ("decode_b16_moe_down_k2048", 16, 2048),
            ("decode_b192_moe_down_k2048", 192, 2048),
            ("prefill_b16_i128_moe_down_k2048", 2048, 2048),
        )
    )
    warmup = int(os.environ.get("SGLANG_DSV4_MUSA_QUANT_BENCH_WARMUP", "10"))
    iters = int(os.environ.get("SGLANG_DSV4_MUSA_QUANT_BENCH_ITERS", "50"))

    for label, rows, hidden in cases:
        torch.manual_seed(rows + hidden)
        x = torch.randn((rows, hidden), device=device, dtype=torch.bfloat16)

        def fallback_fn():
            return fp8_kernel.sglang_per_token_group_quant_fp8(x, 128)

        def tile_fn():
            return fp8_kernel.sglang_per_token_group_quant_fp8(x, 128)

        def direct_tilekernels_fn():
            quantized, scale = tile_quant.per_token_cast(
                x,
                "e4m3",
                num_per_channels=128,
                use_tma_aligned_col_major_sf=False,
                round_sf=False,
                use_packed_ue8m0=False,
            )
            return quantized, scale.to(torch.float32)

        with envs.SGLANG_OPT_USE_TILEKERNELS_FP8_QUANT.override(False):
            ref_q, ref_s = fallback_fn()
        direct_q, direct_s = direct_tilekernels_fn()
        with envs.SGLANG_OPT_USE_TILEKERNELS_FP8_QUANT.override(True):
            out_q, out_s = tile_fn()

        torch.testing.assert_close(ref_s.cpu(), direct_s.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            ref_q.view(torch.uint8).cpu(),
            direct_q.view(torch.uint8).cpu(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(ref_s.cpu(), out_s.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            ref_q.view(torch.uint8).cpu(),
            out_q.view(torch.uint8).cpu(),
            rtol=0,
            atol=0,
        )

        with envs.SGLANG_OPT_USE_TILEKERNELS_FP8_QUANT.override(False):
            baseline_device = _bench_device_ms(fallback_fn, warmup=warmup, iters=iters)
            baseline_host = _bench_host_ms(fallback_fn, warmup=warmup, iters=iters)
        direct_device = _bench_device_ms(
            direct_tilekernels_fn, warmup=warmup, iters=iters
        )
        direct_host = _bench_host_ms(direct_tilekernels_fn, warmup=warmup, iters=iters)
        with envs.SGLANG_OPT_USE_TILEKERNELS_FP8_QUANT.override(True):
            candidate_device = _bench_device_ms(tile_fn, warmup=warmup, iters=iters)
            candidate_host = _bench_host_ms(tile_fn, warmup=warmup, iters=iters)

        _report(
            f"per_token_group_fp8_quant_direct_tilekernels/{label}[m={rows},k={hidden}]",
            baseline_device,
            direct_device,
            baseline_host,
            direct_host,
            _quant_bytes(rows, hidden),
        )
        _report(
            f"per_token_group_fp8_quant/{label}[m={rows},k={hidden}]",
            baseline_device,
            candidate_device,
            baseline_host,
            candidate_host,
            _quant_bytes(rows, hidden),
        )


def test_swiglu_fp8_quant_tilekernels_vs_split_swiglu_then_quant() -> None:
    device = _require_benchmark_env()
    import tile_kernels.quant as tile_quant

    cases = _case_filter(
        (
            ("decode_b1_moe_hidden2048", 1, 4096),
            ("decode_b16_moe_hidden2048", 16, 4096),
            ("decode_b32_moe_hidden2048", 32, 4096),
            ("decode_b64_moe_hidden2048", 64, 4096),
            ("decode_b192_moe_hidden2048", 192, 4096),
            ("decode_b384_moe_hidden2048", 384, 4096),
            ("decode_b64_moe_hidden7168", 64, 14336),
            ("decode_b192_moe_hidden7168", 192, 14336),
            ("prefill_b16_i128_moe_hidden2048", 2048, 4096),
            ("prefill_b1_i8192_moe_hidden2048", 8192, 4096),
        )
    )
    warmup = int(os.environ.get("SGLANG_DSV4_MUSA_QUANT_BENCH_WARMUP", "10"))
    iters = int(os.environ.get("SGLANG_DSV4_MUSA_QUANT_BENCH_ITERS", "50"))
    swiglu = torch.nn.SwishGLU()

    for label, rows, hidden2 in cases:
        torch.manual_seed(rows + hidden2)
        gateup = torch.randn((rows, hidden2), device=device, dtype=torch.bfloat16)

        def split_fn():
            down_input = swiglu(gateup)
            return fp8_kernel.sglang_per_token_group_quant_fp8(down_input, 128)

        def fused_fn():
            result = deep_gemm_runner._try_tilekernels_swiglu_quant_musa(
                gateup,
                128,
                swiglu_limit=None,
            )
            if result is None:
                return split_fn()
            return result

        def direct_fused_fn():
            return tile_quant.swiglu_forward_and_per_token_cast(
                x=gateup,
                fmt="e4m3",
                num_per_channels=128,
                pos_to_expert=None,
                pos_to_token_topk=None,
                topk_weights=None,
                swiglu_clamp_value=None,
                use_tma_aligned_col_major_sf=False,
                round_sf=False,
                use_packed_ue8m0=False,
                clamped_count=None,
            )

        with envs.SGLANG_OPT_USE_TILEKERNELS_FP8_QUANT.override(False):
            ref_q, ref_s = split_fn()
        direct_q, direct_s = direct_fused_fn()
        with envs.SGLANG_OPT_USE_TILEKERNELS_SWIGLU_QUANT.override(True):
            out_q, out_s = fused_fn()

        torch.testing.assert_close(ref_s.cpu(), direct_s.cpu(), rtol=5e-3, atol=1e-6)
        direct_exact_rate = _fp8_exact_rate(ref_q, direct_q)
        assert (
            direct_exact_rate >= 0.95
        ), f"Direct TileKernels FP8 exact rate too low: {direct_exact_rate:.8f}"
        torch.testing.assert_close(ref_s.cpu(), out_s.cpu(), rtol=5e-3, atol=1e-6)
        exact_rate = _fp8_exact_rate(ref_q, out_q)
        assert exact_rate >= 0.95, f"FP8 exact rate too low: {exact_rate:.8f}"
        print(
            f"CHECK swiglu_fp8_quant/{label}: "
            f"direct_fp8_exact_rate={direct_exact_rate:.8f} "
            f"dispatch_fp8_exact_rate={exact_rate:.8f}"
        )

        with envs.SGLANG_OPT_USE_TILEKERNELS_FP8_QUANT.override(False):
            baseline_device = _bench_device_ms(split_fn, warmup=warmup, iters=iters)
            baseline_host = _bench_host_ms(split_fn, warmup=warmup, iters=iters)
        direct_device = _bench_device_ms(direct_fused_fn, warmup=warmup, iters=iters)
        direct_host = _bench_host_ms(direct_fused_fn, warmup=warmup, iters=iters)
        with envs.SGLANG_OPT_USE_TILEKERNELS_SWIGLU_QUANT.override(True):
            candidate_device = _bench_device_ms(fused_fn, warmup=warmup, iters=iters)
            candidate_host = _bench_host_ms(fused_fn, warmup=warmup, iters=iters)

        _report(
            f"swiglu_fp8_quant_direct_tilekernels/{label}[m={rows},k2={hidden2}]",
            baseline_device,
            direct_device,
            baseline_host,
            direct_host,
            _swiglu_quant_bytes(rows, hidden2),
        )
        _report(
            f"swiglu_fp8_quant/{label}[m={rows},k2={hidden2}]",
            baseline_device,
            candidate_device,
            baseline_host,
            candidate_host,
            _swiglu_quant_bytes(rows, hidden2),
        )
