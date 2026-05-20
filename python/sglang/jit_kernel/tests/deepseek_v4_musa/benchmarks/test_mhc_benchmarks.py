import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator

import pytest
import torch

from ..utils import get_musa_device


HC_MULT = 4
HIDDEN_SIZE = 4096
HC_HIDDEN_SIZE = HC_MULT * HIDDEN_SIZE
MHC_MULT3 = (2 + HC_MULT) * HC_MULT

@dataclass(frozen=True)
class _BenchResult:
    name: str
    device_ms: float
    device_min_ms: float
    device_p95_ms: float
    host_ms: float


_MHC_LAYOUT_PROBE_VARIANTS = (
    "plain",
    "a_tme",
    "a_tme_outer",
    "a_tme_forced",
    "a_tme_forced_annot",
    "a_fp32",
    "a_tme_a_fp32",
    "a_tme_outer_a_fp32",
    "a_tme_forced_a_fp32",
    "a_tme_forced_annot_a_fp32",
)


@contextmanager
def _override_env(**kwargs: str | int) -> Iterator[None]:
    old_values = {key: os.environ.get(key) for key in kwargs}
    try:
        for key, value in kwargs.items():
            os.environ[key] = str(value)
        yield
    finally:
        for key, value in old_values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _require_benchmark_env() -> None:
    if os.environ.get("SGLANG_RUN_DEEPSEEK_V4_MUSA_BENCHMARK") != "1":
        pytest.skip(
            "set SGLANG_RUN_DEEPSEEK_V4_MUSA_BENCHMARK=1 to run MHC benchmarks"
        )
    get_musa_device()


def _require_tilelang_candidate_env() -> None:
    _require_benchmark_env()
    if os.environ.get("SGLANG_RUN_DEEPSEEK_V4_MUSA_TILELANG_MHC_BENCHMARK") != "1":
        pytest.skip(
            "set SGLANG_RUN_DEEPSEEK_V4_MUSA_TILELANG_MHC_BENCHMARK=1 "
            "to compare experimental TileLang MHC candidates"
        )
    pytest.importorskip("tilelang")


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


def _bench_device_stats(
    fn: Callable[[], object], *, warmup: int, iters: int
) -> tuple[float, float, float]:
    musa = getattr(torch, "musa")
    for _ in range(warmup):
        fn()
    _sync()
    events = []
    for _ in range(iters):
        start = musa.Event(enable_timing=True)
        end = musa.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        events.append((start, end))
    _sync()
    values = sorted(start.elapsed_time(end) for start, end in events)
    median = values[len(values) // 2]
    p95 = values[int(0.95 * (len(values) - 1))]
    return median, values[0], p95


def _record(
    name: str,
    fn: Callable[[], object],
    *,
    warmup: int = 20,
    iters: int = 100,
) -> _BenchResult:
    device_ms, device_min_ms, device_p95_ms = _bench_device_stats(
        fn, warmup=warmup, iters=iters
    )
    result = _BenchResult(
        name=name,
        device_ms=device_ms,
        device_min_ms=device_min_ms,
        device_p95_ms=device_p95_ms,
        host_ms=_bench_host_ms(fn, warmup=warmup, iters=iters),
    )
    print(
        f"BENCH {result.name}: "
        f"device_event_median={result.device_ms:.4f} ms "
        f"device_event_min={result.device_min_ms:.4f} ms "
        f"device_event_p95={result.device_p95_ms:.4f} ms "
        f"host_wall={result.host_ms:.4f} ms"
    )
    return result


def _check_prenorm_partials(
    impl: str,
    ref: object,
    got: object,
    *,
    d_atol: float = 0.2,
    s_atol: float = 0.01,
) -> None:
    ref_d, ref_s = ref
    got_d, got_s = got
    _sync()
    d_diff = (got_d - ref_d).abs()
    s_diff = (got_s - ref_s).abs()
    d_max = float(d_diff.max().item())
    d_mean = float(d_diff.mean().item())
    s_max = float(s_diff.max().item())
    s_mean = float(s_diff.mean().item())
    finite = bool(torch.isfinite(got_d).all() and torch.isfinite(got_s).all())
    print(
        f"CHECK mhc_prenorm/decode_tilelang_candidate[impl={impl}]: "
        f"d_max={d_max:.6g} d_mean={d_mean:.6g} "
        f"s_max={s_max:.6g} s_mean={s_mean:.6g} finite={finite}"
    )
    assert finite
    assert d_max <= d_atol
    assert s_max <= s_atol


@lru_cache(maxsize=None)
def _make_mhc_tme_a_layout_probe_kernel(m_block: int, layout_variant: str):
    import tilelang
    import tilelang.language as T
    from tilelang.layout import make_sqmma_swizzled_layout

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.kernel_common import (
        _tilelang_jit,
    )
    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.mhc_kernels import (
        _mhc_tme_ws_pass_configs,
    )

    block_n = 32
    block_k = 32
    threads = 384
    assert m_block in (32, 64)
    assert layout_variant in _MHC_LAYOUT_PROBE_VARIANTS

    annotate_a_tme = layout_variant in (
        "a_tme",
        "a_tme_a_fp32",
        "a_tme_forced_annot",
        "a_tme_forced_annot_a_fp32",
    )
    annotate_a_tme_outer = layout_variant in (
        "a_tme_outer",
        "a_tme_outer_a_fp32",
    )
    force_a_tme_k_major = layout_variant in (
        "a_tme_forced",
        "a_tme_forced_a_fp32",
        "a_tme_forced_annot",
        "a_tme_forced_annot_a_fp32",
    )
    annotate_a_fp32 = layout_variant in (
        "a_fp32",
        "a_tme_a_fp32",
        "a_tme_outer_a_fp32",
        "a_tme_forced_a_fp32",
        "a_tme_forced_annot_a_fp32",
    )

    def mhc_tme_a_layout_probe(
        a: T.Tensor[(m_block, block_k), T.bfloat16],
        b: T.Tensor[(block_n, block_k), T.float32],
        c: T.Tensor[(m_block, block_n), T.float32],
    ):
        with T.Kernel(1, threads=threads) as (_pid,):
            a_bf16_shared = T.alloc_shared((m_block, block_k), T.bfloat16)
            a_fp32_shared = T.alloc_shared((m_block, block_k), T.float32)
            b_shared = T.alloc_shared((block_n, block_k), T.float32)
            c_frag = T.alloc_fragment((m_block, block_n), T.float32)
            mbars = T.alloc_barrier([128, 128])

            if annotate_a_tme_outer:
                T.annotate_layout(
                    {
                        a_bf16_shared: make_sqmma_swizzled_layout(
                            a_bf16_shared, k_major=True
                        ),
                    },
                )

            with T.ws(0):
                if annotate_a_tme:
                    T.annotate_layout(
                        {
                            a_bf16_shared: make_sqmma_swizzled_layout(
                                a_bf16_shared, k_major=True
                            ),
                        },
                    )
                T.annotate_layout(
                    {b_shared: make_sqmma_swizzled_layout(b_shared, k_major=True)}
                )
                T.copy(
                    a[0:m_block, 0:block_k],
                    a_bf16_shared,
                    barrier=mbars[0],
                    annotations=(
                        {"musa_tma_k_major": T.int32(1)}
                        if force_a_tme_k_major
                        else None
                    ),
                )
                T.copy(
                    b[0:block_n, 0:block_k],
                    b_shared,
                    barrier=mbars[0],
                    eviction_policy="evict_first",
                )
                T.mbarrier_arrive(mbarrier=mbars[0])

            with T.ws(1):
                T.mbarrier_wait_parity(mbarrier=mbars[0], parity=0)
                if annotate_a_fp32:
                    T.annotate_layout(
                        {
                            a_fp32_shared: make_sqmma_swizzled_layout(
                                a_fp32_shared, k_major=True
                            ),
                        },
                    )
                for i, k in T.Parallel(m_block, block_k):
                    a_fp32_shared[i, k] = T.cast(a_bf16_shared[i, k], T.float32)
                T.mbarrier_arrive(mbarrier=mbars[1])

            with T.ws(2):
                T.mbarrier_wait_parity(mbarrier=mbars[1], parity=0)
                T.clear(c_frag)
                T.gemm(
                    a_fp32_shared,
                    b_shared,
                    c_frag,
                    clear_accum=False,
                    transpose_B=True,
                    wg_wait=-1,
                )
                T.wait_wgmma(0)
                for i, j in T.Parallel(m_block, block_n):
                    c[i, j] = c_frag[i, j]

    kernel_name = f"dsv4_mhc_tme_a_layout_probe_m{m_block}_{layout_variant}"
    mhc_tme_a_layout_probe.__name__ = kernel_name
    return _tilelang_jit(
        tilelang,
        kernel_name,
        pass_configs=_mhc_tme_ws_pass_configs(tilelang),
    )(mhc_tme_a_layout_probe)


@lru_cache(maxsize=None)
def _make_mhc_bf16aa_sqrsum_probe_kernel(m_block: int):
    import tilelang
    import tilelang.language as T
    from tilelang.layout import make_sqmma_swizzled_layout

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.kernel_common import (
        _tilelang_jit,
    )
    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.mhc_kernels import (
        _mhc_tme_ws_pass_configs,
    )

    block_k = 32
    threads = 256
    assert m_block in (32, 64)

    def mhc_bf16aa_sqrsum_probe(
        a: T.Tensor[(m_block, block_k), T.bfloat16],
        sq: T.Tensor[(m_block,), T.float32],
    ):
        with T.Kernel(1, threads=threads) as (_pid,):
            a_shared = T.alloc_shared((m_block, block_k), T.bfloat16)
            gram_frag = T.alloc_fragment((m_block, m_block), T.float32)
            mbars = T.alloc_barrier([128])

            with T.ws(0):
                T.annotate_layout(
                    {
                        a_shared: make_sqmma_swizzled_layout(
                            a_shared,
                            k_major=True,
                        ),
                    },
                    allow_reannotation=True,
                    allow_buffer_region=True,
                )
                T.copy(
                    a[0:m_block, 0:block_k],
                    a_shared,
                    barrier=mbars[0],
                    annotations={"musa_tma_k_major": T.int32(1)},
                )
                T.mbarrier_arrive(mbarrier=mbars[0])

            with T.ws(1):
                T.mbarrier_wait_parity(mbarrier=mbars[0], parity=0)
                T.annotate_layout(
                    {
                        a_shared: make_sqmma_swizzled_layout(
                            a_shared,
                            k_major=True,
                        ),
                    },
                    allow_reannotation=True,
                    allow_buffer_region=True,
                )
                T.clear(gram_frag)
                T.gemm(
                    a_shared,
                    a_shared,
                    gram_frag,
                    clear_accum=False,
                    transpose_B=True,
                    policy=T.GemmWarpPolicy.FullRow,
                    wg_wait=-1,
                )
                T.wait_wgmma(0)
                for i, j in T.Parallel(m_block, m_block):
                    if i == j:
                        sq[i] = gram_frag[i, j]

    kernel_name = f"dsv4_mhc_bf16aa_sqrsum_probe_m{m_block}"
    mhc_bf16aa_sqrsum_probe.__name__ = kernel_name
    return _tilelang_jit(
        tilelang,
        kernel_name,
        pass_configs=_mhc_tme_ws_pass_configs(tilelang),
    )(mhc_bf16aa_sqrsum_probe)


@lru_cache(maxsize=None)
def _make_mhc_tme_a_scalar_sqrsum_probe_kernel(
    m_block: int, layout_variant: str
):
    import tilelang
    import tilelang.language as T
    from tilelang.layout import make_sqmma_swizzled_layout

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.kernel_common import (
        _tilelang_jit,
    )
    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.mhc_kernels import (
        _mhc_tme_ws_pass_configs,
    )

    block_k = 128
    threads = 384
    assert m_block in (32, 64)
    assert layout_variant in ("plain", "forced", "annot", "forced_annot")
    force_a_tme_k_major = layout_variant in ("forced", "forced_annot")
    annotate_a_shared = layout_variant in ("annot", "forced_annot")

    def mhc_tme_a_scalar_sqrsum_probe(
        a: T.Tensor[(m_block, block_k), T.bfloat16],
        sq: T.Tensor[(m_block,), T.float32],
    ):
        with T.Kernel(1, threads=threads) as (_pid,):
            a_shared = T.alloc_shared((m_block, block_k), T.bfloat16)
            sq_part4 = T.alloc_fragment((m_block, 4), T.float32)
            mbars = T.alloc_barrier([128])

            with T.ws(0):
                T.copy(
                    a[0:m_block, 0:block_k],
                    a_shared,
                    barrier=mbars[0],
                    annotations=(
                        {"musa_tma_k_major": T.int32(1)}
                        if force_a_tme_k_major
                        else None
                    ),
                )
                T.mbarrier_arrive(mbarrier=mbars[0])

            with T.ws(1):
                T.mbarrier_wait_parity(mbarrier=mbars[0], parity=0)
                if annotate_a_shared:
                    T.annotate_layout(
                        {
                            a_shared: make_sqmma_swizzled_layout(
                                a_shared, k_major=True
                            ),
                        },
                        allow_reannotation=True,
                        allow_buffer_region=True,
                    )
                T.clear(sq_part4)
                for ko in T.serial(block_k // 4):
                    for i, j in T.Parallel(m_block, 4):
                        v = T.cast(a_shared[i, ko * 4 + j], T.float32)
                        sq_part4[i, j] += v * v
                sq_l = T.alloc_fragment((m_block,), T.float32)
                T.reduce_sum(sq_part4, sq_l)
                for i in T.Parallel(m_block):
                    sq[i] = sq_l[i]

    kernel_name = f"dsv4_mhc_tme_a_scalar_sqrsum_m{m_block}_{layout_variant}"
    mhc_tme_a_scalar_sqrsum_probe.__name__ = kernel_name
    return _tilelang_jit(
        tilelang,
        kernel_name,
        pass_configs=_mhc_tme_ws_pass_configs(tilelang),
    )(mhc_tme_a_scalar_sqrsum_probe)


def _dump_mhc_layout_probe_source(name: str, kernel: object) -> str:
    get_kernel_source = getattr(kernel, "get_kernel_source", None)
    source = get_kernel_source() if get_kernel_source is not None else ""
    if not source:
        print(f"CODEGEN {name}: no kernel source available")
        return ""

    dump_dir = Path(os.environ.get("TILELANG_CACHE_DIR") or "/tmp")
    dump_path = dump_dir / f"{name}.musa.cpp"
    try:
        dump_dir.mkdir(parents=True, exist_ok=True)
        dump_path.write_text(source, encoding="utf-8")
        print(f"CODEGEN {name}: source={dump_path}")
    except OSError as exc:
        print(f"CODEGEN {name}: source_dump_failed={type(exc).__name__}: {exc}")

    gemm_tag = "tl::gemm_ss"
    has_unknown_swizzle = "unknown matrix layout for swizzle" in source
    none_count = source.count("SmemSwizzleGranularity::NONE")
    b16_count = source.count("SmemSwizzleGranularity::B16")
    b32_count = source.count("SmemSwizzleGranularity::B32")
    print(
        f"CODEGEN {name}: has_gemm_ss={gemm_tag in source} "
        f"unknown_swizzle={has_unknown_swizzle} "
        f"swizzle_none={none_count} swizzle_b16={b16_count} swizzle_b32={b32_count}"
    )
    return source


@pytest.mark.parametrize("m_block", [32, 64])
@pytest.mark.parametrize("layout_variant", _MHC_LAYOUT_PROBE_VARIANTS)
def test_mhc_prenorm_tme_a_layout_probe(
    m_block: int, layout_variant: str
) -> None:
    _require_tilelang_candidate_env()

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.mhc_kernels import (
        round_to_tf32,
    )

    device = get_musa_device()
    torch.manual_seed(20260519 + m_block + len(layout_variant))
    a = torch.randn(m_block, 32, device=device, dtype=torch.bfloat16)
    b = round_to_tf32(
        torch.randn(32, 32, device=device, dtype=torch.float32)
    ).contiguous()
    c = torch.empty(m_block, 32, device=device, dtype=torch.float32)
    ref = a.float() @ b.t()

    kernel = _make_mhc_tme_a_layout_probe_kernel(m_block, layout_variant)
    kernel(a, b, c)
    _sync()

    diff = (c - ref).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    finite = bool(torch.isfinite(c).all())
    name = f"mhc_tme_a_layout_probe[variant={layout_variant},M={m_block},N=32,K=32]"
    print(
        f"CHECK {name}: max={max_diff:.6g} mean={mean_diff:.6g} finite={finite}"
    )
    assert finite
    source = _dump_mhc_layout_probe_source(
        f"mhc_tme_a_layout_probe_m{m_block}_{layout_variant}",
        kernel,
    )
    if max_diff > 0.2:
        print(f"SKIP_BENCH {name}: correctness_fail=True")
        if layout_variant != "plain":
            pytest.xfail("known incorrect A TME layout probe variant")
        assert max_diff <= 0.2

    if source:
        assert "tl::gemm_ss" in source
        if "a_tme" in layout_variant:
            assert "unknown matrix layout for swizzle" not in source

    _record(name, lambda: kernel(a, b, c), warmup=10, iters=50)


@pytest.mark.parametrize("m_block", [32, 64])
def test_mhc_prenorm_bf16aa_sqrsum_probe(m_block: int) -> None:
    _require_tilelang_candidate_env()

    device = get_musa_device()
    torch.manual_seed(20260520 + m_block)
    a = torch.randn(m_block, 32, device=device, dtype=torch.bfloat16)
    sq = torch.empty(m_block, device=device, dtype=torch.float32)
    ref = (a.float() * a.float()).sum(dim=1)

    kernel = _make_mhc_bf16aa_sqrsum_probe_kernel(m_block)
    kernel(a, sq)
    _sync()

    diff = (sq - ref).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    finite = bool(torch.isfinite(sq).all())
    name = f"mhc_bf16aa_sqrsum_probe[M={m_block},K=32]"
    print(f"CHECK {name}: max={max_diff:.6g} mean={mean_diff:.6g} finite={finite}")
    assert finite
    assert max_diff <= 0.2

    source = _dump_mhc_layout_probe_source(
        f"mhc_bf16aa_sqrsum_probe_m{m_block}",
        kernel,
    )
    if source:
        assert "tl::gemm_ss" in source
        assert "unknown matrix layout for swizzle" not in source
        assert "SmemSwizzleGranularity::B16" in source

    _record(name, lambda: kernel(a, sq), warmup=10, iters=50)


@pytest.mark.parametrize("m_block", [32, 64])
@pytest.mark.parametrize("layout_variant", ["plain", "forced", "annot", "forced_annot"])
def test_mhc_prenorm_tme_a_scalar_sqrsum_probe(
    m_block: int, layout_variant: str
) -> None:
    _require_tilelang_candidate_env()

    device = get_musa_device()
    torch.manual_seed(20260521 + m_block + len(layout_variant))
    a = torch.randn(m_block, 128, device=device, dtype=torch.bfloat16)
    sq = torch.empty(m_block, device=device, dtype=torch.float32)
    ref = (a.float() * a.float()).sum(dim=1)

    kernel = _make_mhc_tme_a_scalar_sqrsum_probe_kernel(m_block, layout_variant)
    kernel(a, sq)
    _sync()

    diff = (sq - ref).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    finite = bool(torch.isfinite(sq).all())
    name = (
        f"mhc_tme_a_scalar_sqrsum_probe"
        f"[variant={layout_variant},M={m_block},K=128]"
    )
    print(f"CHECK {name}: max={max_diff:.6g} mean={mean_diff:.6g} finite={finite}")
    assert finite

    source = _dump_mhc_layout_probe_source(
        f"mhc_tme_a_scalar_sqrsum_m{m_block}_{layout_variant}",
        kernel,
    )
    if max_diff > 0.01:
        print(f"SKIP_BENCH {name}: correctness_fail=True")
        if layout_variant != "plain":
            pytest.xfail("known incorrect A TME scalar layout probe variant")
        assert max_diff <= 0.01

    if source:
        assert "unknown matrix layout for swizzle" not in source

    _record(name, lambda: kernel(a, sq), warmup=10, iters=50)


def _make_mhc_inputs(num_tokens: int) -> tuple[torch.Tensor, ...]:
    device = get_musa_device()
    torch.manual_seed(0)
    residual = torch.randn(
        num_tokens, HC_MULT, HIDDEN_SIZE, device=device, dtype=torch.bfloat16
    )
    fn = torch.randn(MHC_MULT3, HC_HIDDEN_SIZE, device=device, dtype=torch.float32)
    mhc_scale = torch.tensor([1.0, 1.0, 1.0], device=device, dtype=torch.float32)
    mhc_base = torch.randn(MHC_MULT3, device=device, dtype=torch.float32) * 0.01
    return residual, fn, mhc_scale, mhc_base


@pytest.mark.parametrize(
    ("num_tokens", "expected_split_k"),
    [
        (1, 64),
        (16, 64),
        (32, 64),
        (64, 64),
        (128, 16),
        (256, 8),
        (512, 32),
        (1024, 32),
        (2048, 16),
        (8192, 4),
    ],
)
def test_mhc_prenorm_split_k_policy(num_tokens: int, expected_split_k: int) -> None:
    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        select_mhc_prenorm_split_k,
    )

    assert select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE) == expected_split_k


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 32, 64])
def test_mhc_prenorm_decode_batch_benchmark(num_tokens: int) -> None:
    _require_benchmark_env()
    pytest.importorskip("deep_gemm")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        mhc_prenorm_gemm_sqrsum,
        select_mhc_prenorm_split_k,
    )

    residual, fn, *_ = _make_mhc_inputs(num_tokens)
    residual_flat = residual.view(num_tokens, HC_HIDDEN_SIZE)
    split_k = select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE)

    with _override_env(SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm"):
        d_out, s_out = mhc_prenorm_gemm_sqrsum(
            residual_flat,
            fn,
            split_k=split_k,
            return_partials=True,
        )
    assert d_out.shape == (split_k, num_tokens, MHC_MULT3)
    assert s_out.shape == (split_k, num_tokens)

    def deepgemm_prenorm() -> object:
        with _override_env(SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm"):
            return mhc_prenorm_gemm_sqrsum(
                residual_flat,
                fn,
                split_k=split_k,
                return_partials=True,
            )

    _record(
        f"mhc_prenorm/decode_deepgemm[tokens={num_tokens},split_k={split_k}]",
        deepgemm_prenorm,
    )


@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 32, 64])
def test_mhc_prenorm_decode_deepgemm_split_sweep_benchmark(
    num_tokens: int,
) -> None:
    _require_benchmark_env()
    pytest.importorskip("deep_gemm")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        mhc_prenorm_gemm_sqrsum,
        mhc_prenorm_gemm_sqrsum_torch,
        select_mhc_prenorm_split_k,
    )

    residual, fn, *_ = _make_mhc_inputs(num_tokens)
    residual_flat = residual.view(num_tokens, HC_HIDDEN_SIZE)
    ref_d, ref_s = mhc_prenorm_gemm_sqrsum_torch(residual_flat, fn)
    best_split_k = select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE)

    for split_k in (8, 16, 32, 64):
        if HC_HIDDEN_SIZE % split_k != 0:
            continue

        def deepgemm_prenorm() -> object:
            with _override_env(SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm"):
                return mhc_prenorm_gemm_sqrsum(
                    residual_flat,
                    fn,
                    split_k=split_k,
                    return_partials=True,
                )

        d_part, s_part = deepgemm_prenorm()
        assert d_part.shape == (split_k, num_tokens, MHC_MULT3)
        assert s_part.shape == (split_k, num_tokens)
        assert torch.isfinite(d_part).all()
        assert torch.isfinite(s_part).all()
        torch.testing.assert_close(d_part.sum(dim=0), ref_d, atol=0.2, rtol=1.0e-3)
        torch.testing.assert_close(s_part.sum(dim=0), ref_s, atol=0.01, rtol=1.0e-5)

        suffix = "default" if split_k == best_split_k else "candidate"
        _record(
            f"mhc_prenorm/decode_deepgemm_split_sweep"
            f"[tokens={num_tokens},split_k={split_k},{suffix}]",
            deepgemm_prenorm,
        )


@pytest.mark.parametrize(
    ("name", "num_tokens"),
    [
        ("b1_i128", 128),
        ("b2_i128", 256),
        ("b4_i128", 512),
        ("b8_i128", 1024),
        ("b16_i128", 2048),
        ("b1_i8192", 8192),
    ],
)
def test_mhc_prenorm_prefill_benchmark(name: str, num_tokens: int) -> None:
    _require_benchmark_env()
    pytest.importorskip("deep_gemm")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        mhc_prenorm_gemm_sqrsum,
        select_mhc_prenorm_split_k,
    )

    residual, fn, *_ = _make_mhc_inputs(num_tokens)
    residual_flat = residual.view(num_tokens, HC_HIDDEN_SIZE)
    split_k = select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE)

    def deepgemm_prenorm() -> object:
        with _override_env(SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm"):
            return mhc_prenorm_gemm_sqrsum(
                residual_flat,
                fn,
                split_k=split_k,
                return_partials=True,
            )

    _record(
        f"mhc_prenorm/prefill_deepgemm[{name},tokens={num_tokens},split_k={split_k}]",
        deepgemm_prenorm,
    )


@pytest.mark.parametrize(
    ("name", "num_tokens"),
    [
        ("decode_b1", 1),
        ("decode_b16", 16),
        ("decode_b64", 64),
        ("prefill_b1_i128", 128),
        ("prefill_b4_i128", 512),
        ("prefill_b16_i128", 2048),
        ("prefill_b1_i8192", 8192),
    ],
)
def test_mhc_pre_total_benchmark(name: str, num_tokens: int) -> None:
    _require_benchmark_env()
    pytest.importorskip("deep_gemm")
    pytest.importorskip("tilelang")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_ops import (
        mhc_pre_big_fuse,
    )
    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        select_mhc_prenorm_split_k,
    )

    residual, fn, mhc_scale, mhc_base = _make_mhc_inputs(num_tokens)
    split_k = select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE)

    def mhc_pre_total() -> object:
        with _override_env(
            SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm",
            SGLANG_OPT_MHC_PRENORM_SPLIT_K=split_k,
        ):
            return mhc_pre_big_fuse(
                residual,
                fn,
                mhc_scale,
                mhc_base,
                1.0e-6,
                1.0e-6,
                1.0e-6,
                2.0,
                20,
            )

    post, comb, layer_input = mhc_pre_total()
    assert post.shape == (num_tokens, HC_MULT, 1)
    assert comb.shape == (num_tokens, HC_MULT, HC_MULT)
    assert layer_input.shape == (num_tokens, HIDDEN_SIZE)

    _record(
        f"mhc_pre_total/deepgemm_plus_big_fuse[{name},tokens={num_tokens},split_k={split_k}]",
        mhc_pre_total,
    )


@pytest.mark.parametrize("num_tokens", [1, 8, 16, 32, 64])
@pytest.mark.parametrize(
    "tilelang_impl",
    [
        "h200_splitk",
        "h200_splitk_bk64",
        "h200_splitk_bk128",
        "h200_splitk_x_tme_bk64",
        "h200_splitk_x_tme_bk128",
        "fn_tme_partial",
        "fn_tme_castwg_partial",
        "deepgemm_ws_like_v0",
        "deepgemm_ws_like_v0_ab",
        "deepgemm_ws_like_v1_4squad_scalar",
    ],
)
def test_mhc_prenorm_decode_tilelang_candidate_benchmark(
    num_tokens: int, tilelang_impl: str
) -> None:
    _require_tilelang_candidate_env()
    pytest.importorskip("deep_gemm")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        mhc_prenorm_gemm_sqrsum,
        mhc_prenorm_gemm_sqrsum_tilelang,
        select_mhc_prenorm_split_k,
    )

    residual, fn, *_ = _make_mhc_inputs(num_tokens)
    residual_flat = residual.view(num_tokens, HC_HIDDEN_SIZE)
    _sync()
    split_k = select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE)

    def deepgemm_prenorm() -> object:
        with _override_env(SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm"):
            return mhc_prenorm_gemm_sqrsum(
                residual_flat,
                fn,
                split_k=split_k,
                return_partials=True,
            )

    def tilelang_prenorm() -> object:
        return mhc_prenorm_gemm_sqrsum_tilelang(
            residual_flat,
            fn,
            split_k=split_k,
            impl=tilelang_impl,
            return_partials=True,
        )

    _check_prenorm_partials(
        tilelang_impl,
        deepgemm_prenorm(),
        tilelang_prenorm(),
    )
    deepgemm_result = _record(
        f"mhc_prenorm/decode_deepgemm_baseline[tokens={num_tokens},split_k={split_k}]",
        deepgemm_prenorm,
    )
    tilelang_result = _record(
        f"mhc_prenorm/decode_tilelang_candidate"
        f"[impl={tilelang_impl},tokens={num_tokens},split_k={split_k}]",
        tilelang_prenorm,
    )
    print(
        f"COMPARE mhc_prenorm/decode_tilelang_vs_deepgemm"
        f"[impl={tilelang_impl},tokens={num_tokens},split_k={split_k}]: "
        f"tilelang_over_deepgemm_device="
        f"{tilelang_result.device_ms / deepgemm_result.device_ms:.3f}x "
        f"tilelang_over_deepgemm_host="
        f"{tilelang_result.host_ms / deepgemm_result.host_ms:.3f}x"
    )


@pytest.mark.parametrize("num_tokens", [1, 16, 64])
def test_mhc_prenorm_tilelang_h200_stage1_correctness(num_tokens: int) -> None:
    _require_tilelang_candidate_env()
    pytest.importorskip("deep_gemm")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        mhc_prenorm_gemm_sqrsum,
        select_mhc_prenorm_split_k,
    )

    residual, fn, *_ = _make_mhc_inputs(num_tokens)
    residual_flat = residual.view(num_tokens, HC_HIDDEN_SIZE)
    split_k = select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE)

    with _override_env(SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm"):
        ref_d, ref_s = mhc_prenorm_gemm_sqrsum(
            residual_flat,
            fn,
            split_k=split_k,
            return_partials=False,
        )
    with _override_env(
        SGLANG_OPT_MHC_PRENORM_BACKEND="tilelang",
        SGLANG_OPT_MHC_PRENORM_TILELANG_IMPL="h200_splitk",
    ):
        got_d, got_s = mhc_prenorm_gemm_sqrsum(
            residual_flat,
            fn,
            split_k=split_k,
            return_partials=False,
        )

    torch.testing.assert_close(got_d, ref_d, atol=0.2, rtol=1.0e-3)
    torch.testing.assert_close(got_s, ref_s, atol=0.01, rtol=1.0e-5)


@pytest.mark.parametrize("num_tokens", [16, 64])
@pytest.mark.parametrize("split_k", [8, 16, 32, 64])
@pytest.mark.parametrize(
    "tilelang_impl",
    [
        "h200_splitk",
        "h200_splitk_bk64",
        "h200_splitk_bk128",
        "h200_splitk_x_tme_bk64",
        "h200_splitk_x_tme_bk128",
    ],
)
def test_mhc_prenorm_tilelang_h200_split_sweep_benchmark(
    num_tokens: int, split_k: int, tilelang_impl: str
) -> None:
    _require_tilelang_candidate_env()
    pytest.importorskip("deep_gemm")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        mhc_prenorm_gemm_sqrsum,
        mhc_prenorm_gemm_sqrsum_tilelang,
    )

    residual, fn, *_ = _make_mhc_inputs(num_tokens)
    residual_flat = residual.view(num_tokens, HC_HIDDEN_SIZE)
    _sync()

    def deepgemm_prenorm() -> object:
        with _override_env(SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm"):
            return mhc_prenorm_gemm_sqrsum(
                residual_flat,
                fn,
                split_k=split_k,
                return_partials=True,
            )

    def tilelang_prenorm() -> object:
        return mhc_prenorm_gemm_sqrsum_tilelang(
            residual_flat,
            fn,
            split_k=split_k,
            impl=tilelang_impl,
            return_partials=True,
        )

    _check_prenorm_partials(
        tilelang_impl,
        deepgemm_prenorm(),
        tilelang_prenorm(),
    )
    _record(
        f"mhc_prenorm/tilelang_h200_split_sweep[impl={tilelang_impl},"
        f"tokens={num_tokens},split_k={split_k}]",
        tilelang_prenorm,
    )


@pytest.mark.parametrize("num_tokens", [1, 8, 16, 32, 64])
@pytest.mark.parametrize(
    "tilelang_impl",
    [
        "h200_splitk_bk128",
        "h200_splitk_x_tme_bk128",
    ],
)
def test_mhc_pre_total_tilelang_h200_partial_benchmark(
    num_tokens: int, tilelang_impl: str
) -> None:
    _require_tilelang_candidate_env()
    pytest.importorskip("deep_gemm")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_ops import (
        mhc_pre_big_fuse,
    )
    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        select_mhc_prenorm_split_k,
    )


@pytest.mark.parametrize("num_tokens", [1, 8, 16, 32, 64])
@pytest.mark.parametrize(
    "tilelang_impl",
    [
        "h200_splitk_bk128",
        "h200_splitk_x_tme_bk128",
    ],
)
def test_mhc_pre_total_tilelang_tf32_lowering_benchmark(
    num_tokens: int, tilelang_impl: str
) -> None:
    _require_tilelang_candidate_env()
    pytest.importorskip("deep_gemm")

    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.kernels.mhc_kernels import (
        _tilelang_mhc_pre_big_fuse_kernel,
    )
    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_ops import (
        _resolve_big_fuse_config,
        mhc_pre_big_fuse,
    )
    from sglang.srt.hardware_backend.layers.deepseek_v4_musa.ops.mhc_prenorm_ops import (
        mhc_prenorm_gemm_sqrsum_tilelang,
        select_mhc_prenorm_split_k,
    )

    residual, fn, mhc_scale, mhc_base = _make_mhc_inputs(num_tokens)
    residual_flat = residual.view(num_tokens, HC_MULT, HIDDEN_SIZE)
    split_k = select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE)
    _sync()

    def deepgemm_pre_total() -> object:
        with _override_env(
            SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm",
            SGLANG_OPT_MHC_PRENORM_SPLIT_K=split_k,
        ):
            return mhc_pre_big_fuse(
                residual,
                fn,
                mhc_scale,
                mhc_base,
                1.0e-6,
                1.0e-6,
                1.0e-6,
                2.0,
                20,
            )

    def tilelang_tf32_lowering_pre_total() -> object:
        gemm_out_mul, gemm_out_sqrsum = mhc_prenorm_gemm_sqrsum_tilelang(
            residual_flat.view(num_tokens, HC_HIDDEN_SIZE),
            fn,
            split_k=split_k,
            impl=tilelang_impl,
            return_partials=True,
        )
        post_mix = torch.empty(
            num_tokens, HC_MULT, dtype=torch.float32, device=residual.device
        )
        comb_mix = torch.empty(
            num_tokens, HC_MULT * HC_MULT, dtype=torch.float32, device=residual.device
        )
        layer_input = torch.empty(
            num_tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device=residual.device
        )
        threads, hidden_block, pass_config = _resolve_big_fuse_config(num_tokens)
        _tilelang_mhc_pre_big_fuse_kernel(
            HIDDEN_SIZE,
            1.0e-6,
            1.0e-6,
            1.0e-6,
            2.0,
            20,
            n_splits=gemm_out_mul.shape[0],
            mhc_mult=HC_MULT,
            threads=threads,
            hidden_block=hidden_block,
            pass_config=pass_config,
        )(
            gemm_out_mul,
            gemm_out_sqrsum,
            mhc_scale,
            mhc_base,
            residual_flat,
            post_mix,
            comb_mix,
            layer_input,
        )
        return (
            post_mix.view(num_tokens, HC_MULT, 1),
            comb_mix.view(num_tokens, HC_MULT, HC_MULT),
            layer_input,
        )

    ref = deepgemm_pre_total()
    got = tilelang_tf32_lowering_pre_total()
    _sync()
    for got_t, ref_t in zip(got, ref):
        assert torch.isfinite(got_t).all()
        torch.testing.assert_close(got_t.float(), ref_t.float(), atol=0.25, rtol=5e-3)

    deepgemm_result = _record(
        f"mhc_pre_total_tf32_lowering/deepgemm_plus_big_fuse"
        f"[tokens={num_tokens},split_k={split_k}]",
        deepgemm_pre_total,
    )
    tilelang_result = _record(
        f"mhc_pre_total_tf32_lowering/tilelang_{tilelang_impl}_plus_big_fuse"
        f"[tokens={num_tokens},split_k={split_k}]",
        tilelang_tf32_lowering_pre_total,
    )
    print(
        f"COMPARE mhc_pre_total_tf32_lowering/tilelang_vs_deepgemm"
        f"[impl={tilelang_impl},tokens={num_tokens},split_k={split_k}]: "
        f"tilelang_over_deepgemm_device="
        f"{tilelang_result.device_ms / deepgemm_result.device_ms:.3f}x "
        f"tilelang_over_deepgemm_host="
        f"{tilelang_result.host_ms / deepgemm_result.host_ms:.3f}x"
    )

    residual, fn, mhc_scale, mhc_base = _make_mhc_inputs(num_tokens)
    split_k = select_mhc_prenorm_split_k(num_tokens, HC_HIDDEN_SIZE)

    def deepgemm_pre_total() -> object:
        with _override_env(
            SGLANG_OPT_MHC_PRENORM_BACKEND="deepgemm",
            SGLANG_OPT_MHC_PRENORM_SPLIT_K=split_k,
        ):
            return mhc_pre_big_fuse(
                residual,
                fn,
                mhc_scale,
                mhc_base,
                1.0e-6,
                1.0e-6,
                1.0e-6,
                2.0,
                20,
            )

    def tilelang_h200_pre_total() -> object:
        with _override_env(
            SGLANG_OPT_MHC_PRENORM_BACKEND="tilelang",
            SGLANG_OPT_MHC_PRENORM_TILELANG_IMPL=tilelang_impl,
            SGLANG_OPT_MHC_PRENORM_SPLIT_K=split_k,
        ):
            return mhc_pre_big_fuse(
                residual,
                fn,
                mhc_scale,
                mhc_base,
                1.0e-6,
                1.0e-6,
                1.0e-6,
                2.0,
                20,
            )

    post, comb, layer_input = tilelang_h200_pre_total()
    assert post.shape == (num_tokens, HC_MULT, 1)
    assert comb.shape == (num_tokens, HC_MULT, HC_MULT)
    assert layer_input.shape == (num_tokens, HIDDEN_SIZE)
    assert torch.isfinite(post).all()
    assert torch.isfinite(comb).all()

    deepgemm_result = _record(
        f"mhc_pre_total/deepgemm_plus_big_fuse"
        f"[tokens={num_tokens},split_k={split_k}]",
        deepgemm_pre_total,
    )
    tilelang_result = _record(
        f"mhc_pre_total/tilelang_{tilelang_impl}_partial_plus_big_fuse"
        f"[tokens={num_tokens},split_k={split_k}]",
        tilelang_h200_pre_total,
    )
    print(
        f"COMPARE mhc_pre_total/tilelang_h200_vs_deepgemm"
        f"[tokens={num_tokens},split_k={split_k}]: "
        f"tilelang_over_deepgemm_device="
        f"{tilelang_result.device_ms / deepgemm_result.device_ms:.3f}x "
        f"tilelang_over_deepgemm_host="
        f"{tilelang_result.host_ms / deepgemm_result.host_ms:.3f}x"
    )
