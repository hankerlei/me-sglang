from __future__ import annotations

import torch

import sglang.jit_kernel.deepseek_v4 as deepseek_v4


class _FakeTopKModule:
    def __init__(self) -> None:
        self.calls = []

    def topk_transform(self, *args) -> None:
        self.calls.append(args)


def test_topk_transform_512_musa_jit_env_dispatch(monkeypatch) -> None:
    module = _FakeTopKModule()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_JIT_TOPK512", "1")
    monkeypatch.setattr(deepseek_v4, "_is_musa_tensor", lambda _: True)
    monkeypatch.setattr(deepseek_v4, "_jit_topk_musa_module", lambda: module)
    monkeypatch.setattr(
        deepseek_v4,
        "_jit_topk_module",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected CUDA topk path")),
    )

    scores = torch.empty((2, 1024), dtype=torch.float32)
    seq_lens = torch.tensor([1024, 512], dtype=torch.int32)
    page_tables = torch.empty((2, 16), dtype=torch.int32)
    out_page_indices = torch.empty((2, 512), dtype=torch.int32)
    out_raw_indices = torch.empty((2, 512), dtype=torch.int32)

    deepseek_v4.topk_transform_512(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        64,
        out_raw_indices,
    )

    assert len(module.calls) == 1
    assert module.calls[0] == (
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        64,
        out_raw_indices,
    )


def test_topk_transform_512_musa_jit_is_opt_in(monkeypatch) -> None:
    module = _FakeTopKModule()
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_JIT_TOPK512", raising=False)
    monkeypatch.setattr(deepseek_v4, "_is_musa_tensor", lambda _: True)
    monkeypatch.setattr(
        deepseek_v4,
        "_jit_topk_musa_module",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected MUSA JIT topk path")),
    )
    monkeypatch.setattr(deepseek_v4, "_jit_topk_module", lambda: module)

    scores = torch.empty((1, 1024), dtype=torch.float32)
    seq_lens = torch.tensor([1024], dtype=torch.int32)
    page_tables = torch.empty((1, 16), dtype=torch.int32)
    out_page_indices = torch.empty((1, 512), dtype=torch.int32)

    deepseek_v4.topk_transform_512(scores, seq_lens, page_tables, out_page_indices, 64)

    assert len(module.calls) == 1


def test_topk_transform_1024_musa_jit_env_dispatch(monkeypatch) -> None:
    module = _FakeTopKModule()
    monkeypatch.setenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_JIT_TOPK1024", "1")
    monkeypatch.setattr(deepseek_v4, "_is_musa_tensor", lambda _: True)
    monkeypatch.setattr(deepseek_v4, "_jit_topk1024_musa_module", lambda: module)
    monkeypatch.setattr(
        deepseek_v4,
        "_jit_topk1024_module",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected generic topk1024 path")),
    )

    scores = torch.empty((2, 2048), dtype=torch.float32)
    seq_lens = torch.tensor([2048, 1024], dtype=torch.int32)
    page_tables = torch.empty((2, 32), dtype=torch.int32)
    out_page_indices = torch.empty((2, 1024), dtype=torch.int32)
    out_raw_indices = torch.empty((2, 1024), dtype=torch.int32)

    deepseek_v4.topk_transform_512(
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        64,
        out_raw_indices,
    )

    assert len(module.calls) == 1
    assert module.calls[0] == (
        scores,
        seq_lens,
        page_tables,
        out_page_indices,
        64,
        out_raw_indices,
    )


def test_topk_transform_1024_musa_jit_is_opt_in(monkeypatch) -> None:
    module = _FakeTopKModule()
    monkeypatch.delenv("SGLANG_DEEPSEEK_V4_MUSA_ENABLE_JIT_TOPK1024", raising=False)
    monkeypatch.setattr(deepseek_v4, "_is_musa_tensor", lambda _: True)
    monkeypatch.setattr(
        deepseek_v4,
        "_jit_topk1024_musa_module",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected MUSA JIT topk1024 path")),
    )
    monkeypatch.setattr(deepseek_v4, "_jit_topk1024_module", lambda: module)

    scores = torch.empty((1, 2048), dtype=torch.float32)
    seq_lens = torch.tensor([2048], dtype=torch.int32)
    page_tables = torch.empty((1, 32), dtype=torch.int32)
    out_page_indices = torch.empty((1, 1024), dtype=torch.int32)

    deepseek_v4.topk_transform_512(scores, seq_lens, page_tables, out_page_indices, 64)

    assert len(module.calls) == 1
