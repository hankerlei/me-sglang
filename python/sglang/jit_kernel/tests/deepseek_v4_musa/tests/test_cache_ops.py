from __future__ import annotations

import pytest
import torch

from ..utils import MUSA_OPS, get_musa_device


fused_store_cache_musa = MUSA_OPS.fused_store_cache_musa


def _indexer_store_ref(
    input: torch.Tensor,
    indices: torch.Tensor,
    num_pages: int,
    page_size: int,
) -> torch.Tensor:
    head_dim = 128
    row_bytes = head_dim + 4
    cache = torch.full(
        (num_pages, page_size * row_bytes),
        0xCD,
        dtype=torch.uint8,
        device=input.device,
    )
    values = input.float()
    scale = values.abs().amax(dim=-1).clamp(min=1.0e-4) / 448.0
    quantized = torch.clamp(values / scale.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn)
    packed = torch.cat(
        [
            quantized.view(torch.uint8).reshape(input.shape[0], head_dim),
            scale.contiguous().view(torch.uint8).reshape(input.shape[0], 4),
        ],
        dim=-1,
    )
    for row, loc in enumerate(indices.tolist()):
        page = loc // page_size
        offset = loc % page_size
        start = offset * row_bytes
        cache[page, start : start + row_bytes] = packed[row]
    return cache


@pytest.mark.parametrize("num_tokens", [*range(1, 17), 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_indexer_fused_store_cache_decode_m1_m16(num_tokens: int, dtype: torch.dtype) -> None:
    device = get_musa_device()
    torch.manual_seed(20260521 + num_tokens)
    page_size = 64
    num_pages = 2
    input = (torch.randn((num_tokens, 128), device=device, dtype=torch.float32) * 3.0).to(dtype)
    # Use distinct non-contiguous locations to cover page/offset calculation.
    indices = ((torch.arange(num_tokens, device=device, dtype=torch.int32) * 7 + 3) % (num_pages * page_size)).contiguous()
    cache = torch.full(
        (num_pages, page_size * (128 + 4)),
        0xCD,
        dtype=torch.uint8,
        device=device,
    )
    expected = _indexer_store_ref(input, indices, num_pages, page_size)

    fused_store_cache_musa(input, cache, indices, page_size=page_size, type="indexer")

    torch.testing.assert_close(cache.cpu(), expected.cpu(), rtol=0, atol=0)
