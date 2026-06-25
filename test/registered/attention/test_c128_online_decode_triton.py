"""Unit tests for Triton online c128 decode (matches c128_online.cuh semantics)."""

import unittest

import torch

from sglang.jit_kernel.deepseek_v4 import CompressorDecodePlan
from sglang.srt.layers.attention.dsv4.c128_online_triton import c128_online_decode_triton


def _torch_online_decode(
    kv_score_buffer: torch.Tensor,
    kv_score_input: torch.Tensor,
    ape: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    out = kv_score_input.new_zeros(kv_score_input.shape[0], head_dim)
    for batch_id in range(kv_score_input.shape[0]):
        index = int(indices[batch_id].item())
        seq_len = int(seq_lens[batch_id].item())
        pos_in_chunk = (seq_len - 1) % 128
        buf = kv_score_buffer[index]
        old_max = buf[:head_dim].clone()
        old_sum = buf[head_dim : 2 * head_dim].clone()
        old_kv = buf[2 * head_dim : 3 * head_dim].clone()
        new_kv = kv_score_input[batch_id, :head_dim]
        new_score = kv_score_input[batch_id, head_dim:] + ape[pos_in_chunk]
        if pos_in_chunk != 0:
            new_max = torch.maximum(old_max, new_score)
            old_sum_scaled = old_sum * torch.exp(old_max - new_max)
            new_exp = torch.exp(new_score - new_max)
            new_sum = old_sum_scaled + new_exp
            out_kv = (old_kv * old_sum_scaled + new_kv * new_exp) / new_sum
            out_max = new_max
            out_sum = new_sum
        else:
            out_kv = new_kv
            out_max = new_score
            out_sum = torch.ones_like(new_score)
        if pos_in_chunk == 127:
            out[batch_id] = out_kv
        else:
            buf[:head_dim] = out_max
            buf[head_dim : 2 * head_dim] = out_sum
            buf[2 * head_dim : 3 * head_dim] = out_kv
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton online decode test")
class TestC128OnlineDecodeTriton(unittest.TestCase):
    HEAD_DIM = 512

    def _run_case(self, seq_lens: list[int], seed: int = 0) -> None:
        torch.manual_seed(seed)
        device = "cuda"
        head_dim = self.HEAD_DIM
        batch = len(seq_lens)
        num_slots = 8
        state = torch.randn(num_slots, head_dim * 3, device=device, dtype=torch.float32)
        state_ref = state.clone()
        kv_in = torch.randn(batch, head_dim * 2, device=device, dtype=torch.float32)
        ape = torch.randn(128, head_dim, device=device, dtype=torch.float32)
        indices = torch.arange(batch, device=device, dtype=torch.int32)
        seq_lens_t = torch.tensor(seq_lens, device=device, dtype=torch.int32)

        out_triton = torch.zeros(batch, head_dim, device=device, dtype=torch.float32)
        c128_online_decode_triton(
            state, kv_in, out_triton, ape, indices, seq_lens_t, head_dim
        )

        out_ref = _torch_online_decode(
            state_ref, kv_in, ape, indices, seq_lens_t, head_dim
        )

        for i, sl in enumerate(seq_lens):
            if sl % 128 == 0:
                torch.testing.assert_close(
                    out_triton[i], out_ref[i], rtol=1e-4, atol=1e-4
                )
            torch.testing.assert_close(
                state[indices[i].item()],
                state_ref[indices[i].item()],
                rtol=1e-4,
                atol=1e-4,
                msg=f"state mismatch batch={i} seq_len={sl}",
            )

    def test_chunk_start(self) -> None:
        self._run_case([1, 129])

    def test_mid_chunk(self) -> None:
        self._run_case([2, 64, 100])

    def test_chunk_close(self) -> None:
        self._run_case([128, 256])

    def test_compressor_decode_plan_entry(self) -> None:
        from sglang.srt.layers.attention.dsv4.c128_online_triton import (
            compress_online_decode_forward,
        )

        device = "cuda"
        head_dim = self.HEAD_DIM
        state = torch.zeros(4, head_dim * 3, device=device)
        kv_in = torch.randn(2, head_dim * 2, device=device)
        ape = torch.randn(128, head_dim, device=device)
        indices = torch.tensor([0, 1], device=device, dtype=torch.int32)
        plan = CompressorDecodePlan(128, torch.tensor([128, 1], device=device, dtype=torch.int32))
        out = torch.zeros(2, head_dim, device=device)
        compress_online_decode_forward(state, kv_in, ape, indices, plan, out, head_dim)
        self.assertFalse(torch.all(out[1] == 0))


if __name__ == "__main__":
    unittest.main()
