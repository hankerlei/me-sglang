import os
from functools import lru_cache

import torch

from .kernel_common import SELECT_TOPK_BITSET_WORDS, _tilelang_jit, _tilelang_musa_pass_configs

def _tilelang_topk_split_hist_pass_configs(tilelang):
    pass_configs = _tilelang_musa_pass_configs(tilelang) or {}
    if os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_SPLIT_HIST_PASS_CONFIG", "1") != "1":
        return pass_configs or None
    pass_configs = dict(pass_configs)
    pass_configs.update(
        {
            tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
            tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
            tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True,
            tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
            tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
        }
    )
    return pass_configs

def _tilelang_topk_split_hist_jit_name(name: str) -> str:
    if os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_SPLIT_HIST_PASS_CONFIG", "1") == "1":
        return f"{name}_pc"
    return name

def _tilelang_topk_select_pass_configs(tilelang):
    pass_configs = _tilelang_musa_pass_configs(tilelang) or {}
    if os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_SELECT_PASS_CONFIG", "1") != "1":
        return pass_configs or None
    pass_configs = dict(pass_configs)
    pass_configs.update(
        {
            tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
            tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
            tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True,
            tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
            tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
        }
    )
    return pass_configs

def _tilelang_topk_select_jit_name(name: str) -> str:
    if os.environ.get("SGLANG_DEEPSEEK_V4_MUSA_SELECT_PASS_CONFIG", "1") == "1":
        return f"{name}_pc"
    return name

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_sequential_kernel(
    topk: int, max_seq_len: int, page_size: int, write_raw: bool, threads: int = 128
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    if write_raw:
        @_tilelang_jit(tilelang, "dsv4_topk_transform_512_seq_raw")
        def topk_transform_kernel(
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        if topk_id < seq_lens[batch_id] and topk_id < max_seq_len:
                            page_id = topk_id // page_size
                            offset = topk_id - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                            out_raw_indices[batch_id, topk_id] = topk_id
                        else:
                            out_page_indices[batch_id, topk_id] = -1
                            out_raw_indices[batch_id, topk_id] = -1

        return topk_transform_kernel

    @_tilelang_jit(tilelang, "dsv4_topk_transform_512_seq")
    def topk_transform_kernel(
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk:
                    if topk_id < seq_lens[batch_id] and topk_id < max_seq_len:
                        page_id = topk_id // page_size
                        offset = topk_id - page_id * page_size
                        out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, topk_id] = -1

    return topk_transform_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_small_n_kernel(
    topk: int, max_seq_len: int, score_stride: int, page_size: int, write_raw: bool, threads: int = 128
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    num_warps = threads // 32

    if write_raw:
        @_tilelang_jit(tilelang, "dsv4_topk_transform_512_small_n_raw")
        def topk_transform_kernel(
            scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                warp_id = tx // 32
                lane_id = tx % 32
                selected_indices = T.alloc_shared((topk,), dtype=T.int32)
                warp_scores = T.alloc_shared((num_warps,), dtype=T.float32)
                warp_indices = T.alloc_shared((num_warps,), dtype=T.int32)
                seq_len = seq_lens[batch_id]

                for kth in T.serial(0, topk):
                    local_best_score = T.alloc_local((1,), dtype=T.float32)
                    local_best_idx = T.alloc_local((1,), dtype=T.int32)
                    local_best_score[0] = -3.4028234663852886e38
                    local_best_idx[0] = -1

                    if kth < seq_len:
                        for pos_base in T.serial(0, max_seq_len, threads):
                            pos = pos_base + tx
                            if pos < seq_len:
                                used = T.alloc_local((1,), dtype=T.int32)
                                used[0] = 0
                                for prev in T.serial(0, topk):
                                    if prev < kth and selected_indices[prev] == pos:
                                        used[0] = 1
                                if used[0] == 0:
                                    score = scores[batch_id, pos]
                                    if score > local_best_score[0] or (
                                        score == local_best_score[0]
                                        and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                    ):
                                        local_best_score[0] = score
                                        local_best_idx[0] = pos

                    for i in T.unroll(5):
                        other_score = T.shfl_xor(local_best_score[0], 1 << i)
                        other_idx = T.shfl_xor(local_best_idx[0], 1 << i)
                        if other_idx >= 0 and (
                            other_score > local_best_score[0]
                            or (other_score == local_best_score[0] and (local_best_idx[0] < 0 or other_idx < local_best_idx[0]))
                        ):
                            local_best_score[0] = other_score
                            local_best_idx[0] = other_idx

                    if lane_id == 0:
                        warp_scores[warp_id] = local_best_score[0]
                        warp_indices[warp_id] = local_best_idx[0]
                    T.sync_threads()

                    if tx == 0:
                        for i in T.serial(1, num_warps):
                            other_score = warp_scores[i]
                            other_idx = warp_indices[i]
                            if other_idx >= 0 and (
                                other_score > warp_scores[0]
                                or (other_score == warp_scores[0] and (warp_indices[0] < 0 or other_idx < warp_indices[0]))
                            ):
                                warp_scores[0] = other_score
                                warp_indices[0] = other_idx
                        selected_indices[kth] = warp_indices[0]
                        out_raw_indices[batch_id, kth] = warp_indices[0]
                        if warp_indices[0] >= 0:
                            page_id = warp_indices[0] // page_size
                            offset = warp_indices[0] - page_id * page_size
                            out_page_indices[batch_id, kth] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, kth] = -1
                    T.sync_threads()

        return topk_transform_kernel

    @_tilelang_jit(tilelang, "dsv4_topk_transform_512_small_n")
    def topk_transform_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            warp_id = tx // 32
            lane_id = tx % 32
            selected_indices = T.alloc_shared((topk,), dtype=T.int32)
            warp_scores = T.alloc_shared((num_warps,), dtype=T.float32)
            warp_indices = T.alloc_shared((num_warps,), dtype=T.int32)
            seq_len = seq_lens[batch_id]

            for kth in T.serial(0, topk):
                local_best_score = T.alloc_local((1,), dtype=T.float32)
                local_best_idx = T.alloc_local((1,), dtype=T.int32)
                local_best_score[0] = -3.4028234663852886e38
                local_best_idx[0] = -1

                if kth < seq_len:
                    for pos_base in T.serial(0, max_seq_len, threads):
                        pos = pos_base + tx
                        if pos < seq_len:
                            used = T.alloc_local((1,), dtype=T.int32)
                            used[0] = 0
                            for prev in T.serial(0, topk):
                                if prev < kth and selected_indices[prev] == pos:
                                    used[0] = 1
                            if used[0] == 0:
                                score = scores[batch_id, pos]
                                if score > local_best_score[0] or (
                                    score == local_best_score[0]
                                    and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                ):
                                    local_best_score[0] = score
                                    local_best_idx[0] = pos

                for i in T.unroll(5):
                    other_score = T.shfl_xor(local_best_score[0], 1 << i)
                    other_idx = T.shfl_xor(local_best_idx[0], 1 << i)
                    if other_idx >= 0 and (
                        other_score > local_best_score[0]
                        or (other_score == local_best_score[0] and (local_best_idx[0] < 0 or other_idx < local_best_idx[0]))
                    ):
                        local_best_score[0] = other_score
                        local_best_idx[0] = other_idx

                if lane_id == 0:
                    warp_scores[warp_id] = local_best_score[0]
                    warp_indices[warp_id] = local_best_idx[0]
                T.sync_threads()

                if tx == 0:
                    for i in T.serial(1, num_warps):
                        other_score = warp_scores[i]
                        other_idx = warp_indices[i]
                        if other_idx >= 0 and (
                            other_score > warp_scores[0]
                            or (other_score == warp_scores[0] and (warp_indices[0] < 0 or other_idx < warp_indices[0]))
                        ):
                            warp_scores[0] = other_score
                            warp_indices[0] = other_idx
                    selected_indices[kth] = warp_indices[0]
                    if warp_indices[0] >= 0:
                        page_id = warp_indices[0] // page_size
                        offset = warp_indices[0] - page_id * page_size
                        out_page_indices[batch_id, kth] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, kth] = -1
                T.sync_threads()

    return topk_transform_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_select_kernel(
    topk: int, max_seq_len: int, score_stride: int, page_size: int, write_raw: bool, threads: int = 128
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    radix = 1024
    candidate_capacity = 2048
    selection_scan_bound = candidate_capacity
    jit_name = f"dsv4_topk_transform_512_select_k{topk}_s{max_seq_len}_t{threads}"

    if write_raw:
        @_tilelang_jit(tilelang, f"{jit_name}_raw")
        def topk_transform_kernel(
            scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                histogram = T.alloc_shared((radix,), dtype=T.int32)
                counter = T.alloc_shared((1,), dtype=T.int32)
                candidate_count = T.alloc_shared((1,), dtype=T.int32)
                remain_count = T.alloc_shared((1,), dtype=T.int32)
                threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                sub_threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                threshold_count = T.alloc_shared((1,), dtype=T.int32)
                thread_scores = T.alloc_shared((threads,), dtype=T.float32)
                thread_indices = T.alloc_shared((threads,), dtype=T.int32)
                thread_slots = T.alloc_shared((threads,), dtype=T.int32)
                candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
                threshold_candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
                seq_len = T.alloc_local((1,), dtype=T.int32)
                seq_len[0] = seq_lens[batch_id]

                for bin_base in T.serial(0, radix, threads):
                    bin_id = bin_base + tx
                    if bin_id < radix:
                        histogram[bin_id] = 0
                if tx == 0:
                    counter[0] = 0
                    candidate_count[0] = 0
                    remain_count[0] = 0
                    threshold_bin[0] = 0
                    sub_threshold_bin[0] = 0
                    threshold_count[0] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0]:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        bin_id = T.Cast("int32", key >> 22)
                        T.atomic_add(histogram[bin_id], 1)
                T.sync_threads()

                if tx == 0:
                    valid_k = T.alloc_local((1,), dtype=T.int32)
                    running = T.alloc_local((1,), dtype=T.int32)
                    found = T.alloc_local((1,), dtype=T.int32)
                    valid_k[0] = T.min(topk, seq_len[0])
                    running[0] = 0
                    found[0] = 0
                    for bin_id in T.serial(radix - 1, -1, -1):
                        count = histogram[bin_id]
                        if found[0] == 0 and running[0] + count >= valid_k[0]:
                            threshold_bin[0] = bin_id
                            candidate_count[0] = running[0]
                            remain_count[0] = valid_k[0] - running[0]
                            found[0] = 1
                        running[0] += count
                    counter[0] = 0
                T.sync_threads()

                for bin_base in T.serial(0, radix, threads):
                    bin_id = bin_base + tx
                    if bin_id < radix:
                        histogram[bin_id] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0]:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        bin_id = T.Cast("int32", key >> 22)
                        if bin_id == threshold_bin[0]:
                            sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                            T.atomic_add(histogram[sub_bin_id], 1)
                T.sync_threads()

                if tx == 0:
                    running = T.alloc_local((1,), dtype=T.int32)
                    found = T.alloc_local((1,), dtype=T.int32)
                    old_candidate_count = T.alloc_local((1,), dtype=T.int32)
                    old_remain_count = T.alloc_local((1,), dtype=T.int32)
                    running[0] = 0
                    found[0] = 0
                    old_candidate_count[0] = candidate_count[0]
                    old_remain_count[0] = remain_count[0]
                    for bin_id in T.serial(radix - 1, -1, -1):
                        count = histogram[bin_id]
                        if found[0] == 0 and running[0] + count >= old_remain_count[0]:
                            sub_threshold_bin[0] = bin_id
                            candidate_count[0] = old_candidate_count[0] + running[0]
                            remain_count[0] = old_remain_count[0] - running[0]
                            found[0] = 1
                        running[0] += count
                    counter[0] = 0
                    threshold_count[0] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0]:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        bin_id = T.Cast("int32", key >> 22)
                        sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                        if bin_id > threshold_bin[0] or (bin_id == threshold_bin[0] and sub_bin_id > sub_threshold_bin[0]):
                            cand_slot = T.atomic_add(counter[0], 1, return_prev=True)
                            if cand_slot < candidate_capacity:
                                candidates[cand_slot] = pos
                        elif bin_id == threshold_bin[0] and sub_bin_id == sub_threshold_bin[0]:
                            threshold_slot = T.atomic_add(threshold_count[0], 1, return_prev=True)
                            if threshold_slot < candidate_capacity:
                                threshold_candidates[threshold_slot] = pos
                T.sync_threads()

                for kth in T.serial(0, topk):
                    if kth < remain_count[0]:
                        local_best_score = T.alloc_local((1,), dtype=T.float32)
                        local_best_idx = T.alloc_local((1,), dtype=T.int32)
                        local_best_slot = T.alloc_local((1,), dtype=T.int32)
                        local_best_score[0] = -3.4028234663852886e38
                        local_best_idx[0] = -1
                        local_best_slot[0] = -1
                        for slot_base in T.serial(0, selection_scan_bound, threads):
                            slot = slot_base + tx
                            if slot < threshold_count[0] and slot < candidate_capacity:
                                pos = threshold_candidates[slot]
                                if pos >= 0:
                                    score = scores[batch_id, pos]
                                    if score > local_best_score[0] or (
                                        score == local_best_score[0]
                                        and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                    ):
                                        local_best_score[0] = score
                                        local_best_idx[0] = pos
                                        local_best_slot[0] = slot
                        thread_scores[tx] = local_best_score[0]
                        thread_indices[tx] = local_best_idx[0]
                        thread_slots[tx] = local_best_slot[0]
                        T.sync_threads()
                        if tx == 0:
                            best_score = T.alloc_local((1,), dtype=T.float32)
                            best_idx = T.alloc_local((1,), dtype=T.int32)
                            best_slot = T.alloc_local((1,), dtype=T.int32)
                            best_score[0] = thread_scores[0]
                            best_idx[0] = thread_indices[0]
                            best_slot[0] = thread_slots[0]
                            for i in T.serial(1, threads):
                                other_score = thread_scores[i]
                                other_idx = thread_indices[i]
                                other_slot = thread_slots[i]
                                if other_idx >= 0 and (
                                    other_score > best_score[0]
                                    or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                                ):
                                    best_score[0] = other_score
                                    best_idx[0] = other_idx
                                    best_slot[0] = other_slot
                            out_slot = candidate_count[0] + kth
                            if out_slot < candidate_capacity:
                                candidates[out_slot] = best_idx[0]
                            if best_slot[0] >= 0 and best_slot[0] < candidate_capacity:
                                threshold_candidates[best_slot[0]] = -1
                        T.sync_threads()

                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if topk_id < candidate_count[0] + remain_count[0]:
                            raw_idx[0] = candidates[topk_id]
                        out_raw_indices[batch_id, topk_id] = raw_idx[0]
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, topk_id] = -1

        return topk_transform_kernel

    @_tilelang_jit(tilelang, jit_name)
    def topk_transform_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            histogram = T.alloc_shared((radix,), dtype=T.int32)
            counter = T.alloc_shared((1,), dtype=T.int32)
            candidate_count = T.alloc_shared((1,), dtype=T.int32)
            remain_count = T.alloc_shared((1,), dtype=T.int32)
            threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            sub_threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            threshold_count = T.alloc_shared((1,), dtype=T.int32)
            thread_scores = T.alloc_shared((threads,), dtype=T.float32)
            thread_indices = T.alloc_shared((threads,), dtype=T.int32)
            thread_slots = T.alloc_shared((threads,), dtype=T.int32)
            candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
            threshold_candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
            seq_len = T.alloc_local((1,), dtype=T.int32)
            seq_len[0] = seq_lens[batch_id]

            for bin_base in T.serial(0, radix, threads):
                bin_id = bin_base + tx
                if bin_id < radix:
                    histogram[bin_id] = 0
            if tx == 0:
                counter[0] = 0
                candidate_count[0] = 0
                remain_count[0] = 0
                threshold_bin[0] = 0
                sub_threshold_bin[0] = 0
                threshold_count[0] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0]:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    bin_id = T.Cast("int32", key >> 22)
                    T.atomic_add(histogram[bin_id], 1)
            T.sync_threads()

            if tx == 0:
                valid_k = T.alloc_local((1,), dtype=T.int32)
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                valid_k[0] = T.min(topk, seq_len[0])
                running[0] = 0
                found[0] = 0
                for bin_id in T.serial(radix - 1, -1, -1):
                    count = histogram[bin_id]
                    if found[0] == 0 and running[0] + count >= valid_k[0]:
                        threshold_bin[0] = bin_id
                        candidate_count[0] = running[0]
                        remain_count[0] = valid_k[0] - running[0]
                        found[0] = 1
                    running[0] += count
                counter[0] = 0
            T.sync_threads()

            for bin_base in T.serial(0, radix, threads):
                bin_id = bin_base + tx
                if bin_id < radix:
                    histogram[bin_id] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0]:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    bin_id = T.Cast("int32", key >> 22)
                    if bin_id == threshold_bin[0]:
                        sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                        T.atomic_add(histogram[sub_bin_id], 1)
            T.sync_threads()

            if tx == 0:
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                old_candidate_count = T.alloc_local((1,), dtype=T.int32)
                old_remain_count = T.alloc_local((1,), dtype=T.int32)
                running[0] = 0
                found[0] = 0
                old_candidate_count[0] = candidate_count[0]
                old_remain_count[0] = remain_count[0]
                for bin_id in T.serial(radix - 1, -1, -1):
                    count = histogram[bin_id]
                    if found[0] == 0 and running[0] + count >= old_remain_count[0]:
                        sub_threshold_bin[0] = bin_id
                        candidate_count[0] = old_candidate_count[0] + running[0]
                        remain_count[0] = old_remain_count[0] - running[0]
                        found[0] = 1
                    running[0] += count
                counter[0] = 0
                threshold_count[0] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0]:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    bin_id = T.Cast("int32", key >> 22)
                    sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                    if bin_id > threshold_bin[0] or (bin_id == threshold_bin[0] and sub_bin_id > sub_threshold_bin[0]):
                        cand_slot = T.atomic_add(counter[0], 1, return_prev=True)
                        if cand_slot < candidate_capacity:
                            candidates[cand_slot] = pos
                    elif bin_id == threshold_bin[0] and sub_bin_id == sub_threshold_bin[0]:
                        threshold_slot = T.atomic_add(threshold_count[0], 1, return_prev=True)
                        if threshold_slot < candidate_capacity:
                            threshold_candidates[threshold_slot] = pos
            T.sync_threads()

            for kth in T.serial(0, topk):
                if kth < remain_count[0]:
                    local_best_score = T.alloc_local((1,), dtype=T.float32)
                    local_best_idx = T.alloc_local((1,), dtype=T.int32)
                    local_best_slot = T.alloc_local((1,), dtype=T.int32)
                    local_best_score[0] = -3.4028234663852886e38
                    local_best_idx[0] = -1
                    local_best_slot[0] = -1
                    for slot_base in T.serial(0, selection_scan_bound, threads):
                        slot = slot_base + tx
                        if slot < threshold_count[0] and slot < candidate_capacity:
                            pos = threshold_candidates[slot]
                            if pos >= 0:
                                score = scores[batch_id, pos]
                                if score > local_best_score[0] or (
                                    score == local_best_score[0]
                                    and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                ):
                                    local_best_score[0] = score
                                    local_best_idx[0] = pos
                                    local_best_slot[0] = slot
                    thread_scores[tx] = local_best_score[0]
                    thread_indices[tx] = local_best_idx[0]
                    thread_slots[tx] = local_best_slot[0]
                    T.sync_threads()
                    if tx == 0:
                        best_score = T.alloc_local((1,), dtype=T.float32)
                        best_idx = T.alloc_local((1,), dtype=T.int32)
                        best_slot = T.alloc_local((1,), dtype=T.int32)
                        best_score[0] = thread_scores[0]
                        best_idx[0] = thread_indices[0]
                        best_slot[0] = thread_slots[0]
                        for i in T.serial(1, threads):
                            other_score = thread_scores[i]
                            other_idx = thread_indices[i]
                            other_slot = thread_slots[i]
                            if other_idx >= 0 and (
                                other_score > best_score[0]
                                or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                            ):
                                best_score[0] = other_score
                                best_idx[0] = other_idx
                                best_slot[0] = other_slot
                        out_slot = candidate_count[0] + kth
                        if out_slot < candidate_capacity:
                            candidates[out_slot] = best_idx[0]
                        if best_slot[0] >= 0 and best_slot[0] < candidate_capacity:
                            threshold_candidates[best_slot[0]] = -1
                    T.sync_threads()

            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk:
                    raw_idx = T.alloc_local((1,), dtype=T.int32)
                    raw_idx[0] = -1
                    if topk_id < candidate_count[0] + remain_count[0]:
                        raw_idx[0] = candidates[topk_id]
                    if raw_idx[0] >= 0:
                        page_id = raw_idx[0] // page_size
                        offset = raw_idx[0] - page_id * page_size
                        out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, topk_id] = -1

    return topk_transform_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_mate_compat_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    page_size: int,
    write_raw: bool,
    threads: int = 512,
    tie_capacity: int = 8192,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    radix = 256
    jit_name = _tilelang_topk_select_jit_name(
        f"dsv4_topk_transform_512_mate_compat_k{topk}_s{max_seq_len}_cap{tie_capacity}_t{threads}"
    )

    if write_raw:
        @_tilelang_jit(tilelang, f"{jit_name}_raw", pass_configs=_tilelang_topk_select_pass_configs(tilelang))
        def topk_transform_kernel(
            scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                histogram = T.alloc_shared((radix + 1,), dtype=T.int32)
                histogram_next = T.alloc_shared((radix + 1,), dtype=T.int32)
                threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                above_count = T.alloc_shared((1,), dtype=T.int32)
                remain_count = T.alloc_shared((1,), dtype=T.int32)
                counter = T.alloc_shared((1,), dtype=T.int32)
                tie_count = T.alloc_shared((1,), dtype=T.int32)
                next_tie_count = T.alloc_shared((1,), dtype=T.int32)
                round_above = T.alloc_shared((1,), dtype=T.int32)
                candidates = T.alloc_shared((topk,), dtype=T.int32)
                ties = T.alloc_shared((tie_capacity,), dtype=T.int32)
                ties_next = T.alloc_shared((tie_capacity,), dtype=T.int32)
                thread_scores = T.alloc_shared((threads,), dtype=T.float32)
                thread_indices = T.alloc_shared((threads,), dtype=T.int32)
                thread_slots = T.alloc_shared((threads,), dtype=T.int32)
                seq_len = T.alloc_local((1,), dtype=T.int32)
                seq_len[0] = seq_lens[batch_id]

                if tx <= radix:
                    histogram[tx] = 0
                    histogram_next[tx] = 0
                if tx == 0:
                    threshold_bin[0] = 0
                    above_count[0] = 0
                    remain_count[0] = 0
                    counter[0] = 0
                    tie_count[0] = 0
                    next_tie_count[0] = 0
                    round_above[0] = 0
                T.sync_threads()

                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk and seq_len[0] <= topk:
                        candidates[topk_id] = T.if_then_else(topk_id < seq_len[0], topk_id, -1)

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0] and seq_len[0] > topk:
                        half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                        half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                        bin_id = T.Cast("int32", half_key >> 8)
                        T.atomic_add(histogram[bin_id], 1)
                T.sync_threads()

                if tx == 0:
                    remain_count[0] = T.min(topk, seq_len[0])
                    counter[0] = 0
                    tie_count[0] = 0
                T.sync_threads()

                for scan_step in T.unroll(8):
                    stride = 1 << scan_step
                    if tx <= radix:
                        scan_value = T.alloc_local((1,), dtype=T.int32)
                        if scan_step % 2 == 0:
                            scan_value[0] = histogram[tx]
                            if tx + stride <= radix:
                                scan_value[0] += histogram[tx + stride]
                            histogram_next[tx] = scan_value[0]
                        else:
                            scan_value[0] = histogram_next[tx]
                            if tx + stride <= radix:
                                scan_value[0] += histogram_next[tx + stride]
                            histogram[tx] = scan_value[0]
                    T.sync_threads()

                if tx < radix:
                    above = histogram[tx + 1]
                    total = histogram[tx]
                    if seq_len[0] > topk and total > remain_count[0] and above <= remain_count[0]:
                        threshold_bin[0] = tx
                        above_count[0] = above
                        remain_count[0] = remain_count[0] - above
                T.sync_threads()

                if tx <= radix:
                    histogram[tx] = 0
                    histogram_next[tx] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0] and seq_len[0] > topk:
                        half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                        half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                        bin_id = T.Cast("int32", half_key >> 8)
                        if bin_id > threshold_bin[0]:
                            above_slot = T.atomic_add(counter[0], 1, return_prev=True)
                            if above_slot < topk:
                                candidates[above_slot] = pos
                        elif bin_id == threshold_bin[0]:
                            tie_slot = T.atomic_add(tie_count[0], 1, return_prev=True)
                            if tie_slot < tie_capacity:
                                ties[tie_slot] = pos
                                bits = T.reinterpret("uint32", scores[batch_id, pos])
                                key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                                sub_bin = T.Cast("int32", (key >> 24) & 255)
                                T.atomic_add(histogram[sub_bin], 1)
                T.sync_threads()

                for round_id in T.unroll(4):
                    if remain_count[0] > 0:
                        if tx == 0:
                            threshold_bin[0] = 0
                            round_above[0] = 0
                            next_tie_count[0] = 0
                            counter[0] = 0
                        T.sync_threads()

                        for scan_step in T.unroll(8):
                            stride = 1 << scan_step
                            if tx <= radix:
                                scan_value = T.alloc_local((1,), dtype=T.int32)
                                if scan_step % 2 == 0:
                                    scan_value[0] = histogram[tx]
                                    if tx + stride <= radix:
                                        scan_value[0] += histogram[tx + stride]
                                    histogram_next[tx] = scan_value[0]
                                else:
                                    scan_value[0] = histogram_next[tx]
                                    if tx + stride <= radix:
                                        scan_value[0] += histogram_next[tx + stride]
                                    histogram[tx] = scan_value[0]
                            T.sync_threads()

                        if tx < radix:
                            above = histogram[tx + 1]
                            total = histogram[tx]
                            if seq_len[0] > topk and total > remain_count[0] and above <= remain_count[0]:
                                threshold_bin[0] = tx
                                round_above[0] = above
                                if round_id == 3:
                                    next_tie_count[0] = remain_count[0] - above
                        T.sync_threads()

                        if tx <= radix:
                            histogram[tx] = 0
                            histogram_next[tx] = 0
                        T.sync_threads()

                        for slot_base in T.serial(0, tie_capacity, threads):
                            slot = slot_base + tx
                            if slot < tie_count[0] and slot < tie_capacity:
                                pos = T.alloc_local((1,), dtype=T.int32)
                                if round_id == 0 or round_id == 2:
                                    pos[0] = ties[slot]
                                else:
                                    pos[0] = ties_next[slot]
                                bits = T.reinterpret("uint32", scores[batch_id, pos[0]])
                                key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                                shift = 24 - round_id * 8
                                byte = T.Cast("int32", (key >> shift) & 255)
                                if byte > threshold_bin[0]:
                                    refine_above_slot = above_count[0] + T.atomic_add(counter[0], 1, return_prev=True)
                                    if refine_above_slot < topk:
                                        candidates[refine_above_slot] = pos[0]
                                elif byte == threshold_bin[0]:
                                    if round_id == 3:
                                        last_pos = T.atomic_add(next_tie_count[0], -1, return_prev=True)
                                        if last_pos > 0:
                                            final_slot = topk - last_pos
                                            if final_slot < topk:
                                                candidates[final_slot] = pos[0]
                                    else:
                                        next_slot = T.atomic_add(next_tie_count[0], 1, return_prev=True)
                                        if next_slot < tie_capacity:
                                            if round_id == 0 or round_id == 2:
                                                ties_next[next_slot] = pos[0]
                                            else:
                                                ties[next_slot] = pos[0]
                                            next_byte = T.Cast("int32", (key >> (shift - 8)) & 255)
                                            T.atomic_add(histogram[next_byte], 1)
                        T.sync_threads()

                        if tx == 0:
                            above_count[0] += round_above[0]
                            remain_count[0] -= round_above[0]
                            tie_count[0] = next_tie_count[0]
                        T.sync_threads()

                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if topk_id < above_count[0] + remain_count[0]:
                            raw_idx[0] = candidates[topk_id]
                        out_raw_indices[batch_id, topk_id] = raw_idx[0]
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, topk_id] = -1

        return topk_transform_kernel

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_select_pass_configs(tilelang))
    def topk_transform_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            histogram = T.alloc_shared((radix,), dtype=T.int32)
            threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            above_count = T.alloc_shared((1,), dtype=T.int32)
            remain_count = T.alloc_shared((1,), dtype=T.int32)
            counter = T.alloc_shared((1,), dtype=T.int32)
            tie_count = T.alloc_shared((1,), dtype=T.int32)
            candidates = T.alloc_shared((topk,), dtype=T.int32)
            ties = T.alloc_shared((tie_capacity,), dtype=T.int32)
            thread_scores = T.alloc_shared((threads,), dtype=T.float32)
            thread_indices = T.alloc_shared((threads,), dtype=T.int32)
            thread_slots = T.alloc_shared((threads,), dtype=T.int32)
            seq_len = T.alloc_local((1,), dtype=T.int32)
            seq_len[0] = seq_lens[batch_id]

            if tx < radix:
                histogram[tx] = 0
            if tx == 0:
                threshold_bin[0] = 0
                above_count[0] = 0
                remain_count[0] = 0
                counter[0] = 0
                tie_count[0] = 0
            T.sync_threads()

            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk and seq_len[0] <= topk:
                    candidates[topk_id] = T.if_then_else(topk_id < seq_len[0], topk_id, -1)

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0] and seq_len[0] > topk:
                    half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                    half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                    bin_id = T.Cast("int32", half_key >> 8)
                    T.atomic_add(histogram[bin_id], 1)
            T.sync_threads()

            if tx == 0:
                valid_k = T.alloc_local((1,), dtype=T.int32)
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                valid_k[0] = T.min(topk, seq_len[0])
                running[0] = 0
                found[0] = 0
                for bin_id in T.serial(radix - 1, -1, -1):
                    count = histogram[bin_id]
                    if seq_len[0] > topk and found[0] == 0 and running[0] + count > valid_k[0] and running[0] <= valid_k[0]:
                        threshold_bin[0] = bin_id
                        above_count[0] = running[0]
                        remain_count[0] = valid_k[0] - running[0]
                        found[0] = 1
                    running[0] += count
                counter[0] = 0
                tie_count[0] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0] and seq_len[0] > topk:
                    half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                    half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                    bin_id = T.Cast("int32", half_key >> 8)
                    if bin_id > threshold_bin[0]:
                        above_slot = T.atomic_add(counter[0], 1, return_prev=True)
                        if above_slot < topk:
                            candidates[above_slot] = pos
                    elif bin_id == threshold_bin[0]:
                        tie_slot = T.atomic_add(tie_count[0], 1, return_prev=True)
                        if tie_slot < tie_capacity:
                            ties[tie_slot] = pos
            T.sync_threads()

            for kth in T.serial(0, topk):
                if kth < remain_count[0]:
                    local_best_score = T.alloc_local((1,), dtype=T.float32)
                    local_best_idx = T.alloc_local((1,), dtype=T.int32)
                    local_best_slot = T.alloc_local((1,), dtype=T.int32)
                    local_best_score[0] = -3.4028234663852886e38
                    local_best_idx[0] = -1
                    local_best_slot[0] = -1
                    for slot_base in T.serial(0, tie_capacity, threads):
                        slot = slot_base + tx
                        if slot < tie_count[0] and slot < tie_capacity:
                            pos = ties[slot]
                            if pos >= 0:
                                score = scores[batch_id, pos]
                                if score > local_best_score[0] or (
                                    score == local_best_score[0]
                                    and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                ):
                                    local_best_score[0] = score
                                    local_best_idx[0] = pos
                                    local_best_slot[0] = slot
                    thread_scores[tx] = local_best_score[0]
                    thread_indices[tx] = local_best_idx[0]
                    thread_slots[tx] = local_best_slot[0]
                    T.sync_threads()
                    if tx == 0:
                        best_score = T.alloc_local((1,), dtype=T.float32)
                        best_idx = T.alloc_local((1,), dtype=T.int32)
                        best_slot = T.alloc_local((1,), dtype=T.int32)
                        best_score[0] = thread_scores[0]
                        best_idx[0] = thread_indices[0]
                        best_slot[0] = thread_slots[0]
                        for i in T.serial(1, threads):
                            other_score = thread_scores[i]
                            other_idx = thread_indices[i]
                            other_slot = thread_slots[i]
                            if other_idx >= 0 and (
                                other_score > best_score[0]
                                or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                            ):
                                best_score[0] = other_score
                                best_idx[0] = other_idx
                                best_slot[0] = other_slot
                        out_slot = above_count[0] + kth
                        if out_slot < topk:
                            candidates[out_slot] = best_idx[0]
                        if best_slot[0] >= 0 and best_slot[0] < tie_capacity:
                            ties[best_slot[0]] = -1
                    T.sync_threads()

            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk:
                    raw_idx = T.alloc_local((1,), dtype=T.int32)
                    raw_idx[0] = -1
                    if topk_id < above_count[0] + remain_count[0]:
                        raw_idx[0] = candidates[topk_id]
                    if raw_idx[0] >= 0:
                        page_id = raw_idx[0] // page_size
                        offset = raw_idx[0] - page_id * page_size
                        out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, topk_id] = -1

    return topk_transform_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_nv_v2_aligned_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    page_size: int,
    write_raw: bool,
    threads: int = 1024,
    tie_capacity: int = 1024,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    coarse_radix = 1024
    radix = 256
    jit_name = _tilelang_topk_select_jit_name(
        f"dsv4_topk_transform_512_nv_v2_aligned_k{topk}_s{max_seq_len}_cap{tie_capacity}_t{threads}"
    )

    if write_raw:
        @_tilelang_jit(tilelang, f"{jit_name}_raw", pass_configs=_tilelang_topk_select_pass_configs(tilelang))
        def topk_transform_kernel(
            scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                coarse_hist = T.alloc_shared((coarse_radix + 1,), dtype=T.int32)
                coarse_next = T.alloc_shared((coarse_radix + 1,), dtype=T.int32)
                histogram = T.alloc_shared((radix + 1,), dtype=T.int32)
                histogram_next = T.alloc_shared((radix + 1,), dtype=T.int32)
                threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                above_count = T.alloc_shared((1,), dtype=T.int32)
                remain_count = T.alloc_shared((1,), dtype=T.int32)
                counter = T.alloc_shared((1,), dtype=T.int32)
                tie_count = T.alloc_shared((1,), dtype=T.int32)
                next_tie_count = T.alloc_shared((1,), dtype=T.int32)
                round_above = T.alloc_shared((1,), dtype=T.int32)
                candidates = T.alloc_shared((topk,), dtype=T.int32)
                ties = T.alloc_shared((tie_capacity,), dtype=T.int32)
                ties_next = T.alloc_shared((tie_capacity,), dtype=T.int32)
                seq_len = T.alloc_local((1,), dtype=T.int32)
                seq_len[0] = seq_lens[batch_id]

                if seq_len[0] <= topk:
                    for topk_base in T.serial(0, topk, threads):
                        topk_id = topk_base + tx
                        if topk_id < topk:
                            raw_idx = T.alloc_local((1,), dtype=T.int32)
                            raw_idx[0] = -1
                            if topk_id < seq_len[0]:
                                raw_idx[0] = topk_id
                            out_raw_indices[batch_id, topk_id] = raw_idx[0]
                            if raw_idx[0] >= 0:
                                page_id = raw_idx[0] // page_size
                                offset = raw_idx[0] - page_id * page_size
                                out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                            else:
                                out_page_indices[batch_id, topk_id] = -1
                    return

                if tx < coarse_radix:
                    coarse_hist[tx] = 0
                    coarse_next[tx] = 0
                if tx == 0:
                    coarse_hist[coarse_radix] = 0
                    coarse_next[coarse_radix] = 0
                    threshold_bin[0] = 0
                    above_count[0] = 0
                    remain_count[0] = T.min(topk, seq_len[0])
                    counter[0] = 0
                    tie_count[0] = 0
                    next_tie_count[0] = 0
                    round_above[0] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0]:
                        half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                        half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                        bin_id = T.Cast("int32", half_key >> 6)
                        T.atomic_add(coarse_hist[bin_id], 1)
                T.sync_threads()

                for scan_step in T.unroll(10):
                    stride = 1 << scan_step
                    if tx < coarse_radix:
                        scan_value = T.alloc_local((1,), dtype=T.int32)
                        if scan_step % 2 == 0:
                            scan_value[0] = coarse_hist[tx]
                            if tx + stride <= coarse_radix:
                                scan_value[0] += coarse_hist[tx + stride]
                            coarse_next[tx] = scan_value[0]
                        else:
                            scan_value[0] = coarse_next[tx]
                            if tx + stride <= coarse_radix:
                                scan_value[0] += coarse_next[tx + stride]
                            coarse_hist[tx] = scan_value[0]
                    T.sync_threads()

                if tx < coarse_radix:
                    above = coarse_hist[tx + 1]
                    total = coarse_hist[tx]
                    if total >= remain_count[0] and above < remain_count[0]:
                        threshold_bin[0] = tx
                        above_count[0] = above
                        remain_count[0] = remain_count[0] - above
                T.sync_threads()

                if tx <= radix:
                    histogram[tx] = 0
                    histogram_next[tx] = 0
                if tx == 0:
                    counter[0] = 0
                    tie_count[0] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0]:
                        half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                        half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                        bin_id = T.Cast("int32", half_key >> 6)
                        if bin_id > threshold_bin[0]:
                            above_slot = T.atomic_add(counter[0], 1, return_prev=True)
                            if above_slot < topk:
                                candidates[above_slot] = pos
                        elif bin_id == threshold_bin[0]:
                            tie_slot = T.atomic_add(tie_count[0], 1, return_prev=True)
                            if tie_slot < tie_capacity:
                                ties[tie_slot] = pos
                T.sync_threads()

                for round_id in T.unroll(4):
                    if remain_count[0] > 0:
                        if tx <= radix:
                            histogram[tx] = 0
                            histogram_next[tx] = 0
                        if tx == 0:
                            threshold_bin[0] = 0
                            round_above[0] = 0
                            next_tie_count[0] = 0
                            counter[0] = 0
                        T.sync_threads()

                        for slot_base in T.serial(0, tie_capacity, threads):
                            slot = slot_base + tx
                            if slot < tie_count[0] and slot < tie_capacity:
                                pos = T.alloc_local((1,), dtype=T.int32)
                                if round_id == 0 or round_id == 2:
                                    pos[0] = ties[slot]
                                else:
                                    pos[0] = ties_next[slot]
                                bits = T.reinterpret("uint32", scores[batch_id, pos[0]])
                                key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                                shift = 24 - round_id * 8
                                byte = T.Cast("int32", (key >> shift) & 255)
                                T.atomic_add(histogram[byte], 1)
                        T.sync_threads()

                        for scan_step in T.unroll(8):
                            stride = 1 << scan_step
                            if tx <= radix:
                                scan_value = T.alloc_local((1,), dtype=T.int32)
                                if scan_step % 2 == 0:
                                    scan_value[0] = histogram[tx]
                                    if tx + stride <= radix:
                                        scan_value[0] += histogram[tx + stride]
                                    histogram_next[tx] = scan_value[0]
                                else:
                                    scan_value[0] = histogram_next[tx]
                                    if tx + stride <= radix:
                                        scan_value[0] += histogram_next[tx + stride]
                                    histogram[tx] = scan_value[0]
                            T.sync_threads()

                        if tx < radix:
                            above = histogram[tx + 1]
                            total = histogram[tx]
                            if total >= remain_count[0] and above < remain_count[0]:
                                threshold_bin[0] = tx
                                round_above[0] = above
                                if round_id == 3:
                                    next_tie_count[0] = remain_count[0] - above
                        T.sync_threads()

                        for slot_base in T.serial(0, tie_capacity, threads):
                            slot = slot_base + tx
                            if slot < tie_count[0] and slot < tie_capacity:
                                pos = T.alloc_local((1,), dtype=T.int32)
                                if round_id == 0 or round_id == 2:
                                    pos[0] = ties[slot]
                                else:
                                    pos[0] = ties_next[slot]
                                bits = T.reinterpret("uint32", scores[batch_id, pos[0]])
                                key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                                shift = 24 - round_id * 8
                                byte = T.Cast("int32", (key >> shift) & 255)
                                if byte > threshold_bin[0]:
                                    refine_above_slot = above_count[0] + T.atomic_add(counter[0], 1, return_prev=True)
                                    if refine_above_slot < topk:
                                        candidates[refine_above_slot] = pos[0]
                                elif byte == threshold_bin[0]:
                                    if round_id == 3:
                                        last_pos = T.atomic_add(next_tie_count[0], -1, return_prev=True)
                                        if last_pos > 0:
                                            final_slot = topk - last_pos
                                            if final_slot < topk:
                                                candidates[final_slot] = pos[0]
                                    else:
                                        next_slot = T.atomic_add(next_tie_count[0], 1, return_prev=True)
                                        if next_slot < tie_capacity:
                                            if round_id == 0 or round_id == 2:
                                                ties_next[next_slot] = pos[0]
                                            else:
                                                ties[next_slot] = pos[0]
                        T.sync_threads()

                        if tx == 0:
                            above_count[0] += round_above[0]
                            remain_count[0] -= round_above[0]
                            tie_count[0] = next_tie_count[0]
                        T.sync_threads()

                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if topk_id < above_count[0] + remain_count[0]:
                            raw_idx[0] = candidates[topk_id]
                        out_raw_indices[batch_id, topk_id] = raw_idx[0]
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, topk_id] = -1

        return topk_transform_kernel

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_select_pass_configs(tilelang))
    def topk_transform_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            coarse_hist = T.alloc_shared((coarse_radix + 1,), dtype=T.int32)
            coarse_next = T.alloc_shared((coarse_radix + 1,), dtype=T.int32)
            histogram = T.alloc_shared((radix + 1,), dtype=T.int32)
            histogram_next = T.alloc_shared((radix + 1,), dtype=T.int32)
            threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            above_count = T.alloc_shared((1,), dtype=T.int32)
            remain_count = T.alloc_shared((1,), dtype=T.int32)
            counter = T.alloc_shared((1,), dtype=T.int32)
            tie_count = T.alloc_shared((1,), dtype=T.int32)
            next_tie_count = T.alloc_shared((1,), dtype=T.int32)
            round_above = T.alloc_shared((1,), dtype=T.int32)
            candidates = T.alloc_shared((topk,), dtype=T.int32)
            ties = T.alloc_shared((tie_capacity,), dtype=T.int32)
            ties_next = T.alloc_shared((tie_capacity,), dtype=T.int32)
            seq_len = T.alloc_local((1,), dtype=T.int32)
            seq_len[0] = seq_lens[batch_id]

            if seq_len[0] <= topk:
                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if topk_id < seq_len[0]:
                            raw_idx[0] = topk_id
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, topk_id] = -1
                return

            if tx < coarse_radix:
                coarse_hist[tx] = 0
                coarse_next[tx] = 0
            if tx == 0:
                coarse_hist[coarse_radix] = 0
                coarse_next[coarse_radix] = 0
                threshold_bin[0] = 0
                above_count[0] = 0
                remain_count[0] = T.min(topk, seq_len[0])
                counter[0] = 0
                tie_count[0] = 0
                next_tie_count[0] = 0
                round_above[0] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0]:
                    half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                    half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                    bin_id = T.Cast("int32", half_key >> 6)
                    T.atomic_add(coarse_hist[bin_id], 1)
            T.sync_threads()

            for scan_step in T.unroll(10):
                stride = 1 << scan_step
                if tx < coarse_radix:
                    scan_value = T.alloc_local((1,), dtype=T.int32)
                    if scan_step % 2 == 0:
                        scan_value[0] = coarse_hist[tx]
                        if tx + stride <= coarse_radix:
                            scan_value[0] += coarse_hist[tx + stride]
                        coarse_next[tx] = scan_value[0]
                    else:
                        scan_value[0] = coarse_next[tx]
                        if tx + stride <= coarse_radix:
                            scan_value[0] += coarse_next[tx + stride]
                        coarse_hist[tx] = scan_value[0]
                T.sync_threads()

            if tx < coarse_radix:
                above = coarse_hist[tx + 1]
                total = coarse_hist[tx]
                if total >= remain_count[0] and above < remain_count[0]:
                    threshold_bin[0] = tx
                    above_count[0] = above
                    remain_count[0] = remain_count[0] - above
            T.sync_threads()

            if tx <= radix:
                histogram[tx] = 0
                histogram_next[tx] = 0
            if tx == 0:
                counter[0] = 0
                tie_count[0] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0]:
                    half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                    half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                    bin_id = T.Cast("int32", half_key >> 6)
                    if bin_id > threshold_bin[0]:
                        above_slot = T.atomic_add(counter[0], 1, return_prev=True)
                        if above_slot < topk:
                            candidates[above_slot] = pos
                    elif bin_id == threshold_bin[0]:
                        tie_slot = T.atomic_add(tie_count[0], 1, return_prev=True)
                        if tie_slot < tie_capacity:
                            ties[tie_slot] = pos
            T.sync_threads()

            for round_id in T.unroll(4):
                if remain_count[0] > 0:
                    if tx <= radix:
                        histogram[tx] = 0
                        histogram_next[tx] = 0
                    if tx == 0:
                        threshold_bin[0] = 0
                        round_above[0] = 0
                        next_tie_count[0] = 0
                        counter[0] = 0
                    T.sync_threads()

                    for slot_base in T.serial(0, tie_capacity, threads):
                        slot = slot_base + tx
                        if slot < tie_count[0] and slot < tie_capacity:
                            pos = T.alloc_local((1,), dtype=T.int32)
                            if round_id == 0 or round_id == 2:
                                pos[0] = ties[slot]
                            else:
                                pos[0] = ties_next[slot]
                            bits = T.reinterpret("uint32", scores[batch_id, pos[0]])
                            key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                            shift = 24 - round_id * 8
                            byte = T.Cast("int32", (key >> shift) & 255)
                            T.atomic_add(histogram[byte], 1)
                    T.sync_threads()

                    for scan_step in T.unroll(8):
                        stride = 1 << scan_step
                        if tx <= radix:
                            scan_value = T.alloc_local((1,), dtype=T.int32)
                            if scan_step % 2 == 0:
                                scan_value[0] = histogram[tx]
                                if tx + stride <= radix:
                                    scan_value[0] += histogram[tx + stride]
                                histogram_next[tx] = scan_value[0]
                            else:
                                scan_value[0] = histogram_next[tx]
                                if tx + stride <= radix:
                                    scan_value[0] += histogram_next[tx + stride]
                                histogram[tx] = scan_value[0]
                        T.sync_threads()

                    if tx < radix:
                        above = histogram[tx + 1]
                        total = histogram[tx]
                        if total >= remain_count[0] and above < remain_count[0]:
                            threshold_bin[0] = tx
                            round_above[0] = above
                            if round_id == 3:
                                next_tie_count[0] = remain_count[0] - above
                    T.sync_threads()

                    for slot_base in T.serial(0, tie_capacity, threads):
                        slot = slot_base + tx
                        if slot < tie_count[0] and slot < tie_capacity:
                            pos = T.alloc_local((1,), dtype=T.int32)
                            if round_id == 0 or round_id == 2:
                                pos[0] = ties[slot]
                            else:
                                pos[0] = ties_next[slot]
                            bits = T.reinterpret("uint32", scores[batch_id, pos[0]])
                            key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                            shift = 24 - round_id * 8
                            byte = T.Cast("int32", (key >> shift) & 255)
                            if byte > threshold_bin[0]:
                                refine_above_slot = above_count[0] + T.atomic_add(counter[0], 1, return_prev=True)
                                if refine_above_slot < topk:
                                    candidates[refine_above_slot] = pos[0]
                            elif byte == threshold_bin[0]:
                                if round_id == 3:
                                    last_pos = T.atomic_add(next_tie_count[0], -1, return_prev=True)
                                    if last_pos > 0:
                                        final_slot = topk - last_pos
                                        if final_slot < topk:
                                            candidates[final_slot] = pos[0]
                                else:
                                    next_slot = T.atomic_add(next_tie_count[0], 1, return_prev=True)
                                    if next_slot < tie_capacity:
                                        if round_id == 0 or round_id == 2:
                                            ties_next[next_slot] = pos[0]
                                        else:
                                            ties[next_slot] = pos[0]
                    T.sync_threads()

                    if tx == 0:
                        above_count[0] += round_above[0]
                        remain_count[0] -= round_above[0]
                        tie_count[0] = next_tie_count[0]
                    T.sync_threads()

            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk:
                    raw_idx = T.alloc_local((1,), dtype=T.int32)
                    raw_idx[0] = -1
                    if topk_id < above_count[0] + remain_count[0]:
                        raw_idx[0] = candidates[topk_id]
                    if raw_idx[0] >= 0:
                        page_id = raw_idx[0] // page_size
                        offset = raw_idx[0] - page_id * page_size
                        out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, topk_id] = -1

    return topk_transform_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_nv_v2_cache2stage_stage1_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    tie_capacity: int = 1024,
    threads: int = 1024,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    coarse_radix = 1024
    jit_name = _tilelang_topk_select_jit_name(
        f"dsv4_topk_transform_512_nv_v2_cache2stage_stage1_k{topk}_s{max_seq_len}_cap{tie_capacity}_t{threads}"
    )

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_select_pass_configs(tilelang))
    def topk_transform_nv_v2_cache2stage_stage1_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        counters: T.Tensor[(batch_size, 4), T.int32],
        above_indices: T.Tensor[(batch_size, topk), T.int32],
        tie_indices: T.Tensor[(batch_size, tie_capacity), T.int32],
        tie_scores: T.Tensor[(batch_size, tie_capacity), T.float32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            coarse_hist = T.alloc_shared((coarse_radix + 1,), dtype=T.int32)
            coarse_next = T.alloc_shared((coarse_radix + 1,), dtype=T.int32)
            threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            remain_count = T.alloc_shared((1,), dtype=T.int32)
            above_counter = T.alloc_shared((1,), dtype=T.int32)
            tie_counter = T.alloc_shared((1,), dtype=T.int32)
            overflow = T.alloc_shared((1,), dtype=T.int32)
            seq_len = T.alloc_local((1,), dtype=T.int32)
            seq_len[0] = seq_lens[batch_id]

            if tx < coarse_radix:
                coarse_hist[tx] = 0
                coarse_next[tx] = 0
            if tx == 0:
                coarse_hist[coarse_radix] = 0
                coarse_next[coarse_radix] = 0
                threshold_bin[0] = 0
                remain_count[0] = T.min(topk, seq_len[0])
                above_counter[0] = 0
                tie_counter[0] = 0
                overflow[0] = 0
                counters[batch_id, 0] = 0
                counters[batch_id, 1] = 0
                counters[batch_id, 2] = 0
                counters[batch_id, 3] = 0
            T.sync_threads()

            if seq_len[0] > topk:
                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0]:
                        half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                        half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                        bin_id = T.Cast("int32", half_key >> 6)
                        T.atomic_add(coarse_hist[bin_id], 1)
                T.sync_threads()

                for scan_step in T.unroll(10):
                    stride = 1 << scan_step
                    if tx < coarse_radix:
                        scan_value = T.alloc_local((1,), dtype=T.int32)
                        if scan_step % 2 == 0:
                            scan_value[0] = coarse_hist[tx]
                            if tx + stride <= coarse_radix:
                                scan_value[0] += coarse_hist[tx + stride]
                            coarse_next[tx] = scan_value[0]
                        else:
                            scan_value[0] = coarse_next[tx]
                            if tx + stride <= coarse_radix:
                                scan_value[0] += coarse_next[tx + stride]
                            coarse_hist[tx] = scan_value[0]
                    T.sync_threads()

                if tx < coarse_radix:
                    above = coarse_hist[tx + 1]
                    total = coarse_hist[tx]
                    if total >= remain_count[0] and above < remain_count[0]:
                        threshold_bin[0] = tx
                        remain_count[0] = remain_count[0] - above
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0]:
                        score = scores[batch_id, pos]
                        half_bits = T.reinterpret("uint16", T.Cast("float16", score))
                        half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                        bin_id = T.Cast("int32", half_key >> 6)
                        if bin_id > threshold_bin[0]:
                            above_slot = T.atomic_add(above_counter[0], 1, return_prev=True)
                            if above_slot < topk:
                                above_indices[batch_id, above_slot] = pos
                        elif bin_id == threshold_bin[0]:
                            tie_slot = T.atomic_add(tie_counter[0], 1, return_prev=True)
                            if tie_slot < tie_capacity:
                                tie_indices[batch_id, tie_slot] = pos
                                tie_scores[batch_id, tie_slot] = score
                            else:
                                overflow[0] = 1
                T.sync_threads()

                if tx == 0:
                    counters[batch_id, 0] = above_counter[0]
                    counters[batch_id, 1] = tie_counter[0]
                    counters[batch_id, 2] = overflow[0]
                    counters[batch_id, 3] = 0
            else:
                if tx == 0:
                    counters[batch_id, 0] = 0
                    counters[batch_id, 1] = 0
                    counters[batch_id, 2] = 0
                    counters[batch_id, 3] = 1

    return topk_transform_nv_v2_cache2stage_stage1_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_nv_v2_cache2stage_stage2_kernel(
    topk: int,
    page_size: int,
    write_raw: bool,
    tie_capacity: int = 1024,
    threads: int = 1024,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    radix = 256
    jit_name = _tilelang_topk_select_jit_name(
        f"dsv4_topk_transform_512_nv_v2_cache2stage_stage2_k{topk}_cap{tie_capacity}_t{threads}"
    )

    if write_raw:
        @_tilelang_jit(tilelang, f"{jit_name}_raw", pass_configs=_tilelang_topk_select_pass_configs(tilelang))
        def topk_transform_nv_v2_cache2stage_stage2_kernel(
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            counters: T.Tensor[(batch_size, 4), T.int32],
            above_indices: T.Tensor[(batch_size, topk), T.int32],
            tie_indices: T.Tensor[(batch_size, tie_capacity), T.int32],
            tie_scores: T.Tensor[(batch_size, tie_capacity), T.float32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                histogram = T.alloc_shared((radix + 1,), dtype=T.int32)
                histogram_next = T.alloc_shared((radix + 1,), dtype=T.int32)
                threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                remain_count = T.alloc_shared((1,), dtype=T.int32)
                above_count = T.alloc_shared((1,), dtype=T.int32)
                tie_count = T.alloc_shared((1,), dtype=T.int32)
                next_tie_count = T.alloc_shared((1,), dtype=T.int32)
                round_above = T.alloc_shared((1,), dtype=T.int32)
                counter = T.alloc_shared((1,), dtype=T.int32)
                candidates = T.alloc_shared((topk,), dtype=T.int32)
                ties = T.alloc_shared((tie_capacity,), dtype=T.int32)
                ties_next = T.alloc_shared((tie_capacity,), dtype=T.int32)
                scores_buf = T.alloc_shared((tie_capacity,), dtype=T.float32)
                scores_next = T.alloc_shared((tie_capacity,), dtype=T.float32)
                seq_len = T.alloc_local((1,), dtype=T.int32)
                seq_len[0] = seq_lens[batch_id]

                if counters[batch_id, 3] != 0:
                    for topk_base in T.serial(0, topk, threads):
                        topk_id = topk_base + tx
                        if topk_id < topk:
                            raw_idx = T.alloc_local((1,), dtype=T.int32)
                            raw_idx[0] = -1
                            if topk_id < seq_len[0]:
                                raw_idx[0] = topk_id
                            out_raw_indices[batch_id, topk_id] = raw_idx[0]
                            if raw_idx[0] >= 0:
                                page_id = raw_idx[0] // page_size
                                offset = raw_idx[0] - page_id * page_size
                                out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                            else:
                                out_page_indices[batch_id, topk_id] = -1
                else:
                    if tx == 0:
                        above_count[0] = T.min(counters[batch_id, 0], topk)
                        tie_count[0] = T.min(counters[batch_id, 1], tie_capacity)
                        remain_count[0] = T.min(topk, seq_len[0]) - above_count[0]
                        next_tie_count[0] = 0
                        round_above[0] = 0
                        counter[0] = 0
                    T.sync_threads()

                    for round_id in T.unroll(4):
                        if remain_count[0] > 0:
                            if tx <= radix:
                                histogram[tx] = 0
                                histogram_next[tx] = 0
                            if tx == 0:
                                threshold_bin[0] = 0
                                round_above[0] = 0
                                next_tie_count[0] = 0
                                counter[0] = 0
                            T.sync_threads()

                            for slot_base in T.serial(0, tie_capacity, threads):
                                slot = slot_base + tx
                                if slot < tie_count[0]:
                                    score = T.alloc_local((1,), dtype=T.float32)
                                    if round_id == 0:
                                        score[0] = tie_scores[batch_id, slot]
                                    elif round_id == 2:
                                        score[0] = scores_buf[slot]
                                    else:
                                        score[0] = scores_next[slot]
                                    bits = T.reinterpret("uint32", score[0])
                                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                                    shift = 24 - round_id * 8
                                    byte = T.Cast("int32", (key >> shift) & 255)
                                    T.atomic_add(histogram[byte], 1)
                            T.sync_threads()

                            for scan_step in T.unroll(8):
                                stride = 1 << scan_step
                                if tx <= radix:
                                    scan_value = T.alloc_local((1,), dtype=T.int32)
                                    if scan_step % 2 == 0:
                                        scan_value[0] = histogram[tx]
                                        if tx + stride <= radix:
                                            scan_value[0] += histogram[tx + stride]
                                        histogram_next[tx] = scan_value[0]
                                    else:
                                        scan_value[0] = histogram_next[tx]
                                        if tx + stride <= radix:
                                            scan_value[0] += histogram_next[tx + stride]
                                        histogram[tx] = scan_value[0]
                                T.sync_threads()

                            if tx < radix:
                                above = histogram[tx + 1]
                                total = histogram[tx]
                                if total >= remain_count[0] and above < remain_count[0]:
                                    threshold_bin[0] = tx
                                    round_above[0] = above
                                    if round_id == 3:
                                        next_tie_count[0] = remain_count[0] - above
                            T.sync_threads()

                            for slot_base in T.serial(0, tie_capacity, threads):
                                slot = slot_base + tx
                                if slot < tie_count[0]:
                                    pos = T.alloc_local((1,), dtype=T.int32)
                                    score = T.alloc_local((1,), dtype=T.float32)
                                    if round_id == 0:
                                        pos[0] = tie_indices[batch_id, slot]
                                        score[0] = tie_scores[batch_id, slot]
                                    elif round_id == 2:
                                        pos[0] = ties[slot]
                                        score[0] = scores_buf[slot]
                                    else:
                                        pos[0] = ties_next[slot]
                                        score[0] = scores_next[slot]
                                    bits = T.reinterpret("uint32", score[0])
                                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                                    shift = 24 - round_id * 8
                                    byte = T.Cast("int32", (key >> shift) & 255)
                                    if byte > threshold_bin[0]:
                                        refine_above_slot = above_count[0] + T.atomic_add(counter[0], 1, return_prev=True)
                                        if refine_above_slot < topk:
                                            candidates[refine_above_slot] = pos[0]
                                    elif byte == threshold_bin[0]:
                                        if round_id == 3:
                                            last_pos = T.atomic_add(next_tie_count[0], -1, return_prev=True)
                                            if last_pos > 0:
                                                final_slot = topk - last_pos
                                                if final_slot < topk:
                                                    candidates[final_slot] = pos[0]
                                        else:
                                            next_slot = T.atomic_add(next_tie_count[0], 1, return_prev=True)
                                            if next_slot < tie_capacity:
                                                if round_id == 0 or round_id == 2:
                                                    ties_next[next_slot] = pos[0]
                                                    scores_next[next_slot] = score[0]
                                                else:
                                                    ties[next_slot] = pos[0]
                                                    scores_buf[next_slot] = score[0]
                            T.sync_threads()

                            if tx == 0:
                                above_count[0] += round_above[0]
                                remain_count[0] -= round_above[0]
                                tie_count[0] = next_tie_count[0]
                            T.sync_threads()

                    for topk_base in T.serial(0, topk, threads):
                        topk_id = topk_base + tx
                        if topk_id < topk:
                            raw_idx = T.alloc_local((1,), dtype=T.int32)
                            raw_idx[0] = -1
                            initial_above = T.min(counters[batch_id, 0], topk)
                            if topk_id < initial_above:
                                raw_idx[0] = above_indices[batch_id, topk_id]
                            elif topk_id < above_count[0] + remain_count[0]:
                                raw_idx[0] = candidates[topk_id]
                            out_raw_indices[batch_id, topk_id] = raw_idx[0]
                            if raw_idx[0] >= 0:
                                page_id = raw_idx[0] // page_size
                                offset = raw_idx[0] - page_id * page_size
                                out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                            else:
                                out_page_indices[batch_id, topk_id] = -1

        return topk_transform_nv_v2_cache2stage_stage2_kernel

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_select_pass_configs(tilelang))
    def topk_transform_nv_v2_cache2stage_stage2_kernel(
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        counters: T.Tensor[(batch_size, 4), T.int32],
        above_indices: T.Tensor[(batch_size, topk), T.int32],
        tie_indices: T.Tensor[(batch_size, tie_capacity), T.int32],
        tie_scores: T.Tensor[(batch_size, tie_capacity), T.float32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            histogram = T.alloc_shared((radix + 1,), dtype=T.int32)
            histogram_next = T.alloc_shared((radix + 1,), dtype=T.int32)
            threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            remain_count = T.alloc_shared((1,), dtype=T.int32)
            above_count = T.alloc_shared((1,), dtype=T.int32)
            tie_count = T.alloc_shared((1,), dtype=T.int32)
            next_tie_count = T.alloc_shared((1,), dtype=T.int32)
            round_above = T.alloc_shared((1,), dtype=T.int32)
            counter = T.alloc_shared((1,), dtype=T.int32)
            candidates = T.alloc_shared((topk,), dtype=T.int32)
            ties = T.alloc_shared((tie_capacity,), dtype=T.int32)
            ties_next = T.alloc_shared((tie_capacity,), dtype=T.int32)
            scores_buf = T.alloc_shared((tie_capacity,), dtype=T.float32)
            scores_next = T.alloc_shared((tie_capacity,), dtype=T.float32)
            seq_len = T.alloc_local((1,), dtype=T.int32)
            seq_len[0] = seq_lens[batch_id]

            if counters[batch_id, 3] != 0:
                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if topk_id < seq_len[0]:
                            raw_idx[0] = topk_id
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, topk_id] = -1
            else:
                if tx == 0:
                    above_count[0] = T.min(counters[batch_id, 0], topk)
                    tie_count[0] = T.min(counters[batch_id, 1], tie_capacity)
                    remain_count[0] = T.min(topk, seq_len[0]) - above_count[0]
                    next_tie_count[0] = 0
                    round_above[0] = 0
                    counter[0] = 0
                T.sync_threads()

                for slot_base in T.serial(0, topk, threads):
                    slot = slot_base + tx
                    if slot < above_count[0]:
                        candidates[slot] = above_indices[batch_id, slot]
                for slot_base in T.serial(0, tie_capacity, threads):
                    slot = slot_base + tx
                    if slot < tie_count[0]:
                        ties[slot] = tie_indices[batch_id, slot]
                        scores_buf[slot] = tie_scores[batch_id, slot]
                T.sync_threads()

                for round_id in T.unroll(4):
                    if remain_count[0] > 0:
                        if tx <= radix:
                            histogram[tx] = 0
                            histogram_next[tx] = 0
                        if tx == 0:
                            threshold_bin[0] = 0
                            round_above[0] = 0
                            next_tie_count[0] = 0
                            counter[0] = 0
                        T.sync_threads()

                        for slot_base in T.serial(0, tie_capacity, threads):
                            slot = slot_base + tx
                            if slot < tie_count[0]:
                                score = T.alloc_local((1,), dtype=T.float32)
                                if round_id == 0 or round_id == 2:
                                    score[0] = scores_buf[slot]
                                else:
                                    score[0] = scores_next[slot]
                                bits = T.reinterpret("uint32", score[0])
                                key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                                shift = 24 - round_id * 8
                                byte = T.Cast("int32", (key >> shift) & 255)
                                T.atomic_add(histogram[byte], 1)
                        T.sync_threads()

                        for scan_step in T.unroll(8):
                            stride = 1 << scan_step
                            if tx <= radix:
                                scan_value = T.alloc_local((1,), dtype=T.int32)
                                if scan_step % 2 == 0:
                                    scan_value[0] = histogram[tx]
                                    if tx + stride <= radix:
                                        scan_value[0] += histogram[tx + stride]
                                    histogram_next[tx] = scan_value[0]
                                else:
                                    scan_value[0] = histogram_next[tx]
                                    if tx + stride <= radix:
                                        scan_value[0] += histogram_next[tx + stride]
                                    histogram[tx] = scan_value[0]
                            T.sync_threads()

                        if tx < radix:
                            above = histogram[tx + 1]
                            total = histogram[tx]
                            if total >= remain_count[0] and above < remain_count[0]:
                                threshold_bin[0] = tx
                                round_above[0] = above
                                if round_id == 3:
                                    next_tie_count[0] = remain_count[0] - above
                        T.sync_threads()

                        for slot_base in T.serial(0, tie_capacity, threads):
                            slot = slot_base + tx
                            if slot < tie_count[0]:
                                pos = T.alloc_local((1,), dtype=T.int32)
                                score = T.alloc_local((1,), dtype=T.float32)
                                if round_id == 0 or round_id == 2:
                                    pos[0] = ties[slot]
                                    score[0] = scores_buf[slot]
                                else:
                                    pos[0] = ties_next[slot]
                                    score[0] = scores_next[slot]
                                bits = T.reinterpret("uint32", score[0])
                                key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                                shift = 24 - round_id * 8
                                byte = T.Cast("int32", (key >> shift) & 255)
                                if byte > threshold_bin[0]:
                                    refine_above_slot = above_count[0] + T.atomic_add(counter[0], 1, return_prev=True)
                                    if refine_above_slot < topk:
                                        candidates[refine_above_slot] = pos[0]
                                elif byte == threshold_bin[0]:
                                    if round_id == 3:
                                        last_pos = T.atomic_add(next_tie_count[0], -1, return_prev=True)
                                        if last_pos > 0:
                                            final_slot = topk - last_pos
                                            if final_slot < topk:
                                                candidates[final_slot] = pos[0]
                                    else:
                                        next_slot = T.atomic_add(next_tie_count[0], 1, return_prev=True)
                                        if next_slot < tie_capacity:
                                            if round_id == 0 or round_id == 2:
                                                ties_next[next_slot] = pos[0]
                                                scores_next[next_slot] = score[0]
                                            else:
                                                ties[next_slot] = pos[0]
                                                scores_buf[next_slot] = score[0]
                        T.sync_threads()

                        if tx == 0:
                            above_count[0] += round_above[0]
                            remain_count[0] -= round_above[0]
                            tie_count[0] = next_tie_count[0]
                        T.sync_threads()

                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if topk_id < above_count[0] + remain_count[0]:
                            raw_idx[0] = candidates[topk_id]
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, topk_id] = -1

    return topk_transform_nv_v2_cache2stage_stage2_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_streaming_refine_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    page_size: int,
    threads: int = 512,
    tie_capacity: int = 1024,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    radix = 4096
    jit_name = _tilelang_topk_select_jit_name(
        f"dsv4_topk_transform_512_streaming_refine_k{topk}_s{max_seq_len}_cap{tie_capacity}_t{threads}"
    )

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_select_pass_configs(tilelang))
    def topk_transform_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            histogram = T.alloc_shared((radix,), dtype=T.int32)
            threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            candidate_count = T.alloc_shared((1,), dtype=T.int32)
            remain_count = T.alloc_shared((1,), dtype=T.int32)
            counter = T.alloc_shared((1,), dtype=T.int32)
            threshold_count = T.alloc_shared((1,), dtype=T.int32)
            overflow = T.alloc_shared((1,), dtype=T.int32)
            candidates = T.alloc_shared((topk,), dtype=T.int32)
            threshold_candidates = T.alloc_shared((tie_capacity,), dtype=T.int32)
            thread_scores = T.alloc_shared((threads,), dtype=T.float32)
            thread_indices = T.alloc_shared((threads,), dtype=T.int32)
            thread_slots = T.alloc_shared((threads,), dtype=T.int32)
            seq_len = T.alloc_local((1,), dtype=T.int32)
            seq_len[0] = seq_lens[batch_id]

            for bin_base in T.serial(0, radix, threads):
                bin_id = bin_base + tx
                if bin_id < radix:
                    histogram[bin_id] = 0
            if tx == 0:
                threshold_bin[0] = 0
                candidate_count[0] = 0
                remain_count[0] = 0
                counter[0] = 0
                threshold_count[0] = 0
                overflow[0] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0]:
                    half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                    half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                    bin_id = T.Cast("int32", half_key >> 4)
                    T.atomic_add(histogram[bin_id], 1)
            T.sync_threads()

            if tx == 0:
                valid_k = T.alloc_local((1,), dtype=T.int32)
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                valid_k[0] = T.min(topk, seq_len[0])
                running[0] = 0
                found[0] = 0
                for bin_id in T.serial(radix - 1, -1, -1):
                    count = histogram[bin_id]
                    if found[0] == 0 and running[0] + count >= valid_k[0]:
                        threshold_bin[0] = bin_id
                        candidate_count[0] = running[0]
                        remain_count[0] = valid_k[0] - running[0]
                        found[0] = 1
                    running[0] += count
                counter[0] = 0
                threshold_count[0] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0]:
                    half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                    half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                    bin_id = T.Cast("int32", half_key >> 4)
                    if bin_id > threshold_bin[0]:
                        cand_slot = T.atomic_add(counter[0], 1, return_prev=True)
                        if cand_slot < topk:
                            candidates[cand_slot] = pos
                    elif bin_id == threshold_bin[0]:
                        threshold_slot = T.atomic_add(threshold_count[0], 1, return_prev=True)
                        if threshold_slot < tie_capacity:
                            threshold_candidates[threshold_slot] = pos
                        else:
                            overflow[0] = 1
            T.sync_threads()

            if overflow[0] == 0:
                for kth in T.serial(0, topk):
                    if kth < remain_count[0]:
                        local_best_score = T.alloc_local((1,), dtype=T.float32)
                        local_best_idx = T.alloc_local((1,), dtype=T.int32)
                        local_best_slot = T.alloc_local((1,), dtype=T.int32)
                        local_best_score[0] = -3.4028234663852886e38
                        local_best_idx[0] = -1
                        local_best_slot[0] = -1
                        for slot_base in T.serial(0, tie_capacity, threads):
                            slot = slot_base + tx
                            if slot < threshold_count[0]:
                                pos = threshold_candidates[slot]
                                if pos >= 0:
                                    score = scores[batch_id, pos]
                                    if score > local_best_score[0] or (
                                        score == local_best_score[0]
                                        and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                    ):
                                        local_best_score[0] = score
                                        local_best_idx[0] = pos
                                        local_best_slot[0] = slot
                        thread_scores[tx] = local_best_score[0]
                        thread_indices[tx] = local_best_idx[0]
                        thread_slots[tx] = local_best_slot[0]
                        T.sync_threads()
                        if tx == 0:
                            best_score = T.alloc_local((1,), dtype=T.float32)
                            best_idx = T.alloc_local((1,), dtype=T.int32)
                            best_slot = T.alloc_local((1,), dtype=T.int32)
                            best_score[0] = thread_scores[0]
                            best_idx[0] = thread_indices[0]
                            best_slot[0] = thread_slots[0]
                            for i in T.serial(1, threads):
                                other_score = thread_scores[i]
                                other_idx = thread_indices[i]
                                other_slot = thread_slots[i]
                                if other_idx >= 0 and (
                                    other_score > best_score[0]
                                    or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                                ):
                                    best_score[0] = other_score
                                    best_idx[0] = other_idx
                                    best_slot[0] = other_slot
                            out_slot = candidate_count[0] + kth
                            if out_slot < topk:
                                candidates[out_slot] = best_idx[0]
                            if best_slot[0] >= 0 and best_slot[0] < tie_capacity:
                                threshold_candidates[best_slot[0]] = -1
                        T.sync_threads()

            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk:
                    raw_idx = T.alloc_local((1,), dtype=T.int32)
                    raw_idx[0] = -1
                    if overflow[0] == 0 and topk_id < candidate_count[0] + remain_count[0]:
                        raw_idx[0] = candidates[topk_id]
                    if raw_idx[0] >= 0:
                        page_id = raw_idx[0] // page_size
                        offset = raw_idx[0] - page_id * page_size
                        out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, topk_id] = -1

    return topk_transform_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_select_pc_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    page_size: int,
    write_raw: bool,
    threads: int = 128,
    candidate_capacity: int = 2048,
    direct_copy_refine: bool = False,
    warp_aggregated_hist: bool = False,
    single_hist_bits: int = 10,
    half_coarse_hist: bool = False,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    radix = 1 << single_hist_bits
    hist_shift = 32 - single_hist_bits
    selection_scan_bound = candidate_capacity
    jit_suffix = f"k{topk}_s{max_seq_len}_t{threads}"
    if direct_copy_refine or candidate_capacity != 2048:
        jit_suffix = f"{jit_suffix}_v2_c{candidate_capacity}"
    if warp_aggregated_hist:
        jit_suffix = f"{jit_suffix}_warp_hist"
    if single_hist_bits != 10:
        jit_suffix = f"{jit_suffix}_hist{single_hist_bits}"
    if half_coarse_hist:
        jit_suffix = f"{jit_suffix}_half_coarse"
    jit_name = _tilelang_topk_select_jit_name(f"dsv4_topk_transform_512_select_{jit_suffix}")

    if write_raw:
        @_tilelang_jit(tilelang, f"{jit_name}_raw", pass_configs=_tilelang_topk_select_pass_configs(tilelang))
        def topk_transform_kernel(
            scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                lane_id = tx % 32
                lane_mask = T.uint32(1 << lane_id) + T.uint32(1 << lane_id) - T.uint32(1)
                lane_mask_rev = ~lane_mask
                histogram = T.alloc_shared((radix,), dtype=T.int32)
                counter = T.alloc_shared((1,), dtype=T.int32)
                candidate_count = T.alloc_shared((1,), dtype=T.int32)
                remain_count = T.alloc_shared((1,), dtype=T.int32)
                threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                sub_threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                threshold_count = T.alloc_shared((1,), dtype=T.int32)
                thread_scores = T.alloc_shared((threads,), dtype=T.float32)
                thread_indices = T.alloc_shared((threads,), dtype=T.int32)
                thread_slots = T.alloc_shared((threads,), dtype=T.int32)
                candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
                threshold_candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
                seq_len = T.alloc_local((1,), dtype=T.int32)
                seq_len[0] = seq_lens[batch_id]

                for bin_base in T.serial(0, radix, threads):
                    bin_id = bin_base + tx
                    if bin_id < radix:
                        histogram[bin_id] = 0
                if tx == 0:
                    counter[0] = 0
                    candidate_count[0] = 0
                    remain_count[0] = 0
                    threshold_bin[0] = 0
                    sub_threshold_bin[0] = 0
                    threshold_count[0] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if warp_aggregated_hist:
                        hist_bin = T.alloc_local((1,), dtype=T.int32)
                        hist_bin[0] = -1
                        if pos < seq_len[0]:
                            bits = T.reinterpret("uint32", scores[batch_id, pos])
                            key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                            hist_bin[0] = T.Cast("int32", key >> hist_shift)
                        match_mask = T.call_extern(T.uint32, "__match_any_sync", 0xFFFFFFFF, hist_bin[0])
                        if hist_bin[0] >= 0 and (match_mask & lane_mask_rev) == 0:
                            T.atomic_add(histogram[hist_bin[0]], T.Cast("int32", T.popcount(match_mask)))
                    elif pos < seq_len[0]:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        bin_id = T.Cast("int32", key >> 22)
                        T.atomic_add(histogram[bin_id], 1)
                T.sync_threads()

                if tx == 0:
                    valid_k = T.alloc_local((1,), dtype=T.int32)
                    running = T.alloc_local((1,), dtype=T.int32)
                    found = T.alloc_local((1,), dtype=T.int32)
                    valid_k[0] = T.min(topk, seq_len[0])
                    running[0] = 0
                    found[0] = 0
                    for bin_id in T.serial(radix - 1, -1, -1):
                        count = histogram[bin_id]
                        if found[0] == 0 and running[0] + count >= valid_k[0]:
                            threshold_bin[0] = bin_id
                            candidate_count[0] = running[0]
                            remain_count[0] = valid_k[0] - running[0]
                            found[0] = 1
                        running[0] += count
                    counter[0] = 0
                T.sync_threads()

                for bin_base in T.serial(0, radix, threads):
                    bin_id = bin_base + tx
                    if bin_id < radix:
                        histogram[bin_id] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if warp_aggregated_hist:
                        sub_hist_bin = T.alloc_local((1,), dtype=T.int32)
                        sub_hist_bin[0] = -1
                        if pos < seq_len[0]:
                            bits = T.reinterpret("uint32", scores[batch_id, pos])
                            key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                            bin_id = T.Cast("int32", key >> 22)
                            if bin_id == threshold_bin[0]:
                                sub_hist_bin[0] = T.Cast("int32", (key >> 12) & 1023)
                        match_mask = T.call_extern(T.uint32, "__match_any_sync", 0xFFFFFFFF, sub_hist_bin[0])
                        if sub_hist_bin[0] >= 0 and (match_mask & lane_mask_rev) == 0:
                            T.atomic_add(histogram[sub_hist_bin[0]], T.Cast("int32", T.popcount(match_mask)))
                    elif pos < seq_len[0]:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        bin_id = T.Cast("int32", key >> 22)
                        if bin_id == threshold_bin[0]:
                            sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                            T.atomic_add(histogram[sub_bin_id], 1)
                T.sync_threads()

                if tx == 0:
                    running = T.alloc_local((1,), dtype=T.int32)
                    found = T.alloc_local((1,), dtype=T.int32)
                    old_candidate_count = T.alloc_local((1,), dtype=T.int32)
                    old_remain_count = T.alloc_local((1,), dtype=T.int32)
                    running[0] = 0
                    found[0] = 0
                    old_candidate_count[0] = candidate_count[0]
                    old_remain_count[0] = remain_count[0]
                    for bin_id in T.serial(radix - 1, -1, -1):
                        count = histogram[bin_id]
                        if found[0] == 0 and running[0] + count >= old_remain_count[0]:
                            sub_threshold_bin[0] = bin_id
                            candidate_count[0] = old_candidate_count[0] + running[0]
                            remain_count[0] = old_remain_count[0] - running[0]
                            found[0] = 1
                        running[0] += count
                    counter[0] = 0
                    threshold_count[0] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len[0]:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        bin_id = T.Cast("int32", key >> 22)
                        sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                        if bin_id > threshold_bin[0] or (bin_id == threshold_bin[0] and sub_bin_id > sub_threshold_bin[0]):
                            cand_slot = T.atomic_add(counter[0], 1, return_prev=True)
                            if cand_slot < candidate_capacity:
                                candidates[cand_slot] = pos
                        elif bin_id == threshold_bin[0] and sub_bin_id == sub_threshold_bin[0]:
                            threshold_slot = T.atomic_add(threshold_count[0], 1, return_prev=True)
                            if threshold_slot < candidate_capacity:
                                threshold_candidates[threshold_slot] = pos
                T.sync_threads()

                if direct_copy_refine:
                    if threshold_count[0] <= remain_count[0]:
                        for slot_base in T.serial(0, selection_scan_bound, threads):
                            slot = slot_base + tx
                            if slot < threshold_count[0] and slot < candidate_capacity:
                                out_slot = candidate_count[0] + slot
                                if out_slot < candidate_capacity:
                                    candidates[out_slot] = threshold_candidates[slot]
                    else:
                        for kth in T.serial(0, topk):
                            if kth < remain_count[0]:
                                local_best_score = T.alloc_local((1,), dtype=T.float32)
                                local_best_idx = T.alloc_local((1,), dtype=T.int32)
                                local_best_slot = T.alloc_local((1,), dtype=T.int32)
                                local_best_score[0] = -3.4028234663852886e38
                                local_best_idx[0] = -1
                                local_best_slot[0] = -1
                                for slot_base in T.serial(0, selection_scan_bound, threads):
                                    slot = slot_base + tx
                                    if slot < threshold_count[0] and slot < candidate_capacity:
                                        pos = threshold_candidates[slot]
                                        if pos >= 0:
                                            score = scores[batch_id, pos]
                                            if score > local_best_score[0] or (
                                                score == local_best_score[0]
                                                and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                            ):
                                                local_best_score[0] = score
                                                local_best_idx[0] = pos
                                                local_best_slot[0] = slot
                                thread_scores[tx] = local_best_score[0]
                                thread_indices[tx] = local_best_idx[0]
                                thread_slots[tx] = local_best_slot[0]
                                T.sync_threads()
                                if tx == 0:
                                    best_score = T.alloc_local((1,), dtype=T.float32)
                                    best_idx = T.alloc_local((1,), dtype=T.int32)
                                    best_slot = T.alloc_local((1,), dtype=T.int32)
                                    best_score[0] = thread_scores[0]
                                    best_idx[0] = thread_indices[0]
                                    best_slot[0] = thread_slots[0]
                                    for i in T.serial(1, threads):
                                        other_score = thread_scores[i]
                                        other_idx = thread_indices[i]
                                        other_slot = thread_slots[i]
                                        if other_idx >= 0 and (
                                            other_score > best_score[0]
                                            or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                                        ):
                                            best_score[0] = other_score
                                            best_idx[0] = other_idx
                                            best_slot[0] = other_slot
                                    out_slot = candidate_count[0] + kth
                                    if out_slot < candidate_capacity:
                                        candidates[out_slot] = best_idx[0]
                                    if best_slot[0] >= 0 and best_slot[0] < candidate_capacity:
                                        threshold_candidates[best_slot[0]] = -1
                                T.sync_threads()
                else:
                    for kth in T.serial(0, topk):
                        if kth < remain_count[0]:
                            local_best_score = T.alloc_local((1,), dtype=T.float32)
                            local_best_idx = T.alloc_local((1,), dtype=T.int32)
                            local_best_slot = T.alloc_local((1,), dtype=T.int32)
                            local_best_score[0] = -3.4028234663852886e38
                            local_best_idx[0] = -1
                            local_best_slot[0] = -1
                            for slot_base in T.serial(0, selection_scan_bound, threads):
                                slot = slot_base + tx
                                if slot < threshold_count[0] and slot < candidate_capacity:
                                    pos = threshold_candidates[slot]
                                    if pos >= 0:
                                        score = scores[batch_id, pos]
                                        if score > local_best_score[0] or (
                                            score == local_best_score[0]
                                            and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                        ):
                                            local_best_score[0] = score
                                            local_best_idx[0] = pos
                                            local_best_slot[0] = slot
                            thread_scores[tx] = local_best_score[0]
                            thread_indices[tx] = local_best_idx[0]
                            thread_slots[tx] = local_best_slot[0]
                            T.sync_threads()
                            if tx == 0:
                                best_score = T.alloc_local((1,), dtype=T.float32)
                                best_idx = T.alloc_local((1,), dtype=T.int32)
                                best_slot = T.alloc_local((1,), dtype=T.int32)
                                best_score[0] = thread_scores[0]
                                best_idx[0] = thread_indices[0]
                                best_slot[0] = thread_slots[0]
                                for i in T.serial(1, threads):
                                    other_score = thread_scores[i]
                                    other_idx = thread_indices[i]
                                    other_slot = thread_slots[i]
                                    if other_idx >= 0 and (
                                        other_score > best_score[0]
                                        or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                                    ):
                                        best_score[0] = other_score
                                        best_idx[0] = other_idx
                                        best_slot[0] = other_slot
                                out_slot = candidate_count[0] + kth
                                if out_slot < candidate_capacity:
                                    candidates[out_slot] = best_idx[0]
                                if best_slot[0] >= 0 and best_slot[0] < candidate_capacity:
                                    threshold_candidates[best_slot[0]] = -1
                            T.sync_threads()

                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if topk_id < candidate_count[0] + remain_count[0]:
                            raw_idx[0] = candidates[topk_id]
                        out_raw_indices[batch_id, topk_id] = raw_idx[0]
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, topk_id] = -1

        return topk_transform_kernel

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_select_pass_configs(tilelang))
    def topk_transform_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            lane_id = tx % 32
            lane_mask = T.uint32(1 << lane_id) + T.uint32(1 << lane_id) - T.uint32(1)
            lane_mask_rev = ~lane_mask
            histogram = T.alloc_shared((radix,), dtype=T.int32)
            counter = T.alloc_shared((1,), dtype=T.int32)
            candidate_count = T.alloc_shared((1,), dtype=T.int32)
            remain_count = T.alloc_shared((1,), dtype=T.int32)
            threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            sub_threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            threshold_count = T.alloc_shared((1,), dtype=T.int32)
            thread_scores = T.alloc_shared((threads,), dtype=T.float32)
            thread_indices = T.alloc_shared((threads,), dtype=T.int32)
            thread_slots = T.alloc_shared((threads,), dtype=T.int32)
            candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
            threshold_candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
            seq_len = T.alloc_local((1,), dtype=T.int32)
            seq_len[0] = seq_lens[batch_id]

            for bin_base in T.serial(0, radix, threads):
                bin_id = bin_base + tx
                if bin_id < radix:
                    histogram[bin_id] = 0
            if tx == 0:
                counter[0] = 0
                candidate_count[0] = 0
                remain_count[0] = 0
                threshold_bin[0] = 0
                sub_threshold_bin[0] = 0
                threshold_count[0] = 0
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if warp_aggregated_hist:
                    hist_bin = T.alloc_local((1,), dtype=T.int32)
                    hist_bin[0] = -1
                    if pos < seq_len[0]:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        hist_bin[0] = T.Cast("int32", key >> 22)
                    match_mask = T.call_extern(T.uint32, "__match_any_sync", 0xFFFFFFFF, hist_bin[0])
                    if hist_bin[0] >= 0 and (match_mask & lane_mask_rev) == 0:
                        T.atomic_add(histogram[hist_bin[0]], T.Cast("int32", T.popcount(match_mask)))
                elif pos < seq_len[0]:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    if half_coarse_hist:
                        half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                        half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                        bin_id = T.Cast("int32", half_key >> 4)
                    elif single_hist_bits == 12:
                        bin_id = T.Cast("int32", key >> 20)
                    else:
                        bin_id = T.Cast("int32", key >> 22)
                    T.atomic_add(histogram[bin_id], 1)
            T.sync_threads()

            if tx == 0:
                valid_k = T.alloc_local((1,), dtype=T.int32)
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                valid_k[0] = T.min(topk, seq_len[0])
                running[0] = 0
                found[0] = 0
                for bin_id in T.serial(radix - 1, -1, -1):
                    count = histogram[bin_id]
                    if found[0] == 0 and running[0] + count >= valid_k[0]:
                        threshold_bin[0] = bin_id
                        candidate_count[0] = running[0]
                        remain_count[0] = valid_k[0] - running[0]
                        found[0] = 1
                    running[0] += count
                counter[0] = 0
                threshold_count[0] = 0
            T.sync_threads()

            if single_hist_bits == 10 or half_coarse_hist:
                for bin_base in T.serial(0, radix, threads):
                    bin_id = bin_base + tx
                    if bin_id < radix:
                        histogram[bin_id] = 0
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if warp_aggregated_hist:
                        sub_hist_bin = T.alloc_local((1,), dtype=T.int32)
                        sub_hist_bin[0] = -1
                        if pos < seq_len[0]:
                            bits = T.reinterpret("uint32", scores[batch_id, pos])
                            key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                            if half_coarse_hist:
                                half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                                half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                                bin_id = T.Cast("int32", half_key >> 4)
                            else:
                                bin_id = T.Cast("int32", key >> 22)
                            if bin_id == threshold_bin[0]:
                                sub_hist_bin[0] = T.Cast("int32", (key >> 12) & 1023)
                        match_mask = T.call_extern(T.uint32, "__match_any_sync", 0xFFFFFFFF, sub_hist_bin[0])
                        if sub_hist_bin[0] >= 0 and (match_mask & lane_mask_rev) == 0:
                            T.atomic_add(histogram[sub_hist_bin[0]], T.Cast("int32", T.popcount(match_mask)))
                    elif pos < seq_len[0]:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        if half_coarse_hist:
                            half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                            half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                            bin_id = T.Cast("int32", half_key >> 4)
                        else:
                            bin_id = T.Cast("int32", key >> 22)
                        if bin_id == threshold_bin[0]:
                            sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                            T.atomic_add(histogram[sub_bin_id], 1)
                T.sync_threads()

                if tx == 0:
                    running = T.alloc_local((1,), dtype=T.int32)
                    found = T.alloc_local((1,), dtype=T.int32)
                    old_candidate_count = T.alloc_local((1,), dtype=T.int32)
                    old_remain_count = T.alloc_local((1,), dtype=T.int32)
                    running[0] = 0
                    found[0] = 0
                    old_candidate_count[0] = candidate_count[0]
                    old_remain_count[0] = remain_count[0]
                    for bin_id in T.serial(radix - 1, -1, -1):
                        count = histogram[bin_id]
                        if found[0] == 0 and running[0] + count >= old_remain_count[0]:
                            sub_threshold_bin[0] = bin_id
                            candidate_count[0] = old_candidate_count[0] + running[0]
                            remain_count[0] = old_remain_count[0] - running[0]
                            found[0] = 1
                        running[0] += count
                    counter[0] = 0
                    threshold_count[0] = 0
                T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len[0]:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    if half_coarse_hist:
                        half_bits = T.reinterpret("uint16", T.Cast("float16", scores[batch_id, pos]))
                        half_key = T.if_then_else((half_bits & 0x8000) != 0, ~half_bits, half_bits | 0x8000)
                        bin_id = T.Cast("int32", half_key >> 4)
                    elif single_hist_bits == 12:
                        bin_id = T.Cast("int32", key >> 20)
                    else:
                        bin_id = T.Cast("int32", key >> 22)
                    sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                    if bin_id > threshold_bin[0] or (
                        (single_hist_bits == 10 or half_coarse_hist)
                        and bin_id == threshold_bin[0]
                        and sub_bin_id > sub_threshold_bin[0]
                    ):
                        cand_slot = T.atomic_add(counter[0], 1, return_prev=True)
                        if cand_slot < candidate_capacity:
                            candidates[cand_slot] = pos
                    elif bin_id == threshold_bin[0] and (
                        (single_hist_bits != 10 and not half_coarse_hist) or sub_bin_id == sub_threshold_bin[0]
                    ):
                        threshold_slot = T.atomic_add(threshold_count[0], 1, return_prev=True)
                        if threshold_slot < candidate_capacity:
                            threshold_candidates[threshold_slot] = pos
            T.sync_threads()

            if direct_copy_refine:
                if threshold_count[0] <= remain_count[0]:
                    for slot_base in T.serial(0, selection_scan_bound, threads):
                        slot = slot_base + tx
                        if slot < threshold_count[0] and slot < candidate_capacity:
                            out_slot = candidate_count[0] + slot
                            if out_slot < candidate_capacity:
                                candidates[out_slot] = threshold_candidates[slot]
                else:
                    for kth in T.serial(0, topk):
                        if kth < remain_count[0]:
                            local_best_score = T.alloc_local((1,), dtype=T.float32)
                            local_best_idx = T.alloc_local((1,), dtype=T.int32)
                            local_best_slot = T.alloc_local((1,), dtype=T.int32)
                            local_best_score[0] = -3.4028234663852886e38
                            local_best_idx[0] = -1
                            local_best_slot[0] = -1
                            for slot_base in T.serial(0, selection_scan_bound, threads):
                                slot = slot_base + tx
                                if slot < threshold_count[0] and slot < candidate_capacity:
                                    pos = threshold_candidates[slot]
                                    if pos >= 0:
                                        score = scores[batch_id, pos]
                                        if score > local_best_score[0] or (
                                            score == local_best_score[0]
                                            and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                        ):
                                            local_best_score[0] = score
                                            local_best_idx[0] = pos
                                            local_best_slot[0] = slot
                            thread_scores[tx] = local_best_score[0]
                            thread_indices[tx] = local_best_idx[0]
                            thread_slots[tx] = local_best_slot[0]
                            T.sync_threads()
                            if tx == 0:
                                best_score = T.alloc_local((1,), dtype=T.float32)
                                best_idx = T.alloc_local((1,), dtype=T.int32)
                                best_slot = T.alloc_local((1,), dtype=T.int32)
                                best_score[0] = thread_scores[0]
                                best_idx[0] = thread_indices[0]
                                best_slot[0] = thread_slots[0]
                                for i in T.serial(1, threads):
                                    other_score = thread_scores[i]
                                    other_idx = thread_indices[i]
                                    other_slot = thread_slots[i]
                                    if other_idx >= 0 and (
                                        other_score > best_score[0]
                                        or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                                    ):
                                        best_score[0] = other_score
                                        best_idx[0] = other_idx
                                        best_slot[0] = other_slot
                                out_slot = candidate_count[0] + kth
                                if out_slot < candidate_capacity:
                                    candidates[out_slot] = best_idx[0]
                                if best_slot[0] >= 0 and best_slot[0] < candidate_capacity:
                                    threshold_candidates[best_slot[0]] = -1
                            T.sync_threads()
            else:
                for kth in T.serial(0, topk):
                    if kth < remain_count[0]:
                        local_best_score = T.alloc_local((1,), dtype=T.float32)
                        local_best_idx = T.alloc_local((1,), dtype=T.int32)
                        local_best_slot = T.alloc_local((1,), dtype=T.int32)
                        local_best_score[0] = -3.4028234663852886e38
                        local_best_idx[0] = -1
                        local_best_slot[0] = -1
                        for slot_base in T.serial(0, selection_scan_bound, threads):
                            slot = slot_base + tx
                            if slot < threshold_count[0] and slot < candidate_capacity:
                                pos = threshold_candidates[slot]
                                if pos >= 0:
                                    score = scores[batch_id, pos]
                                    if score > local_best_score[0] or (
                                        score == local_best_score[0]
                                        and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                    ):
                                        local_best_score[0] = score
                                        local_best_idx[0] = pos
                                        local_best_slot[0] = slot
                        thread_scores[tx] = local_best_score[0]
                        thread_indices[tx] = local_best_idx[0]
                        thread_slots[tx] = local_best_slot[0]
                        T.sync_threads()
                        if tx == 0:
                            best_score = T.alloc_local((1,), dtype=T.float32)
                            best_idx = T.alloc_local((1,), dtype=T.int32)
                            best_slot = T.alloc_local((1,), dtype=T.int32)
                            best_score[0] = thread_scores[0]
                            best_idx[0] = thread_indices[0]
                            best_slot[0] = thread_slots[0]
                            for i in T.serial(1, threads):
                                other_score = thread_scores[i]
                                other_idx = thread_indices[i]
                                other_slot = thread_slots[i]
                                if other_idx >= 0 and (
                                    other_score > best_score[0]
                                    or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                                ):
                                    best_score[0] = other_score
                                    best_idx[0] = other_idx
                                    best_slot[0] = other_slot
                            out_slot = candidate_count[0] + kth
                            if out_slot < candidate_capacity:
                                candidates[out_slot] = best_idx[0]
                            if best_slot[0] >= 0 and best_slot[0] < candidate_capacity:
                                threshold_candidates[best_slot[0]] = -1
                        T.sync_threads()

            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk:
                    raw_idx = T.alloc_local((1,), dtype=T.int32)
                    raw_idx[0] = -1
                    if topk_id < candidate_count[0] + remain_count[0]:
                        raw_idx[0] = candidates[topk_id]
                    if raw_idx[0] >= 0:
                        page_id = raw_idx[0] // page_size
                        offset = raw_idx[0] - page_id * page_size
                        out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, topk_id] = -1

    return topk_transform_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_histogram_kernel(
    max_seq_len: int, score_stride: int, chunk_size: int = 2048, radix: int = 1024, threads: int = 256
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_chunks_static = (max_seq_len + chunk_size - 1) // chunk_size

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_split_hist_s{max_seq_len}_c{chunk_size}_t{threads}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_hist_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        histograms: T.Tensor[(batch_size, num_chunks, radix), T.int32],
    ):
        with T.Kernel(batch_size, num_chunks_static, threads=threads) as (batch_id, chunk_id):
            tx = T.get_thread_binding()
            chunk_start = chunk_id * chunk_size
            seq_len = seq_lens[batch_id]

            for bin_base in T.serial(0, radix, threads):
                bin_id = bin_base + tx
                if bin_id < radix:
                    histograms[batch_id, chunk_id, bin_id] = 0
            T.sync_threads()

            for off_base in T.serial(0, chunk_size, threads):
                off = off_base + tx
                pos = chunk_start + off
                if off < chunk_size and pos < seq_len and pos < max_seq_len:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    bin_id = T.Cast("int32", key >> 22)
                    T.atomic_add(histograms[batch_id, chunk_id, bin_id], 1)

    return topk_transform_split_hist_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_threshold_kernel(
    topk: int, num_chunks_static: int, radix: int = 1024, threads: int = 256
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_split_threshold_k{topk}_c{num_chunks_static}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_threshold_kernel(
        histograms: T.Tensor[(batch_size, num_chunks_static, radix), T.int32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        threshold_meta: T.Tensor[(batch_size, 8), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if tx == 0:
                valid_k = T.alloc_local((1,), dtype=T.int32)
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                valid_k[0] = T.min(topk, seq_lens[batch_id])
                running[0] = 0
                found[0] = 0
                threshold_meta[batch_id, 0] = 0
                threshold_meta[batch_id, 1] = 0
                threshold_meta[batch_id, 2] = valid_k[0]
                threshold_meta[batch_id, 3] = 0
                threshold_meta[batch_id, 4] = 0
                threshold_meta[batch_id, 5] = valid_k[0]
                threshold_meta[batch_id, 6] = 0
                threshold_meta[batch_id, 7] = 0
                for bin_id in T.serial(radix - 1, -1, -1):
                    count = T.alloc_local((1,), dtype=T.int32)
                    count[0] = 0
                    for chunk_id in T.serial(0, num_chunks_static):
                        count[0] += histograms[batch_id, chunk_id, bin_id]
                    if found[0] == 0 and running[0] + count[0] >= valid_k[0]:
                        threshold_meta[batch_id, 0] = bin_id
                        threshold_meta[batch_id, 1] = running[0]
                        threshold_meta[batch_id, 2] = valid_k[0] - running[0]
                        found[0] = 1
                    running[0] += count[0]

    return topk_transform_split_threshold_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_sub_histogram_kernel(
    max_seq_len: int, score_stride: int, chunk_size: int = 2048, radix: int = 1024, threads: int = 256
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_chunks_static = (max_seq_len + chunk_size - 1) // chunk_size

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_split_sub_hist_s{max_seq_len}_c{chunk_size}_t{threads}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_sub_hist_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        threshold_meta: T.Tensor[(batch_size, 8), T.int32],
        histograms: T.Tensor[(batch_size, num_chunks, radix), T.int32],
    ):
        with T.Kernel(batch_size, num_chunks_static, threads=threads) as (batch_id, chunk_id):
            tx = T.get_thread_binding()
            chunk_start = chunk_id * chunk_size
            seq_len = seq_lens[batch_id]
            threshold_bin = threshold_meta[batch_id, 0]

            for bin_base in T.serial(0, radix, threads):
                bin_id = bin_base + tx
                if bin_id < radix:
                    histograms[batch_id, chunk_id, bin_id] = 0
            T.sync_threads()

            for off_base in T.serial(0, chunk_size, threads):
                off = off_base + tx
                pos = chunk_start + off
                if off < chunk_size and pos < seq_len and pos < max_seq_len:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    bin_id = T.Cast("int32", key >> 22)
                    if bin_id == threshold_bin:
                        sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                        T.atomic_add(histograms[batch_id, chunk_id, sub_bin_id], 1)

    return topk_transform_split_sub_hist_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_sub_threshold_kernel(
    num_chunks_static: int, radix: int = 1024, threads: int = 256
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_split_sub_threshold_c{num_chunks_static}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_sub_threshold_kernel(
        histograms: T.Tensor[(batch_size, num_chunks_static, radix), T.int32],
        threshold_meta: T.Tensor[(batch_size, 8), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if tx == 0:
                old_candidate_count = T.alloc_local((1,), dtype=T.int32)
                old_remain_count = T.alloc_local((1,), dtype=T.int32)
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                old_candidate_count[0] = threshold_meta[batch_id, 1]
                old_remain_count[0] = threshold_meta[batch_id, 2]
                running[0] = 0
                found[0] = 0
                threshold_meta[batch_id, 3] = 0
                threshold_meta[batch_id, 4] = old_candidate_count[0]
                threshold_meta[batch_id, 5] = old_remain_count[0]
                threshold_meta[batch_id, 6] = 0
                for bin_id in T.serial(radix - 1, -1, -1):
                    count = T.alloc_local((1,), dtype=T.int32)
                    count[0] = 0
                    for chunk_id in T.serial(0, num_chunks_static):
                        count[0] += histograms[batch_id, chunk_id, bin_id]
                    if found[0] == 0 and running[0] + count[0] >= old_remain_count[0]:
                        threshold_meta[batch_id, 3] = bin_id
                        threshold_meta[batch_id, 4] = old_candidate_count[0] + running[0]
                        threshold_meta[batch_id, 5] = old_remain_count[0] - running[0]
                        found[0] = 1
                    running[0] += count[0]

    return topk_transform_split_sub_threshold_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_radix_count_kernel(
    max_seq_len: int,
    score_stride: int,
    current_bit: int,
    chunk_size: int = 2048,
    threads: int = 256,
    name_prefix: str = "split_radix",
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_chunks = T.dynamic("num_chunks")
    radix = 256

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_{name_prefix}_count_s{max_seq_len}_c{chunk_size}_b{current_bit}_t{threads}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_radix_count_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        counts: T.Tensor[(batch_size, num_chunks, radix), T.int32],
    ):
        with T.Kernel(batch_size, num_chunks, threads=threads) as (batch_id, chunk_id):
            tx = T.get_thread_binding()
            chunk_start = chunk_id * chunk_size
            seq_len = seq_lens[batch_id]

            if tx < radix:
                counts[batch_id, chunk_id, tx] = 0
            T.sync_threads()

            for off_base in T.serial(0, chunk_size, threads):
                off = off_base + tx
                pos = chunk_start + off
                if off < chunk_size and pos < seq_len and pos < max_seq_len:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    prefix_match = T.alloc_local((1,), dtype=T.int32)
                    prefix_match[0] = 1
                    if current_bit <= 16:
                        if T.Cast("int32", (key >> 24) & 255) != desired_digits[batch_id, 0]:
                            prefix_match[0] = 0
                    if current_bit <= 8:
                        if T.Cast("int32", (key >> 16) & 255) != desired_digits[batch_id, 1]:
                            prefix_match[0] = 0
                    if current_bit == 0:
                        if T.Cast("int32", (key >> 8) & 255) != desired_digits[batch_id, 2]:
                            prefix_match[0] = 0
                    if prefix_match[0] != 0:
                        digit = T.Cast("int32", (key >> current_bit) & 255)
                        T.atomic_add(counts[batch_id, chunk_id, digit], 1)

    return topk_transform_split_radix_count_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_radix_threshold_kernel(
    topk: int,
    num_chunks_static: int,
    current_bit: int,
    threads: int = 256,
    name_prefix: str = "split_radix",
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    radix = 256

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_{name_prefix}_threshold_k{topk}_c{num_chunks_static}_b{current_bit}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_radix_threshold_kernel(
        counts: T.Tensor[(batch_size, num_chunks_static, radix), T.int32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        k_to_find: T.Tensor[(batch_size,), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if tx == 0:
                seq_len = seq_lens[batch_id]
                valid_k = T.min(topk, seq_len)
                rank = T.max(seq_len - valid_k + 1, 1)
                target = T.if_then_else(current_bit == 24, rank, k_to_find[batch_id])
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                selected_digit = T.alloc_local((1,), dtype=T.int32)
                running[0] = 0
                found[0] = 0
                selected_digit[0] = 0
                for digit in T.serial(0, radix):
                    count = T.alloc_local((1,), dtype=T.int32)
                    count[0] = 0
                    for chunk_id in T.serial(0, num_chunks_static):
                        count[0] += counts[batch_id, chunk_id, digit]
                    if found[0] == 0 and running[0] + count[0] >= target:
                        selected_digit[0] = digit
                        k_to_find[batch_id] = target - running[0]
                        found[0] = 1
                    running[0] += count[0]
                desired_digits[batch_id, (24 - current_bit) // 8] = selected_digit[0]

    return topk_transform_split_radix_threshold_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_radix_gather_count_kernel(
    max_seq_len: int,
    score_stride: int,
    chunk_size: int = 2048,
    threads: int = 256,
    name_prefix: str = "split_radix",
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_chunks = T.dynamic("num_chunks")

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_{name_prefix}_gather_count_s{max_seq_len}_c{chunk_size}_t{threads}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_radix_gather_count_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        greater_counts: T.Tensor[(batch_size, num_chunks), T.int32],
        equal_counts: T.Tensor[(batch_size, num_chunks), T.int32],
    ):
        with T.Kernel(batch_size, num_chunks, threads=threads) as (batch_id, chunk_id):
            tx = T.get_thread_binding()
            chunk_start = chunk_id * chunk_size
            seq_len = seq_lens[batch_id]
            greater_counter = T.alloc_shared((1,), dtype=T.int32)
            equal_counter = T.alloc_shared((1,), dtype=T.int32)

            if tx == 0:
                greater_counter[0] = 0
                equal_counter[0] = 0
            T.sync_threads()

            for off_base in T.serial(0, chunk_size, threads):
                off = off_base + tx
                pos = chunk_start + off
                if off < chunk_size and pos < seq_len and pos < max_seq_len:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    d0 = desired_digits[batch_id, 0]
                    d1 = desired_digits[batch_id, 1]
                    d2 = desired_digits[batch_id, 2]
                    d3 = desired_digits[batch_id, 3]
                    k0 = T.Cast("int32", (key >> 24) & 255)
                    k1 = T.Cast("int32", (key >> 16) & 255)
                    k2 = T.Cast("int32", (key >> 8) & 255)
                    k3 = T.Cast("int32", key & 255)
                    if k0 > d0 or (k0 == d0 and (k1 > d1 or (k1 == d1 and (k2 > d2 or (k2 == d2 and k3 > d3))))):
                        T.atomic_add(greater_counter[0], 1)
                    elif k0 == d0 and k1 == d1 and k2 == d2 and k3 == d3:
                        T.atomic_add(equal_counter[0], 1)
            T.sync_threads()

            if tx == 0:
                greater_counts[batch_id, chunk_id] = greater_counter[0]
                equal_counts[batch_id, chunk_id] = equal_counter[0]

    return topk_transform_split_radix_gather_count_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_radix_prefix_kernel(
    topk: int,
    num_chunks_static: int,
    write_raw: bool,
    threads: int = 256,
    name_prefix: str = "split_radix",
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")

    if write_raw:
        @_tilelang_jit(
            tilelang,
            _tilelang_topk_split_hist_jit_name(
                f"dsv4_topk_transform_512_{name_prefix}_prefix_k{topk}_c{num_chunks_static}_raw"
            ),
            pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
        )
        def topk_transform_split_radix_prefix_kernel(
            seq_lens: T.Tensor[(batch_size,), T.int32],
            greater_counts: T.Tensor[(batch_size, num_chunks_static), T.int32],
            equal_counts: T.Tensor[(batch_size, num_chunks_static), T.int32],
            greater_offsets: T.Tensor[(batch_size, num_chunks_static), T.int32],
            equal_offsets: T.Tensor[(batch_size, num_chunks_static), T.int32],
            gather_meta: T.Tensor[(batch_size, 4), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                if tx == 0:
                    greater_running = T.alloc_local((1,), dtype=T.int32)
                    equal_running = T.alloc_local((1,), dtype=T.int32)
                    greater_running[0] = 0
                    equal_running[0] = 0
                    for chunk_id in T.serial(0, num_chunks_static):
                        greater_offsets[batch_id, chunk_id] = greater_running[0]
                        equal_offsets[batch_id, chunk_id] = equal_running[0]
                        greater_running[0] += greater_counts[batch_id, chunk_id]
                        equal_running[0] += equal_counts[batch_id, chunk_id]
                    gather_meta[batch_id, 0] = greater_running[0]
                    gather_meta[batch_id, 1] = T.min(topk, seq_lens[batch_id])
                    gather_meta[batch_id, 2] = equal_running[0]
                    gather_meta[batch_id, 3] = 0
                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        out_page_indices[batch_id, topk_id] = -1
                        out_raw_indices[batch_id, topk_id] = -1

        return topk_transform_split_radix_prefix_kernel

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_{name_prefix}_prefix_k{topk}_c{num_chunks_static}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_radix_prefix_kernel(
        seq_lens: T.Tensor[(batch_size,), T.int32],
        greater_counts: T.Tensor[(batch_size, num_chunks_static), T.int32],
        equal_counts: T.Tensor[(batch_size, num_chunks_static), T.int32],
        greater_offsets: T.Tensor[(batch_size, num_chunks_static), T.int32],
        equal_offsets: T.Tensor[(batch_size, num_chunks_static), T.int32],
        gather_meta: T.Tensor[(batch_size, 4), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if tx == 0:
                greater_running = T.alloc_local((1,), dtype=T.int32)
                equal_running = T.alloc_local((1,), dtype=T.int32)
                greater_running[0] = 0
                equal_running[0] = 0
                for chunk_id in T.serial(0, num_chunks_static):
                    greater_offsets[batch_id, chunk_id] = greater_running[0]
                    equal_offsets[batch_id, chunk_id] = equal_running[0]
                    greater_running[0] += greater_counts[batch_id, chunk_id]
                    equal_running[0] += equal_counts[batch_id, chunk_id]
                gather_meta[batch_id, 0] = greater_running[0]
                gather_meta[batch_id, 1] = T.min(topk, seq_lens[batch_id])
                gather_meta[batch_id, 2] = equal_running[0]
                gather_meta[batch_id, 3] = 0
            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk:
                    out_page_indices[batch_id, topk_id] = -1

    return topk_transform_split_radix_prefix_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_radix_gather_write_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    page_size: int,
    write_raw: bool,
    chunk_size: int = 2048,
    threads: int = 256,
    name_prefix: str = "split_radix",
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_chunks = T.dynamic("num_chunks")
    num_pages = T.dynamic("num_pages")
    jit_name = _tilelang_topk_split_hist_jit_name(
        f"dsv4_topk_transform_512_{name_prefix}_gather_write_k{topk}_s{max_seq_len}_c{chunk_size}_t{threads}"
    )

    if write_raw:
        @_tilelang_jit(tilelang, f"{jit_name}_raw", pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang))
        def topk_transform_split_radix_gather_write_kernel(
            scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            desired_digits: T.Tensor[(batch_size, 4), T.int32],
            greater_offsets: T.Tensor[(batch_size, num_chunks), T.int32],
            equal_offsets: T.Tensor[(batch_size, num_chunks), T.int32],
            gather_meta: T.Tensor[(batch_size, 4), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, num_chunks, threads=threads) as (batch_id, chunk_id):
                tx = T.get_thread_binding()
                chunk_start = chunk_id * chunk_size
                seq_len = seq_lens[batch_id]
                valid_k = gather_meta[batch_id, 1]
                greater_total = gather_meta[batch_id, 0]
                greater_counter = T.alloc_shared((1,), dtype=T.int32)
                equal_counter = T.alloc_shared((1,), dtype=T.int32)

                if tx == 0:
                    greater_counter[0] = 0
                    equal_counter[0] = 0
                T.sync_threads()

                for off_base in T.serial(0, chunk_size, threads):
                    off = off_base + tx
                    pos = chunk_start + off
                    if off < chunk_size and pos < seq_len and pos < max_seq_len:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        d0 = desired_digits[batch_id, 0]
                        d1 = desired_digits[batch_id, 1]
                        d2 = desired_digits[batch_id, 2]
                        d3 = desired_digits[batch_id, 3]
                        k0 = T.Cast("int32", (key >> 24) & 255)
                        k1 = T.Cast("int32", (key >> 16) & 255)
                        k2 = T.Cast("int32", (key >> 8) & 255)
                        k3 = T.Cast("int32", key & 255)
                        if k0 > d0 or (k0 == d0 and (k1 > d1 or (k1 == d1 and (k2 > d2 or (k2 == d2 and k3 > d3))))):
                            greater_slot = T.atomic_add(greater_counter[0], 1, return_prev=True)
                            greater_out_slot = greater_offsets[batch_id, chunk_id] + greater_slot
                            if greater_out_slot < valid_k and greater_out_slot < topk:
                                page_id = pos // page_size
                                offset = pos - page_id * page_size
                                out_page_indices[batch_id, greater_out_slot] = page_tables[batch_id, page_id] * page_size + offset
                                out_raw_indices[batch_id, greater_out_slot] = pos
                        elif k0 == d0 and k1 == d1 and k2 == d2 and k3 == d3:
                            equal_slot = T.atomic_add(equal_counter[0], 1, return_prev=True)
                            equal_out_slot = greater_total + equal_offsets[batch_id, chunk_id] + equal_slot
                            if equal_out_slot < valid_k and equal_out_slot < topk:
                                page_id = pos // page_size
                                offset = pos - page_id * page_size
                                out_page_indices[batch_id, equal_out_slot] = page_tables[batch_id, page_id] * page_size + offset
                                out_raw_indices[batch_id, equal_out_slot] = pos

        return topk_transform_split_radix_gather_write_kernel

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang))
    def topk_transform_split_radix_gather_write_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        greater_offsets: T.Tensor[(batch_size, num_chunks), T.int32],
        equal_offsets: T.Tensor[(batch_size, num_chunks), T.int32],
        gather_meta: T.Tensor[(batch_size, 4), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, num_chunks, threads=threads) as (batch_id, chunk_id):
            tx = T.get_thread_binding()
            chunk_start = chunk_id * chunk_size
            seq_len = seq_lens[batch_id]
            valid_k = gather_meta[batch_id, 1]
            greater_total = gather_meta[batch_id, 0]
            greater_counter = T.alloc_shared((1,), dtype=T.int32)
            equal_counter = T.alloc_shared((1,), dtype=T.int32)

            if tx == 0:
                greater_counter[0] = 0
                equal_counter[0] = 0
            T.sync_threads()

            for off_base in T.serial(0, chunk_size, threads):
                off = off_base + tx
                pos = chunk_start + off
                if off < chunk_size and pos < seq_len and pos < max_seq_len:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    d0 = desired_digits[batch_id, 0]
                    d1 = desired_digits[batch_id, 1]
                    d2 = desired_digits[batch_id, 2]
                    d3 = desired_digits[batch_id, 3]
                    k0 = T.Cast("int32", (key >> 24) & 255)
                    k1 = T.Cast("int32", (key >> 16) & 255)
                    k2 = T.Cast("int32", (key >> 8) & 255)
                    k3 = T.Cast("int32", key & 255)
                    if k0 > d0 or (k0 == d0 and (k1 > d1 or (k1 == d1 and (k2 > d2 or (k2 == d2 and k3 > d3))))):
                        greater_slot = T.atomic_add(greater_counter[0], 1, return_prev=True)
                        greater_out_slot = greater_offsets[batch_id, chunk_id] + greater_slot
                        if greater_out_slot < valid_k and greater_out_slot < topk:
                            page_id = pos // page_size
                            offset = pos - page_id * page_size
                            out_page_indices[batch_id, greater_out_slot] = page_tables[batch_id, page_id] * page_size + offset
                    elif k0 == d0 and k1 == d1 and k2 == d2 and k3 == d3:
                        equal_slot = T.atomic_add(equal_counter[0], 1, return_prev=True)
                        equal_out_slot = greater_total + equal_offsets[batch_id, chunk_id] + equal_slot
                        if equal_out_slot < valid_k and equal_out_slot < topk:
                            page_id = pos // page_size
                            offset = pos - page_id * page_size
                            out_page_indices[batch_id, equal_out_slot] = page_tables[batch_id, page_id] * page_size + offset

    return topk_transform_split_radix_gather_write_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_direct_init_kernel(
    topk: int,
    write_raw: bool,
    threads: int = 256,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")

    if write_raw:
        @_tilelang_jit(
            tilelang,
            _tilelang_topk_split_hist_jit_name(f"dsv4_topk_transform_512_v2_large_direct_init_k{topk}_raw"),
            pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
        )
        def topk_transform_v2_large_direct_init_kernel(
            counters: T.Tensor[(batch_size, 2), T.int32],
            greater_candidates: T.Tensor[(batch_size, topk), T.int32],
            equal_candidates: T.Tensor[(batch_size, topk), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                if tx < 2:
                    counters[batch_id, tx] = 0
                for slot_base in T.serial(0, topk, threads):
                    slot = slot_base + tx
                    if slot < topk:
                        greater_candidates[batch_id, slot] = -1
                        equal_candidates[batch_id, slot] = -1
                        out_page_indices[batch_id, slot] = -1
                        out_raw_indices[batch_id, slot] = -1

        return topk_transform_v2_large_direct_init_kernel

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(f"dsv4_topk_transform_512_v2_large_direct_init_k{topk}"),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_v2_large_direct_init_kernel(
        counters: T.Tensor[(batch_size, 2), T.int32],
        greater_candidates: T.Tensor[(batch_size, topk), T.int32],
        equal_candidates: T.Tensor[(batch_size, topk), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if tx < 2:
                counters[batch_id, tx] = 0
            for slot_base in T.serial(0, topk, threads):
                slot = slot_base + tx
                if slot < topk:
                    greater_candidates[batch_id, slot] = -1
                    equal_candidates[batch_id, slot] = -1
                    out_page_indices[batch_id, slot] = -1

    return topk_transform_v2_large_direct_init_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_direct_scatter_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    chunk_size: int = 22528,
    threads: int = 512,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_chunks = T.dynamic("num_chunks")

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_v2_large_direct_scatter_k{topk}_s{max_seq_len}_c{chunk_size}_t{threads}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_v2_large_direct_scatter_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        counters: T.Tensor[(batch_size, 2), T.int32],
        greater_candidates: T.Tensor[(batch_size, topk), T.int32],
        equal_candidates: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, num_chunks, threads=threads) as (batch_id, chunk_id):
            tx = T.get_thread_binding()
            chunk_start = chunk_id * chunk_size
            seq_len = seq_lens[batch_id]

            for off_base in T.serial(0, chunk_size, threads):
                off = off_base + tx
                pos = chunk_start + off
                if off < chunk_size and pos < seq_len and pos < max_seq_len:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    d0 = desired_digits[batch_id, 0]
                    d1 = desired_digits[batch_id, 1]
                    d2 = desired_digits[batch_id, 2]
                    d3 = desired_digits[batch_id, 3]
                    k0 = T.Cast("int32", (key >> 24) & 255)
                    k1 = T.Cast("int32", (key >> 16) & 255)
                    k2 = T.Cast("int32", (key >> 8) & 255)
                    k3 = T.Cast("int32", key & 255)
                    if k0 > d0 or (k0 == d0 and (k1 > d1 or (k1 == d1 and (k2 > d2 or (k2 == d2 and k3 > d3))))):
                        greater_slot = T.atomic_add(counters[batch_id, 0], 1, return_prev=True)
                        if greater_slot < topk:
                            greater_candidates[batch_id, greater_slot] = pos
                    elif k0 == d0 and k1 == d1 and k2 == d2 and k3 == d3:
                        equal_slot = T.atomic_add(counters[batch_id, 1], 1, return_prev=True)
                        if equal_slot < topk:
                            equal_candidates[batch_id, equal_slot] = pos

    return topk_transform_v2_large_direct_scatter_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_direct_finalize_kernel(
    topk: int,
    page_size: int,
    write_raw: bool,
    threads: int = 256,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")

    if write_raw:
        @_tilelang_jit(
            tilelang,
            _tilelang_topk_split_hist_jit_name(f"dsv4_topk_transform_512_v2_large_direct_finalize_k{topk}_p{page_size}_raw"),
            pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
        )
        def topk_transform_v2_large_direct_finalize_kernel(
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            counters: T.Tensor[(batch_size, 2), T.int32],
            greater_candidates: T.Tensor[(batch_size, topk), T.int32],
            equal_candidates: T.Tensor[(batch_size, topk), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                valid_k = T.min(topk, seq_lens[batch_id])
                greater_total = T.min(counters[batch_id, 0], valid_k)
                for slot_base in T.serial(0, topk, threads):
                    slot = slot_base + tx
                    if slot < valid_k:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if slot < greater_total:
                            raw_idx[0] = greater_candidates[batch_id, slot]
                        else:
                            equal_slot = slot - greater_total
                            if equal_slot < topk:
                                raw_idx[0] = equal_candidates[batch_id, equal_slot]
                        out_raw_indices[batch_id, slot] = raw_idx[0]
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, slot] = page_tables[batch_id, page_id] * page_size + offset

        return topk_transform_v2_large_direct_finalize_kernel

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(f"dsv4_topk_transform_512_v2_large_direct_finalize_k{topk}_p{page_size}"),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_v2_large_direct_finalize_kernel(
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        counters: T.Tensor[(batch_size, 2), T.int32],
        greater_candidates: T.Tensor[(batch_size, topk), T.int32],
        equal_candidates: T.Tensor[(batch_size, topk), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            valid_k = T.min(topk, seq_lens[batch_id])
            greater_total = T.min(counters[batch_id, 0], valid_k)
            for slot_base in T.serial(0, topk, threads):
                slot = slot_base + tx
                if slot < valid_k:
                    raw_idx = T.alloc_local((1,), dtype=T.int32)
                    raw_idx[0] = -1
                    if slot < greater_total:
                        raw_idx[0] = greater_candidates[batch_id, slot]
                    else:
                        equal_slot = slot - greater_total
                        if equal_slot < topk:
                            raw_idx[0] = equal_candidates[batch_id, equal_slot]
                    if raw_idx[0] >= 0:
                        page_id = raw_idx[0] // page_size
                        offset = raw_idx[0] - page_id * page_size
                        out_page_indices[batch_id, slot] = page_tables[batch_id, page_id] * page_size + offset

    return topk_transform_v2_large_direct_finalize_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_candidate_init_kernel(
    topk: int,
    candidate_capacity: int,
    write_raw: bool,
    threads: int = 256,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")

    if write_raw:
        @_tilelang_jit(
            tilelang,
            _tilelang_topk_split_hist_jit_name(
                f"dsv4_topk_transform_512_v2_large_candidate_init_k{topk}_cap{candidate_capacity}_raw"
            ),
            pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
        )
        def topk_transform_v2_large_candidate_init_kernel(
            counters: T.Tensor[(batch_size, 3), T.int32],
            counts: T.Tensor[(batch_size, 256), T.int32],
            greater_candidates: T.Tensor[(batch_size, topk), T.int32],
            equal_candidates: T.Tensor[(batch_size, candidate_capacity), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                if tx < 3:
                    counters[batch_id, tx] = 0
                if tx < 256:
                    counts[batch_id, tx] = 0
                for slot_base in T.serial(0, candidate_capacity, threads):
                    slot = slot_base + tx
                    if slot < candidate_capacity:
                        equal_candidates[batch_id, slot] = -1
                for slot_base in T.serial(0, topk, threads):
                    slot = slot_base + tx
                    if slot < topk:
                        greater_candidates[batch_id, slot] = -1
                        out_page_indices[batch_id, slot] = -1
                        out_raw_indices[batch_id, slot] = -1

        return topk_transform_v2_large_candidate_init_kernel

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_v2_large_candidate_init_k{topk}_cap{candidate_capacity}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_v2_large_candidate_init_kernel(
        counters: T.Tensor[(batch_size, 3), T.int32],
        counts: T.Tensor[(batch_size, 256), T.int32],
        greater_candidates: T.Tensor[(batch_size, topk), T.int32],
        equal_candidates: T.Tensor[(batch_size, candidate_capacity), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if tx < 3:
                counters[batch_id, tx] = 0
            if tx < 256:
                counts[batch_id, tx] = 0
            for slot_base in T.serial(0, candidate_capacity, threads):
                slot = slot_base + tx
                if slot < candidate_capacity:
                    equal_candidates[batch_id, slot] = -1
            for slot_base in T.serial(0, topk, threads):
                slot = slot_base + tx
                if slot < topk:
                    greater_candidates[batch_id, slot] = -1
                    out_page_indices[batch_id, slot] = -1

    return topk_transform_v2_large_candidate_init_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_candidate_gather_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    candidate_capacity: int,
    prefix_bytes: int = 1,
    chunk_size: int = 22528,
    threads: int = 512,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_chunks_static = (max_seq_len + chunk_size - 1) // chunk_size

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_v2_large_candidate_gather_k{topk}_s{max_seq_len}_cap{candidate_capacity}_p{prefix_bytes}_c{chunk_size}_t{threads}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_v2_large_candidate_gather_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        counters: T.Tensor[(batch_size, 3), T.int32],
        greater_candidates: T.Tensor[(batch_size, topk), T.int32],
        equal_candidates: T.Tensor[(batch_size, candidate_capacity), T.int32],
    ):
        with T.Kernel(batch_size, num_chunks_static, threads=threads) as (batch_id, chunk_id):
            tx = T.get_thread_binding()
            chunk_start = chunk_id * chunk_size
            seq_len = seq_lens[batch_id]
            d0 = desired_digits[batch_id, 0]
            d1 = desired_digits[batch_id, 1]

            for off_base in T.serial(0, chunk_size, threads):
                off = off_base + tx
                pos = chunk_start + off
                if off < chunk_size and pos < seq_len and pos < max_seq_len:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    k0 = T.Cast("int32", (key >> 24) & 255)
                    k1 = T.Cast("int32", (key >> 16) & 255)
                    if prefix_bytes == 1:
                        if k0 > d0:
                            greater_slot = T.atomic_add(counters[batch_id, 0], 1, return_prev=True)
                            if greater_slot < topk:
                                greater_candidates[batch_id, greater_slot] = pos
                        elif k0 == d0:
                            equal_slot = T.atomic_add(counters[batch_id, 1], 1, return_prev=True)
                            if equal_slot < candidate_capacity:
                                equal_candidates[batch_id, equal_slot] = pos
                            else:
                                counters[batch_id, 2] = 1
                    else:
                        if k0 > d0 or (k0 == d0 and k1 > d1):
                            greater_slot = T.atomic_add(counters[batch_id, 0], 1, return_prev=True)
                            if greater_slot < topk:
                                greater_candidates[batch_id, greater_slot] = pos
                        elif k0 == d0 and k1 == d1:
                            equal_slot = T.atomic_add(counters[batch_id, 1], 1, return_prev=True)
                            if equal_slot < candidate_capacity:
                                equal_candidates[batch_id, equal_slot] = pos
                            else:
                                counters[batch_id, 2] = 1

    return topk_transform_v2_large_candidate_gather_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_candidate_count_kernel(
    max_seq_len: int,
    score_stride: int,
    current_bit: int,
    candidate_capacity: int,
    threads: int = 256,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_v2_large_candidate_count_s{max_seq_len}_cap{candidate_capacity}_b{current_bit}_t{threads}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_v2_large_candidate_count_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        counters: T.Tensor[(batch_size, 3), T.int32],
        equal_candidates: T.Tensor[(batch_size, candidate_capacity), T.int32],
        counts: T.Tensor[(batch_size, 256), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if tx < 256:
                counts[batch_id, tx] = 0
            T.sync_threads()

            equal_total = T.min(counters[batch_id, 1], candidate_capacity)
            for slot_base in T.serial(0, candidate_capacity, threads):
                slot = slot_base + tx
                if slot < equal_total:
                    pos = equal_candidates[batch_id, slot]
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    prefix_match = T.alloc_local((1,), dtype=T.int32)
                    prefix_match[0] = 1
                    if current_bit <= 8:
                        if T.Cast("int32", (key >> 16) & 255) != desired_digits[batch_id, 1]:
                            prefix_match[0] = 0
                    if current_bit == 0:
                        if T.Cast("int32", (key >> 8) & 255) != desired_digits[batch_id, 2]:
                            prefix_match[0] = 0
                    if prefix_match[0] != 0:
                        digit = T.Cast("int32", (key >> current_bit) & 255)
                        T.atomic_add(counts[batch_id, digit], 1)

    return topk_transform_v2_large_candidate_count_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_candidate_threshold_kernel(
    topk: int,
    current_bit: int,
    threads: int = 256,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")

    @_tilelang_jit(
        tilelang,
        _tilelang_topk_split_hist_jit_name(
            f"dsv4_topk_transform_512_v2_large_candidate_threshold_k{topk}_b{current_bit}"
        ),
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_v2_large_candidate_threshold_kernel(
        counts: T.Tensor[(batch_size, 256), T.int32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        k_to_find: T.Tensor[(batch_size,), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if tx == 0:
                target = k_to_find[batch_id]
                running = T.alloc_local((1,), dtype=T.int32)
                found = T.alloc_local((1,), dtype=T.int32)
                selected_digit = T.alloc_local((1,), dtype=T.int32)
                running[0] = 0
                found[0] = 0
                selected_digit[0] = 0
                for digit in T.serial(0, 256):
                    count = counts[batch_id, digit]
                    if found[0] == 0 and running[0] + count >= target:
                        selected_digit[0] = digit
                        k_to_find[batch_id] = target - running[0]
                        found[0] = 1
                    running[0] += count
                desired_digits[batch_id, (24 - current_bit) // 8] = selected_digit[0]

    return topk_transform_v2_large_candidate_threshold_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_candidate_finalize_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    page_size: int,
    candidate_capacity: int,
    write_raw: bool,
    threads: int = 256,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    jit_name = _tilelang_topk_split_hist_jit_name(
        f"dsv4_topk_transform_512_v2_large_candidate_finalize_k{topk}_s{max_seq_len}_cap{candidate_capacity}_t{threads}"
    )

    if write_raw:
        @_tilelang_jit(tilelang, f"{jit_name}_raw", pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang))
        def topk_transform_v2_large_candidate_finalize_kernel(
            scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            desired_digits: T.Tensor[(batch_size, 4), T.int32],
            counters: T.Tensor[(batch_size, 3), T.int32],
            greater_candidates: T.Tensor[(batch_size, topk), T.int32],
            equal_candidates: T.Tensor[(batch_size, candidate_capacity), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                valid_k = T.min(topk, seq_lens[batch_id])
                greater_total = T.min(counters[batch_id, 0], valid_k)
                equal_total = T.min(counters[batch_id, 1], candidate_capacity)
                counter = T.alloc_shared((1,), dtype=T.int32)
                if tx == 0:
                    counter[0] = greater_total
                T.sync_threads()

                for slot_base in T.serial(0, topk, threads):
                    slot = slot_base + tx
                    if slot < greater_total:
                        raw_idx = greater_candidates[batch_id, slot]
                        out_raw_indices[batch_id, slot] = raw_idx
                        if raw_idx >= 0:
                            page_id = raw_idx // page_size
                            offset = raw_idx - page_id * page_size
                            out_page_indices[batch_id, slot] = page_tables[batch_id, page_id] * page_size + offset

                for slot_base in T.serial(0, candidate_capacity, threads):
                    slot = slot_base + tx
                    if slot < equal_total:
                        pos = equal_candidates[batch_id, slot]
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        d0 = desired_digits[batch_id, 0]
                        d1 = desired_digits[batch_id, 1]
                        d2 = desired_digits[batch_id, 2]
                        d3 = desired_digits[batch_id, 3]
                        k0 = T.Cast("int32", (key >> 24) & 255)
                        k1 = T.Cast("int32", (key >> 16) & 255)
                        k2 = T.Cast("int32", (key >> 8) & 255)
                        k3 = T.Cast("int32", key & 255)
                        if k0 > d0 or (k0 == d0 and (k1 > d1 or (k1 == d1 and (k2 > d2 or (k2 == d2 and k3 >= d3))))):
                            out_slot = T.atomic_add(counter[0], 1, return_prev=True)
                            if out_slot < valid_k and out_slot < topk:
                                page_id = pos // page_size
                                offset = pos - page_id * page_size
                                out_page_indices[batch_id, out_slot] = page_tables[batch_id, page_id] * page_size + offset
                                out_raw_indices[batch_id, out_slot] = pos

        return topk_transform_v2_large_candidate_finalize_kernel

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang))
    def topk_transform_v2_large_candidate_finalize_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        desired_digits: T.Tensor[(batch_size, 4), T.int32],
        counters: T.Tensor[(batch_size, 3), T.int32],
        greater_candidates: T.Tensor[(batch_size, topk), T.int32],
        equal_candidates: T.Tensor[(batch_size, candidate_capacity), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            valid_k = T.min(topk, seq_lens[batch_id])
            greater_total = T.min(counters[batch_id, 0], valid_k)
            equal_total = T.min(counters[batch_id, 1], candidate_capacity)
            counter = T.alloc_shared((1,), dtype=T.int32)
            if tx == 0:
                counter[0] = greater_total
            T.sync_threads()

            for slot_base in T.serial(0, topk, threads):
                slot = slot_base + tx
                if slot < greater_total:
                    raw_idx = greater_candidates[batch_id, slot]
                    if raw_idx >= 0:
                        page_id = raw_idx // page_size
                        offset = raw_idx - page_id * page_size
                        out_page_indices[batch_id, slot] = page_tables[batch_id, page_id] * page_size + offset

            for slot_base in T.serial(0, candidate_capacity, threads):
                slot = slot_base + tx
                if slot < equal_total:
                    pos = equal_candidates[batch_id, slot]
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    d0 = desired_digits[batch_id, 0]
                    d1 = desired_digits[batch_id, 1]
                    d2 = desired_digits[batch_id, 2]
                    d3 = desired_digits[batch_id, 3]
                    k0 = T.Cast("int32", (key >> 24) & 255)
                    k1 = T.Cast("int32", (key >> 16) & 255)
                    k2 = T.Cast("int32", (key >> 8) & 255)
                    k3 = T.Cast("int32", key & 255)
                    if k0 > d0 or (k0 == d0 and (k1 > d1 or (k1 == d1 and (k2 > d2 or (k2 == d2 and k3 >= d3))))):
                        out_slot = T.atomic_add(counter[0], 1, return_prev=True)
                        if out_slot < valid_k and out_slot < topk:
                            page_id = pos // page_size
                            offset = pos - page_id * page_size
                            out_page_indices[batch_id, out_slot] = page_tables[batch_id, page_id] * page_size + offset

    return topk_transform_v2_large_candidate_finalize_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_v2_large_candidate_select_kernel(
    topk: int,
    write_raw: bool,
    threads: int = 256,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    jit_name = _tilelang_topk_split_hist_jit_name(
        f"dsv4_topk_transform_512_v2_large_candidate_select_k{topk}_t{threads}"
    )

    if write_raw:
        @_tilelang_jit(tilelang, f"{jit_name}_raw", pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang))
        def topk_transform_v2_large_candidate_select_kernel(
            counters: T.Tensor[(batch_size, 3), T.int32],
            candidate_page_indices: T.Tensor[(batch_size, topk), T.int32],
            candidate_raw_indices: T.Tensor[(batch_size, topk), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                if counters[batch_id, 2] == 0:
                    for slot_base in T.serial(0, topk, threads):
                        slot = slot_base + tx
                        if slot < topk:
                            out_page_indices[batch_id, slot] = candidate_page_indices[batch_id, slot]
                            out_raw_indices[batch_id, slot] = candidate_raw_indices[batch_id, slot]

        return topk_transform_v2_large_candidate_select_kernel

    @_tilelang_jit(tilelang, jit_name, pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang))
    def topk_transform_v2_large_candidate_select_kernel(
        counters: T.Tensor[(batch_size, 3), T.int32],
        candidate_page_indices: T.Tensor[(batch_size, topk), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            if counters[batch_id, 2] == 0:
                for slot_base in T.serial(0, topk, threads):
                    slot = slot_base + tx
                    if slot < topk:
                        out_page_indices[batch_id, slot] = candidate_page_indices[batch_id, slot]

    return topk_transform_v2_large_candidate_select_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_split_collect_kernel(
    topk: int,
    max_seq_len: int,
    score_stride: int,
    page_size: int,
    write_raw: bool,
    candidate_capacity: int = 1024,
    radix: int = 1024,
    threads: int = 512,
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    jit_name = _tilelang_topk_split_hist_jit_name(
        f"dsv4_topk_transform_512_split_collect_k{topk}_s{max_seq_len}_cap{candidate_capacity}_t{threads}"
    )

    if write_raw:
        @_tilelang_jit(
            tilelang,
            f"{jit_name}_raw",
            pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
        )
        def topk_transform_split_collect_kernel(
            scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            threshold_meta: T.Tensor[(batch_size, 8), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                sub_threshold_bin = T.alloc_shared((1,), dtype=T.int32)
                remain_count = T.alloc_shared((1,), dtype=T.int32)
                counter = T.alloc_shared((1,), dtype=T.int32)
                threshold_count = T.alloc_shared((1,), dtype=T.int32)
                overflow = T.alloc_shared((1,), dtype=T.int32)
                thread_scores = T.alloc_shared((threads,), dtype=T.float32)
                thread_indices = T.alloc_shared((threads,), dtype=T.int32)
                thread_slots = T.alloc_shared((threads,), dtype=T.int32)
                candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
                threshold_candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
                seq_len = seq_lens[batch_id]

                if tx == 0:
                    threshold_bin[0] = threshold_meta[batch_id, 0]
                    sub_threshold_bin[0] = threshold_meta[batch_id, 3]
                    remain_count[0] = threshold_meta[batch_id, 5]
                    counter[0] = 0
                    threshold_count[0] = 0
                    overflow[0] = threshold_meta[batch_id, 6]
                T.sync_threads()

                for pos_base in T.serial(0, max_seq_len, threads):
                    pos = pos_base + tx
                    if pos < seq_len:
                        bits = T.reinterpret("uint32", scores[batch_id, pos])
                        key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                        bin_id = T.Cast("int32", key >> 22)
                        sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                        if bin_id > threshold_bin[0] or (bin_id == threshold_bin[0] and sub_bin_id > sub_threshold_bin[0]):
                            cand_slot = T.atomic_add(counter[0], 1, return_prev=True)
                            if cand_slot >= 0 and cand_slot < candidate_capacity:
                                candidates[cand_slot] = pos
                            else:
                                overflow[0] = 1
                        elif bin_id == threshold_bin[0] and sub_bin_id == sub_threshold_bin[0]:
                            threshold_slot = T.atomic_add(threshold_count[0], 1, return_prev=True)
                            if threshold_slot >= 0 and threshold_slot < candidate_capacity:
                                threshold_candidates[threshold_slot] = pos
                            else:
                                overflow[0] = 1
                T.sync_threads()

                for kth in T.serial(0, topk):
                    if kth < remain_count[0] and overflow[0] == 0:
                        local_best_score = T.alloc_local((1,), dtype=T.float32)
                        local_best_idx = T.alloc_local((1,), dtype=T.int32)
                        local_best_slot = T.alloc_local((1,), dtype=T.int32)
                        local_best_score[0] = -3.4028234663852886e38
                        local_best_idx[0] = -1
                        local_best_slot[0] = -1
                        for slot_base in T.serial(0, candidate_capacity, threads):
                            slot = slot_base + tx
                            if slot < threshold_count[0]:
                                pos = threshold_candidates[slot]
                                if pos >= 0:
                                    score = scores[batch_id, pos]
                                    if score > local_best_score[0] or (
                                        score == local_best_score[0]
                                        and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                    ):
                                        local_best_score[0] = score
                                        local_best_idx[0] = pos
                                        local_best_slot[0] = slot
                        thread_scores[tx] = local_best_score[0]
                        thread_indices[tx] = local_best_idx[0]
                        thread_slots[tx] = local_best_slot[0]
                        T.sync_threads()
                        if tx == 0:
                            best_score = T.alloc_local((1,), dtype=T.float32)
                            best_idx = T.alloc_local((1,), dtype=T.int32)
                            best_slot = T.alloc_local((1,), dtype=T.int32)
                            best_score[0] = thread_scores[0]
                            best_idx[0] = thread_indices[0]
                            best_slot[0] = thread_slots[0]
                            for i in T.serial(1, threads):
                                other_score = thread_scores[i]
                                other_idx = thread_indices[i]
                                other_slot = thread_slots[i]
                                if other_idx >= 0 and (
                                    other_score > best_score[0]
                                    or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                                ):
                                    best_score[0] = other_score
                                    best_idx[0] = other_idx
                                    best_slot[0] = other_slot
                            out_slot = counter[0] + kth
                            if out_slot >= 0 and out_slot < candidate_capacity:
                                candidates[out_slot] = best_idx[0]
                            else:
                                overflow[0] = 1
                            if best_slot[0] >= 0 and best_slot[0] < candidate_capacity:
                                threshold_candidates[best_slot[0]] = -1
                        T.sync_threads()

                for topk_base in T.serial(0, topk, threads):
                    topk_id = topk_base + tx
                    if topk_id < topk:
                        raw_idx = T.alloc_local((1,), dtype=T.int32)
                        raw_idx[0] = -1
                        if overflow[0] == 0 and topk_id < counter[0] + remain_count[0]:
                            raw_idx[0] = candidates[topk_id]
                        out_raw_indices[batch_id, topk_id] = raw_idx[0]
                        if raw_idx[0] >= 0:
                            page_id = raw_idx[0] // page_size
                            offset = raw_idx[0] - page_id * page_size
                            out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, topk_id] = -1
                if tx == 0:
                    threshold_meta[batch_id, 6] = overflow[0]

        return topk_transform_split_collect_kernel

    @_tilelang_jit(
        tilelang,
        jit_name,
        pass_configs=_tilelang_topk_split_hist_pass_configs(tilelang),
    )
    def topk_transform_split_collect_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        threshold_meta: T.Tensor[(batch_size, 8), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            sub_threshold_bin = T.alloc_shared((1,), dtype=T.int32)
            remain_count = T.alloc_shared((1,), dtype=T.int32)
            counter = T.alloc_shared((1,), dtype=T.int32)
            threshold_count = T.alloc_shared((1,), dtype=T.int32)
            overflow = T.alloc_shared((1,), dtype=T.int32)
            thread_scores = T.alloc_shared((threads,), dtype=T.float32)
            thread_indices = T.alloc_shared((threads,), dtype=T.int32)
            thread_slots = T.alloc_shared((threads,), dtype=T.int32)
            candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
            threshold_candidates = T.alloc_shared((candidate_capacity,), dtype=T.int32)
            seq_len = seq_lens[batch_id]

            if tx == 0:
                threshold_bin[0] = threshold_meta[batch_id, 0]
                sub_threshold_bin[0] = threshold_meta[batch_id, 3]
                remain_count[0] = threshold_meta[batch_id, 5]
                counter[0] = 0
                threshold_count[0] = 0
                overflow[0] = threshold_meta[batch_id, 6]
            T.sync_threads()

            for pos_base in T.serial(0, max_seq_len, threads):
                pos = pos_base + tx
                if pos < seq_len:
                    bits = T.reinterpret("uint32", scores[batch_id, pos])
                    key = T.if_then_else((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
                    bin_id = T.Cast("int32", key >> 22)
                    sub_bin_id = T.Cast("int32", (key >> 12) & 1023)
                    if bin_id > threshold_bin[0] or (bin_id == threshold_bin[0] and sub_bin_id > sub_threshold_bin[0]):
                        cand_slot = T.atomic_add(counter[0], 1, return_prev=True)
                        if cand_slot >= 0 and cand_slot < candidate_capacity:
                            candidates[cand_slot] = pos
                        else:
                            overflow[0] = 1
                    elif bin_id == threshold_bin[0] and sub_bin_id == sub_threshold_bin[0]:
                        threshold_slot = T.atomic_add(threshold_count[0], 1, return_prev=True)
                        if threshold_slot >= 0 and threshold_slot < candidate_capacity:
                            threshold_candidates[threshold_slot] = pos
                        else:
                            overflow[0] = 1
            T.sync_threads()

            for kth in T.serial(0, topk):
                if kth < remain_count[0] and overflow[0] == 0:
                    local_best_score = T.alloc_local((1,), dtype=T.float32)
                    local_best_idx = T.alloc_local((1,), dtype=T.int32)
                    local_best_slot = T.alloc_local((1,), dtype=T.int32)
                    local_best_score[0] = -3.4028234663852886e38
                    local_best_idx[0] = -1
                    local_best_slot[0] = -1
                    for slot_base in T.serial(0, candidate_capacity, threads):
                        slot = slot_base + tx
                        if slot < threshold_count[0]:
                            pos = threshold_candidates[slot]
                            if pos >= 0:
                                score = scores[batch_id, pos]
                                if score > local_best_score[0] or (
                                    score == local_best_score[0]
                                    and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                                ):
                                    local_best_score[0] = score
                                    local_best_idx[0] = pos
                                    local_best_slot[0] = slot
                    thread_scores[tx] = local_best_score[0]
                    thread_indices[tx] = local_best_idx[0]
                    thread_slots[tx] = local_best_slot[0]
                    T.sync_threads()
                    if tx == 0:
                        best_score = T.alloc_local((1,), dtype=T.float32)
                        best_idx = T.alloc_local((1,), dtype=T.int32)
                        best_slot = T.alloc_local((1,), dtype=T.int32)
                        best_score[0] = thread_scores[0]
                        best_idx[0] = thread_indices[0]
                        best_slot[0] = thread_slots[0]
                        for i in T.serial(1, threads):
                            other_score = thread_scores[i]
                            other_idx = thread_indices[i]
                            other_slot = thread_slots[i]
                            if other_idx >= 0 and (
                                other_score > best_score[0]
                                or (other_score == best_score[0] and (best_idx[0] < 0 or other_idx < best_idx[0]))
                            ):
                                best_score[0] = other_score
                                best_idx[0] = other_idx
                                best_slot[0] = other_slot
                        out_slot = counter[0] + kth
                        if out_slot >= 0 and out_slot < candidate_capacity:
                            candidates[out_slot] = best_idx[0]
                        else:
                            overflow[0] = 1
                        if best_slot[0] >= 0 and best_slot[0] < candidate_capacity:
                            threshold_candidates[best_slot[0]] = -1
                    T.sync_threads()

            for topk_base in T.serial(0, topk, threads):
                topk_id = topk_base + tx
                if topk_id < topk:
                    raw_idx = T.alloc_local((1,), dtype=T.int32)
                    raw_idx[0] = -1
                    if overflow[0] == 0 and topk_id < counter[0] + remain_count[0]:
                        raw_idx[0] = candidates[topk_id]
                    if raw_idx[0] >= 0:
                        page_id = raw_idx[0] // page_size
                        offset = raw_idx[0] - page_id * page_size
                        out_page_indices[batch_id, topk_id] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, topk_id] = -1
            if tx == 0:
                threshold_meta[batch_id, 6] = overflow[0]

    return topk_transform_split_collect_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_two_phase_chunk_kernel(
    topk: int, max_seq_len: int, score_stride: int, chunk_size: int = 128, threads: int = 128
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_chunks = T.dynamic("num_chunks")
    num_warps = threads // 32

    @_tilelang_jit(tilelang, "dsv4_topk_transform_512_two_phase_chunk")
    def topk_transform_chunk_kernel(
        scores: T.StridedTensor[(batch_size, max_seq_len), (score_stride, 1), T.float32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        candidate_scores: T.Tensor[(batch_size, num_chunks, topk), T.float32],
        candidate_indices: T.Tensor[(batch_size, num_chunks, topk), T.int32],
    ):
        with T.Kernel(batch_size, num_chunks, threads=threads) as (batch_id, chunk_id):
            tx = T.get_thread_binding()
            warp_id = tx // 32
            lane_id = tx % 32
            warp_scores = T.alloc_shared((num_warps,), dtype=T.float32)
            warp_indices = T.alloc_shared((num_warps,), dtype=T.int32)
            chunk_start = chunk_id * chunk_size
            seq_len = seq_lens[batch_id]

            for kth in T.serial(0, topk):
                local_best_score = T.alloc_local((1,), dtype=T.float32)
                local_best_idx = T.alloc_local((1,), dtype=T.int32)
                local_best_score[0] = -3.4028234663852886e38
                local_best_idx[0] = -1

                for off_base in T.serial(0, chunk_size, threads):
                    off = off_base + tx
                    pos = chunk_start + off
                    if off < chunk_size and pos < seq_len and pos < max_seq_len:
                        used = T.alloc_local((1,), dtype=T.int32)
                        used[0] = 0
                        for prev in T.serial(0, topk):
                            if prev < kth and candidate_indices[batch_id, chunk_id, prev] == pos:
                                used[0] = 1
                        if used[0] == 0:
                            score = scores[batch_id, pos]
                            if score > local_best_score[0] or (
                                score == local_best_score[0]
                                and (local_best_idx[0] < 0 or pos < local_best_idx[0])
                            ):
                                local_best_score[0] = score
                                local_best_idx[0] = pos

                for i in T.unroll(5):
                    other_score = T.shfl_xor(local_best_score[0], 1 << i)
                    other_idx = T.shfl_xor(local_best_idx[0], 1 << i)
                    if other_idx >= 0 and (
                        other_score > local_best_score[0]
                        or (other_score == local_best_score[0] and (local_best_idx[0] < 0 or other_idx < local_best_idx[0]))
                    ):
                        local_best_score[0] = other_score
                        local_best_idx[0] = other_idx

                if lane_id == 0:
                    warp_scores[warp_id] = local_best_score[0]
                    warp_indices[warp_id] = local_best_idx[0]
                T.sync_threads()

                if tx == 0:
                    for i in T.serial(1, num_warps):
                        other_score = warp_scores[i]
                        other_idx = warp_indices[i]
                        if other_idx >= 0 and (
                            other_score > warp_scores[0]
                            or (other_score == warp_scores[0] and (warp_indices[0] < 0 or other_idx < warp_indices[0]))
                        ):
                            warp_scores[0] = other_score
                            warp_indices[0] = other_idx
                    candidate_scores[batch_id, chunk_id, kth] = warp_scores[0]
                    candidate_indices[batch_id, chunk_id, kth] = warp_indices[0]
                T.sync_threads()

    return topk_transform_chunk_kernel

@lru_cache(maxsize=None)
def _tilelang_topk_transform_512_two_phase_merge_kernel(
    topk: int, num_chunks_static: int, page_size: int, write_raw: bool, threads: int = 128
):
    import tilelang
    import tilelang.language as T

    batch_size = T.dynamic("batch_size")
    num_pages = T.dynamic("num_pages")
    num_candidates = num_chunks_static * topk
    num_warps = threads // 32

    if write_raw:
        @_tilelang_jit(tilelang, "dsv4_topk_transform_512_two_phase_merge_raw")
        def topk_transform_merge_kernel(
            candidate_scores: T.Tensor[(batch_size, num_chunks_static, topk), T.float32],
            candidate_indices: T.Tensor[(batch_size, num_chunks_static, topk), T.int32],
            seq_lens: T.Tensor[(batch_size,), T.int32],
            page_tables: T.Tensor[(batch_size, num_pages), T.int32],
            out_page_indices: T.Tensor[(batch_size, topk), T.int32],
            out_raw_indices: T.Tensor[(batch_size, topk), T.int32],
        ):
            with T.Kernel(batch_size, threads=threads) as batch_id:
                tx = T.get_thread_binding()
                warp_id = tx // 32
                lane_id = tx % 32
                selected_indices = T.alloc_shared((topk,), dtype=T.int32)
                warp_scores = T.alloc_shared((num_warps,), dtype=T.float32)
                warp_indices = T.alloc_shared((num_warps,), dtype=T.int32)

                for kth in T.serial(0, topk):
                    local_best_score = T.alloc_local((1,), dtype=T.float32)
                    local_best_idx = T.alloc_local((1,), dtype=T.int32)
                    local_best_score[0] = -3.4028234663852886e38
                    local_best_idx[0] = -1

                    if kth < seq_lens[batch_id]:
                        for cand_base in T.serial(0, num_candidates, threads):
                            cand = cand_base + tx
                            if cand < num_candidates:
                                chunk_id = cand // topk
                                topk_id = cand - chunk_id * topk
                                raw_idx = candidate_indices[batch_id, chunk_id, topk_id]
                                if raw_idx >= 0:
                                    used = T.alloc_local((1,), dtype=T.int32)
                                    used[0] = 0
                                    for prev in T.serial(0, topk):
                                        if prev < kth and selected_indices[prev] == raw_idx:
                                            used[0] = 1
                                    if used[0] == 0:
                                        score = candidate_scores[batch_id, chunk_id, topk_id]
                                        if score > local_best_score[0] or (
                                            score == local_best_score[0]
                                            and (local_best_idx[0] < 0 or raw_idx < local_best_idx[0])
                                        ):
                                            local_best_score[0] = score
                                            local_best_idx[0] = raw_idx

                    for i in T.unroll(5):
                        other_score = T.shfl_xor(local_best_score[0], 1 << i)
                        other_idx = T.shfl_xor(local_best_idx[0], 1 << i)
                        if other_idx >= 0 and (
                            other_score > local_best_score[0]
                            or (other_score == local_best_score[0] and (local_best_idx[0] < 0 or other_idx < local_best_idx[0]))
                        ):
                            local_best_score[0] = other_score
                            local_best_idx[0] = other_idx

                    if lane_id == 0:
                        warp_scores[warp_id] = local_best_score[0]
                        warp_indices[warp_id] = local_best_idx[0]
                    T.sync_threads()

                    if tx == 0:
                        for i in T.serial(1, num_warps):
                            other_score = warp_scores[i]
                            other_idx = warp_indices[i]
                            if other_idx >= 0 and (
                                other_score > warp_scores[0]
                                or (other_score == warp_scores[0] and (warp_indices[0] < 0 or other_idx < warp_indices[0]))
                            ):
                                warp_scores[0] = other_score
                                warp_indices[0] = other_idx
                        selected_indices[kth] = warp_indices[0]
                        out_raw_indices[batch_id, kth] = warp_indices[0]
                        if warp_indices[0] >= 0:
                            page_id = warp_indices[0] // page_size
                            offset = warp_indices[0] - page_id * page_size
                            out_page_indices[batch_id, kth] = page_tables[batch_id, page_id] * page_size + offset
                        else:
                            out_page_indices[batch_id, kth] = -1
                    T.sync_threads()

        return topk_transform_merge_kernel

    @_tilelang_jit(tilelang, "dsv4_topk_transform_512_two_phase_merge")
    def topk_transform_merge_kernel(
        candidate_scores: T.Tensor[(batch_size, num_chunks_static, topk), T.float32],
        candidate_indices: T.Tensor[(batch_size, num_chunks_static, topk), T.int32],
        seq_lens: T.Tensor[(batch_size,), T.int32],
        page_tables: T.Tensor[(batch_size, num_pages), T.int32],
        out_page_indices: T.Tensor[(batch_size, topk), T.int32],
    ):
        with T.Kernel(batch_size, threads=threads) as batch_id:
            tx = T.get_thread_binding()
            warp_id = tx // 32
            lane_id = tx % 32
            selected_indices = T.alloc_shared((topk,), dtype=T.int32)
            warp_scores = T.alloc_shared((num_warps,), dtype=T.float32)
            warp_indices = T.alloc_shared((num_warps,), dtype=T.int32)

            for kth in T.serial(0, topk):
                local_best_score = T.alloc_local((1,), dtype=T.float32)
                local_best_idx = T.alloc_local((1,), dtype=T.int32)
                local_best_score[0] = -3.4028234663852886e38
                local_best_idx[0] = -1

                if kth < seq_lens[batch_id]:
                    for cand_base in T.serial(0, num_candidates, threads):
                        cand = cand_base + tx
                        if cand < num_candidates:
                            chunk_id = cand // topk
                            topk_id = cand - chunk_id * topk
                            raw_idx = candidate_indices[batch_id, chunk_id, topk_id]
                            if raw_idx >= 0:
                                used = T.alloc_local((1,), dtype=T.int32)
                                used[0] = 0
                                for prev in T.serial(0, topk):
                                    if prev < kth and selected_indices[prev] == raw_idx:
                                        used[0] = 1
                                if used[0] == 0:
                                    score = candidate_scores[batch_id, chunk_id, topk_id]
                                    if score > local_best_score[0] or (
                                        score == local_best_score[0]
                                        and (local_best_idx[0] < 0 or raw_idx < local_best_idx[0])
                                        ):
                                            local_best_score[0] = score
                                            local_best_idx[0] = raw_idx

                for i in T.unroll(5):
                    other_score = T.shfl_xor(local_best_score[0], 1 << i)
                    other_idx = T.shfl_xor(local_best_idx[0], 1 << i)
                    if other_idx >= 0 and (
                        other_score > local_best_score[0]
                        or (other_score == local_best_score[0] and (local_best_idx[0] < 0 or other_idx < local_best_idx[0]))
                    ):
                        local_best_score[0] = other_score
                        local_best_idx[0] = other_idx

                if lane_id == 0:
                    warp_scores[warp_id] = local_best_score[0]
                    warp_indices[warp_id] = local_best_idx[0]
                T.sync_threads()

                if tx == 0:
                    for i in T.serial(1, num_warps):
                        other_score = warp_scores[i]
                        other_idx = warp_indices[i]
                        if other_idx >= 0 and (
                            other_score > warp_scores[0]
                            or (other_score == warp_scores[0] and (warp_indices[0] < 0 or other_idx < warp_indices[0]))
                        ):
                            warp_scores[0] = other_score
                            warp_indices[0] = other_idx
                    selected_indices[kth] = warp_indices[0]
                    if warp_indices[0] >= 0:
                        page_id = warp_indices[0] // page_size
                        offset = warp_indices[0] - page_id * page_size
                        out_page_indices[batch_id, kth] = page_tables[batch_id, page_id] * page_size + offset
                    else:
                        out_page_indices[batch_id, kth] = -1
                T.sync_threads()

    return topk_transform_merge_kernel

__all__ = [
    'SELECT_TOPK_BITSET_WORDS',
    '_tilelang_topk_transform_512_sequential_kernel',
    '_tilelang_topk_transform_512_small_n_kernel',
    '_tilelang_topk_transform_512_select_kernel',
    '_tilelang_topk_transform_512_streaming_refine_kernel',
    '_tilelang_topk_transform_512_mate_compat_kernel',
    '_tilelang_topk_transform_512_nv_v2_aligned_kernel',
    '_tilelang_topk_transform_512_nv_v2_cache2stage_stage1_kernel',
    '_tilelang_topk_transform_512_nv_v2_cache2stage_stage2_kernel',
    '_tilelang_topk_transform_512_select_pc_kernel',
    '_tilelang_topk_transform_512_split_radix_count_kernel',
    '_tilelang_topk_transform_512_split_radix_threshold_kernel',
    '_tilelang_topk_transform_512_split_radix_gather_count_kernel',
    '_tilelang_topk_transform_512_split_radix_prefix_kernel',
    '_tilelang_topk_transform_512_split_radix_gather_write_kernel',
    '_tilelang_topk_transform_512_v2_large_candidate_init_kernel',
    '_tilelang_topk_transform_512_v2_large_candidate_gather_kernel',
    '_tilelang_topk_transform_512_v2_large_candidate_count_kernel',
    '_tilelang_topk_transform_512_v2_large_candidate_threshold_kernel',
    '_tilelang_topk_transform_512_v2_large_candidate_finalize_kernel',
    '_tilelang_topk_transform_512_v2_large_candidate_select_kernel',
    '_tilelang_topk_transform_512_v2_large_direct_init_kernel',
    '_tilelang_topk_transform_512_v2_large_direct_scatter_kernel',
    '_tilelang_topk_transform_512_v2_large_direct_finalize_kernel',
    '_tilelang_topk_transform_512_split_histogram_kernel',
    '_tilelang_topk_transform_512_split_threshold_kernel',
    '_tilelang_topk_transform_512_split_sub_histogram_kernel',
    '_tilelang_topk_transform_512_split_sub_threshold_kernel',
    '_tilelang_topk_transform_512_split_collect_kernel',
    '_tilelang_topk_transform_512_two_phase_chunk_kernel',
    '_tilelang_topk_transform_512_two_phase_merge_kernel',
]
