"""DeepSeek-V4 PD disaggregation helpers (mooncake, NSA CP + decode DP).

CP KV/state/aux sharding applies on prefill when ALL_CP + NSA CP + DSV4.
SWA state dst alignment uses request-relative global page ids on both
decode plain TP and decode DP+TP (same prefill script).

When no gate matches, every helper is a no-op (base PD behavior unchanged).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import numpy as np

from sglang.srt.disaggregation.utils import (
    DisaggregationMode,
    page_indices_to_cp_rank_page_indices,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.disaggregation.common.conn import CommonKVManager, PrefillServerInfo

logger = logging.getLogger(__name__)


def online_c128_pd_enabled() -> bool:
    return envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()


def _is_dsv4_kv_pool(kv_mgr: CommonKVManager) -> bool:
    return bool(getattr(kv_mgr.kv_args, "mla_compression_ratios", None))


def is_decode_dp_attention(kv_mgr: CommonKVManager) -> bool:
    return (
        kv_mgr.disaggregation_mode == DisaggregationMode.DECODE
        and kv_mgr.server_args.enable_dp_attention
    )


def _cp_transfer_active(kv_mgr: CommonKVManager) -> bool:
    """NSA CP prefill + ALL_CP: shard KV/state; aux only from CP0."""
    return (
        kv_mgr.disaggregation_mode == DisaggregationMode.PREFILL
        and kv_mgr.enable_all_cp_ranks_for_transfer
        and kv_mgr.attn_cp_size > 1
        and _is_dsv4_kv_pool(kv_mgr)
    )


def dsv4_prefill_use_swa_state_helper(kv_mgr: CommonKVManager) -> bool:
    """Build DSV4 SWA state indices on prefill (CP shard or online c128 window)."""
    if not _is_dsv4_kv_pool(kv_mgr):
        return False
    return _cp_transfer_active(kv_mgr) or online_c128_pd_enabled()


def dsv4_decode_send_state_global_pages(kv_mgr: CommonKVManager) -> bool:
    """Decode sends relative global pages for CP SWA state dst alignment."""
    return (
        kv_mgr.disaggregation_mode == DisaggregationMode.DECODE
        and kv_mgr.enable_all_cp_ranks_for_transfer
        and _is_dsv4_kv_pool(kv_mgr)
    )


def should_dsv4_cp_rank_send_aux(kv_mgr: CommonKVManager) -> bool:
    if not _cp_transfer_active(kv_mgr):
        return True
    return kv_mgr.attn_cp_rank == 0


def unique_swa_page_indices(
    window_swa_locs: Union[np.ndarray, List[int]], swa_page_size: int
) -> np.ndarray:
    swa_arr = np.asarray(window_swa_locs, dtype=np.int64)
    if swa_arr.size == 0:
        return np.asarray([], dtype=np.int32)
    return np.unique(swa_arr // swa_page_size).astype(np.int32)


def build_swa_state_index_pairs(
    window_full_locs: Union[np.ndarray, List[int]],
    window_swa_locs: Union[np.ndarray, List[int]],
    page_size: int,
    swa_page_size: int,
    first_page: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (request-relative global pages, SWA pool pages) for decode plain TP."""
    full_arr = np.asarray(window_full_locs, dtype=np.int64)
    swa_arr = np.asarray(window_swa_locs, dtype=np.int64)
    if full_arr.size == 0 or swa_arr.size == 0:
        return np.asarray([], dtype=np.int32), np.asarray([], dtype=np.int32)
    global_pages = full_arr // page_size
    swa_pages = swa_arr // swa_page_size
    pairs = np.unique(
        np.stack([global_pages, swa_pages], axis=1).astype(np.int64),
        axis=0,
    )
    order = np.argsort(pairs[:, 0])
    pairs = pairs[order]
    abs_global = pairs[:, 0].astype(np.int32)
    if first_page is not None:
        abs_global = (abs_global - int(first_page)).astype(np.int32)
    return abs_global, pairs[:, 1].astype(np.int32)


def prepare_prefill_swa_state_indices(
    kv_mgr: CommonKVManager,
    window_full_locs: Union[np.ndarray, List[int]],
    window_swa_locs: Union[np.ndarray, List[int]],
    page_size: int,
    swa_page_size: int,
    total_pages: int,
    first_page: int,
    transfer_first_page: Optional[int] = None,
) -> Tuple[Optional[List[int]], Optional[List[int]]]:
    """Returns (swa_state_indices, relative_global_pages for decode-TP align)."""
    swa_pages = unique_swa_page_indices(window_swa_locs, swa_page_size)
    if swa_pages.size == 0:
        return None, None
    if not _cp_transfer_active(kv_mgr):
        return swa_pages.tolist(), None

    full_arr = np.asarray(window_full_locs, dtype=np.int64)
    swa_arr = np.asarray(window_swa_locs, dtype=np.int64)
    global_pages = full_arr // page_size
    swa_page_per_token = swa_arr // swa_page_size
    pairs = np.unique(
        np.stack([global_pages, swa_page_per_token], axis=1).astype(np.int64),
        axis=0,
    )

    rank_global = page_indices_to_cp_rank_page_indices(
        page_indices=pairs[:, 0].astype(np.int32),
        total_pages=total_pages,
        cp_rank=kv_mgr.attn_cp_rank,
        cp_size=kv_mgr.attn_cp_size,
        first_page=transfer_first_page if transfer_first_page is not None else first_page,
    )
    if rank_global.size == 0:
        return None, None

    mask = np.isin(pairs[:, 0], rank_global)
    kept = pairs[mask]
    if kept.size == 0:
        return None, None
    swa_to_rel: dict[int, int] = {}
    for g, s in kept:
        g_i, s_i = int(g), int(s)
        rel = g_i - int(first_page)
        prev = swa_to_rel.get(s_i)
        if prev is None or rel > prev:
            swa_to_rel[s_i] = rel
    ordered = sorted(swa_to_rel.items(), key=lambda item: item[1])
    swa_list = [s for s, _ in ordered]
    rel_list = [r for _, r in ordered]
    return swa_list, rel_list


def align_dsv4_cp_state_dst_indices(
    kv_mgr: CommonKVManager,
    prefill_state_global_pages: Optional[List[int]],
    dst_state_indices: List[int],
    dst_state_global_pages: Optional[List[int]],
) -> List[int]:
    """Relative-page align — only used on decode plain TP (both sides send global pages)."""
    if not _cp_transfer_active(kv_mgr):
        return dst_state_indices
    if not prefill_state_global_pages or not dst_state_global_pages:
        return dst_state_indices
    if len(dst_state_global_pages) != len(dst_state_indices):
        logger.warning(
            "DSV4 CP state: dst global/state length mismatch (%s vs %s)",
            len(dst_state_global_pages),
            len(dst_state_indices),
        )
        return dst_state_indices[: len(prefill_state_global_pages)]
    dst_by_global = {
        int(g): int(d) for g, d in zip(dst_state_global_pages, dst_state_indices)
    }
    aligned = [
        dst_by_global[int(g)]
        for g in prefill_state_global_pages
        if int(g) in dst_by_global
    ]
    if len(aligned) != len(prefill_state_global_pages):
        logger.warning(
            "DSV4 CP state align on rank %s: expected %s got %s "
            "(prefill_rel=%s decode_rel=%s)",
            kv_mgr.attn_cp_rank,
            len(prefill_state_global_pages),
            len(aligned),
            prefill_state_global_pages,
            dst_state_global_pages,
        )
    return aligned


def maybe_clear_dsv4_cp_aux_index(
    kv_mgr: CommonKVManager, aux_index: Optional[int]
) -> Optional[int]:
    if not _cp_transfer_active(kv_mgr) or kv_mgr.attn_cp_rank == 0:
        return aux_index
    return None


def maybe_apply_dsv4_pd_rank_mapping(
    kv_mgr: CommonKVManager, info: PrefillServerInfo
) -> None:
    if kv_mgr.disaggregation_mode != DisaggregationMode.DECODE:
        return
    if not kv_mgr.is_mla_backend or not _is_dsv4_kv_pool(kv_mgr):
        return

    # Prefill NSA CP (attn_tp=1): framework ALL_CP path for both decode TP and DP+TP.
    if info.attn_cp_size > 1 and info.attn_tp_size == 1:
        if not kv_mgr.enable_all_cp_ranks_for_transfer:
            logger.warning_once(
                "DSV4 PD with NSA CP prefill requires "
                "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 on P and D."
            )
        return

    # Prefill plain TP8 + decode DP-attention (offline or online c128).
    if (
        is_decode_dp_attention(kv_mgr)
        and kv_mgr.attn_tp_size == 1
        and info.attn_tp_size > 1
        and info.attn_cp_size == 1
        and info.attn_tp_size == kv_mgr.attn_dp_size
    ):
        info.target_tp_rank = kv_mgr.attn_dp_rank
        info.target_tp_ranks = [kv_mgr.attn_dp_rank]
        info.required_dst_info_num = 1
        info.required_prefill_response_num = 1
