# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""CANN Torch LightningIndexerV2 adapter for Qwen3.8 QSA."""

from __future__ import annotations

from typing import Protocol

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.models.qwen4_exp.capabilities import use_qsa_hotpath
from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

_HEAD_DIM = 128
_LI_CU_Q_CACHE: dict[tuple[int, torch.dtype, int], torch.Tensor] = {}
_G8_COMPACT_WIDTH: dict[tuple[int, int], int] = {}
_G8_PREBUILT_UNION: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


@triton.jit
def _store_qsa_kv_2d_kernel(
    k_ptr,
    v_ptr,
    kc_ptr,
    vc_ptr,
    slots_ptr,
    rows,
    num_blocks,
    s_kr,
    s_vr,
    s_kcb,
    s_kct,
    s_vcb,
    s_vct,
    PAGE_SIZE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    d = tl.arange(0, BLOCK_D)
    rm = r < rows
    dm = d < KV_WIDTH
    slot = tl.load(slots_ptr + r, mask=rm, other=-1).to(tl.int64)
    cap = num_blocks * PAGE_SIZE
    valid = rm & (slot >= 0) & (slot < cap)
    safe_slot = tl.minimum(tl.maximum(slot, 0), cap - 1)
    blk = safe_slot // PAGE_SIZE
    tok = safe_slot % PAGE_SIZE
    m = valid[:, None] & dm[None, :]
    kv = tl.load(k_ptr + r[:, None] * s_kr + d[None, :], mask=m, other=0)
    tl.store(kc_ptr + blk[:, None] * s_kcb + tok[:, None] * s_kct + d[None, :], kv, mask=m)
    vv = tl.load(v_ptr + r[:, None] * s_vr + d[None, :], mask=m, other=0)
    tl.store(vc_ptr + blk[:, None] * s_vcb + tok[:, None] * s_vct + d[None, :], vv, mask=m)


@triton.jit
def _g8_sorted_union_2d_kernel(
    g8_sorted_ptr,
    logical_pos_ptr,
    u_idx_ptr,
    u_cnt_ptr,
    u_ext_ptr,
    num_groups,
    s_g8_r,
    SEL_TOPK: tl.constexpr,
    OUT_W: tl.constexpr,
    BLOCK_G: tl.constexpr,
    PAD_C: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    g = pid * BLOCK_G + tl.arange(0, BLOCK_G)
    gm = g < num_groups
    pos0 = tl.load(logical_pos_ptr + g * 8, mask=gm, other=0).to(tl.int32)
    b0 = pos0 // 4
    b1 = b0 + 1

    c = tl.arange(0, PAD_C)
    cm_in = gm[:, None] & (c[None, :] < SEL_TOPK)
    raw = tl.load(g8_sorted_ptr + g[:, None] * s_g8_r + c[None, :], mask=cm_in, other=536870912)
    is_lt = (c[None, :] < SEL_TOPK) & (raw >= 0) & (raw < b0[:, None])
    has_b0 = tl.sum(((c[None, :] < SEL_TOPK) & (raw == b0[:, None])).to(tl.int32), axis=1) > 0
    has_b1 = tl.sum(((c[None, :] < SEL_TOPK) & (raw == b1[:, None])).to(tl.int32), axis=1) > 0
    n_lt = tl.sum(is_lt.to(tl.int32), axis=1)
    cnt = n_lt + 2
    tl.store(u_cnt_ptr + g, cnt, mask=gm)

    is_c_lt = c[None, :] < n_lt[:, None]
    is_c_b0 = c[None, :] == n_lt[:, None]
    is_c_b1 = c[None, :] == (n_lt[:, None] + 1)
    out_blk = tl.where(is_c_lt, raw, tl.where(is_c_b0, b0[:, None], tl.where(is_c_b1, b1[:, None], -1)))
    cm_out = gm[:, None] & (c[None, :] < OUT_W)
    tl.store(u_idx_ptr + g[:, None] * OUT_W + c[None, :], out_blk, mask=cm_out)

    m0 = tl.where(
        is_c_lt,
        255,
        tl.where(is_c_b0, tl.where(has_b0[:, None], 255, 7), tl.where(is_c_b1, tl.where(has_b1[:, None], 240, 112), 0)),
    )
    m1 = tl.where(
        is_c_lt,
        255,
        tl.where(is_c_b0, tl.where(has_b0[:, None], 254, 6), tl.where(is_c_b1, tl.where(has_b1[:, None], 224, 96), 0)),
    )
    m2 = tl.where(
        is_c_lt,
        255,
        tl.where(is_c_b0, tl.where(has_b0[:, None], 252, 4), tl.where(is_c_b1, tl.where(has_b1[:, None], 192, 64), 0)),
    )
    m3 = tl.where(
        is_c_lt,
        255,
        tl.where(is_c_b0, tl.where(has_b0[:, None], 248, 0), tl.where(is_c_b1, tl.where(has_b1[:, None], 128, 0), 0)),
    )
    ebase = u_ext_ptr + g[:, None] * (OUT_W * 4) + c[None, :] * 4
    tl.store(ebase + 0, m0, mask=cm_out)
    tl.store(ebase + 1, m1, mask=cm_out)
    tl.store(ebase + 2, m2, mask=cm_out)
    tl.store(ebase + 3, m3, mask=cm_out)


def qsa_store_kv_rows_2d(
    k_rows: torch.Tensor,
    v_rows: torch.Tensor,
    main_key_cache: torch.Tensor,
    main_value_cache: torch.Tensor,
    slots: torch.Tensor,
    rows: int,
) -> bool:
    """Store [rows, kv_width] K and V into paged caches via the 2D Triton kernel."""
    if (
        k_rows.ndim != 2
        or v_rows.shape != k_rows.shape
        or k_rows.shape[0] < rows
        or slots.shape[0] < rows
        or main_key_cache.ndim != 4
        or main_value_cache.shape != main_key_cache.shape
        or main_key_cache.shape[2] != 1
        or k_rows.shape[1] != main_key_cache.shape[3]
        or k_rows.stride(1) != 1
        or v_rows.stride(1) != 1
        or main_key_cache.stride(3) != 1
        or main_value_cache.stride(3) != 1
        or k_rows.dtype != main_key_cache.dtype
        or v_rows.dtype != main_value_cache.dtype
    ):
        return False
    kv_width = k_rows.shape[1]
    block_d = triton.next_power_of_2(kv_width)
    block_r = 8 if block_d >= 512 else 16
    _store_qsa_kv_2d_kernel[(triton.cdiv(rows, block_r),)](
        k_rows,
        v_rows,
        main_key_cache,
        main_value_cache,
        slots,
        rows,
        main_key_cache.shape[0],
        k_rows.stride(0),
        v_rows.stride(0),
        main_key_cache.stride(0),
        main_key_cache.stride(1),
        main_value_cache.stride(0),
        main_value_cache.stride(1),
        PAGE_SIZE=main_key_cache.shape[1],
        BLOCK_R=block_r,
        KV_WIDTH=kv_width,
        BLOCK_D=block_d,
    )
    return True


def qsa_select_single_tail_lightning_v2(
    query_tail: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out_1: torch.Tensor,
    tail_row_idx: int,
) -> torch.Tensor:
    """Run exact single-token LightningIndexerV2 selection for the final row of a prefill chunk."""
    import cann_ops_transformer  # noqa: F401

    compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
    lengths = attn_metadata.seq_lens[:1]
    compressed_lengths = getattr(attn_metadata, "qsa_compressed_lengths", None)
    residual_lengths = getattr(attn_metadata, "qsa_residual_lengths", None)
    weights = getattr(attn_metadata, "qsa_score_weights", None)
    cu_seqlens_ref = getattr(attn_metadata, "qsa_cu_seqlens_q", None)
    cu_dtype = cu_seqlens_ref.dtype if cu_seqlens_ref is not None else attn_metadata.query_start_loc.dtype
    cu_key = (1, cu_dtype, query_tail.device.index or 0)
    cu_q_1 = _LI_CU_Q_CACHE.get(cu_key)
    if cu_q_1 is None:
        cu_q_1 = torch.tensor([0, 1], dtype=cu_dtype, device=query_tail.device)
        _LI_CU_Q_CACHE[cu_key] = cu_q_1
    if (
        compressed_lengths is None
        or residual_lengths is None
        or weights is None
        or weights.shape[1] < query_tail.shape[1]
    ):
        weights_1, _, compressed_1, residual_1 = prepare_qsa_lightning_v2_inputs(
            query_tail, lengths, cu_q_1, compress_ratio
        )
    else:
        compressed_1 = compressed_lengths[:1]
        residual_1 = residual_lengths[:1]
        weights_1 = weights[:1, : query_tail.shape[1]].contiguous()
    block_topk = token_topk // compress_ratio
    common = dict(
        cu_seqlens_q=cu_q_1,
        seqused_k=compressed_1,
        cmp_residual_k=residual_1,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    meta_1 = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
        query_tail.shape[1],
        1,
        _HEAD_DIM,
        block_topk,
        batch_size=1,
        **common,
    )
    groups_1, _ = torch.ops.cann_ops_transformer.lightning_indexer(
        query_tail,
        compressed_key_cache,
        weights_1,
        block_topk,
        block_table=attn_metadata.block_table[:1],
        metadata=meta_1,
        return_value=0,
        **common,
    )
    _G8_COMPACT_WIDTH.pop((out_1.data_ptr(), 1), None)
    _G8_PREBUILT_UNION.pop((out_1.data_ptr(), 1), None)
    packed_width = token_topk // compress_ratio + compress_ratio - 1
    pack_qsa_group_indices_npu(
        groups_1.squeeze(1),
        attn_metadata.logical_positions[tail_row_idx : tail_row_idx + 1],
        lengths,
        attn_metadata.token_to_req[tail_row_idx : tail_row_idx + 1],
        compress_ratio,
        token_topk,
        out_1[:1, :packed_width],
    )
    return out_1


class QSAIndexerMetadataProtocol(Protocol):
    """Metadata fields consumed by the Ascend sparse QSA implementation."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
    *,
    main_key: torch.Tensor | None = None,
    main_value: torch.Tensor | None = None,
    main_key_cache: torch.Tensor | None = None,
    main_value_cache: torch.Tensor | None = None,
    main_slot_mapping: torch.Tensor | None = None,
    main_source_row_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA groups with native request-batched LightningIndexerV2.

    Preserve the original request batch and page table.
    The QSA producer must provide packed, contiguous query suffixes: local row i
    of request r has logical position seq_lens[r] - query_len[r] + i. The upstream
    QSA builder establishes this relationship. Request boundaries start at zero
    and their final live boundary equals the number of live query rows. Positions
    and token_to_req must describe those same rows; arbitrary reordering is not
    supported. These are value-level preconditions, not host tensor reads here.

    Keep padded request capacity and derive the active ranges from device
    query boundaries. Clamp boundaries to the supplied query rows so padded
    requests have zero query length when the caller trims the query tensor.
    Generate the Liv2 schedule from the same boundaries used by the kernel.

    A3 uses a compact INT32 output buffer. Other profiles preserve the
    established wide layout and clear unused columns before packing. Later MTP
    steps continue to reuse the buffer without invoking selection.
    """
    # CANN checks even singleton-axis strides strictly. Cache views may have
    # an arbitrary stride on the size-one head axis; normalize metadata only,
    # preserving storage, storage offset and the physical stride between pages.
    compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
    # Request counts and packing buffers follow the QSA builder contract.
    # Leave operator input and tiling validation to the upstream implementation.
    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    hotpath = use_qsa_hotpath()
    packed_width = token_topk // compress_ratio + compress_ratio - 1
    output_width = packed_width if hotpath else token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    elif out.ndim != 2 or out.shape[0] < rows or out.shape[1] != output_width:
        raise ValueError("QSA selection output does not match the hardware buffer layout")
    if not hotpath:
        out.fill_(-1)
    if not rows:
        return out

    # Register CANN Torch operators lazily in the executing worker.
    import cann_ops_transformer  # noqa: F401

    # Metadata uses original-token lengths. Only request-sized arrays are
    # materialized; there is no token-wise length or page-table gather.
    lengths = attn_metadata.seq_lens[:requests]
    compressed_lengths = getattr(attn_metadata, "qsa_compressed_lengths", None)
    residual_lengths = getattr(attn_metadata, "qsa_residual_lengths", None)
    cu_seqlens_q = getattr(attn_metadata, "qsa_cu_seqlens_q", None)
    prepared_rows = int(getattr(attn_metadata, "qsa_num_live_tokens", attn_metadata.num_actual_tokens))
    weights = getattr(attn_metadata, "qsa_score_weights", None)
    if (
        compressed_lengths is None
        or residual_lengths is None
        or cu_seqlens_q is None
        or weights is None
        or rows != prepared_rows
        or weights.shape[1] < query.shape[1]
    ):
        weights, cu_seqlens_q, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(
            query, lengths, attn_metadata.query_start_loc, compress_ratio
        )
    else:
        compressed_lengths = compressed_lengths[:requests]
        residual_lengths = residual_lengths[:requests]
        cu_seqlens_q = cu_seqlens_q[: requests + 1]
        weights = weights[:rows, : query.shape[1]]
    common = dict(
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    block_topk = token_topk // compress_ratio
    max_seq_len = int(getattr(attn_metadata, "max_seq_len", 0))
    use_grouped_g8 = (
        not torch.compiler.is_compiling()
        and requests == 1
        and int(getattr(attn_metadata, "num_prefills", 0)) == 1
        and int(getattr(attn_metadata, "num_decodes", 0)) == 0
        and compress_ratio == 4
        and rows >= 512
        and rows % 8 == 0
        and rows == int(getattr(attn_metadata, "max_query_len", 0))
        and max_seq_len % 4 == 0
        and max_seq_len >= rows + token_topk
        and main_source_row_map is None
    )
    if use_grouped_g8:
        # Pool each 8-token GBSA union group (UNION_SIZE=8) into one query and
        # score against compressed keys at 1:1 compressed resolution (S_q=rows//4,
        # cmp_ratio=1). Odd rows (2g+1) align causally to compressed block
        # chunk_start//4 + 2g + 1; broadcast across the 8 union lanes and mask
        # out any block >= (pos + 1) // 4 so tail handling & causality stay exact.
        q_groups_8 = rows // 8
        q_groups_4 = rows // 4
        # Select center query (lane 4) of each 8-token union group instead of
        # averaging post-RoPE vectors, avoiding high-frequency RoPE phase cancellation.
        q_center_8 = query[4::8]
        q_for_li = (
            q_center_8.unsqueeze(1)
            .expand(q_groups_8, 2, query.shape[1], query.shape[2])
            .reshape(q_groups_4, query.shape[1], query.shape[2])
            .contiguous()
        )
        w_for_li = weights[:q_groups_4, : query.shape[1]].contiguous()
        cu_key = (q_groups_4, cu_seqlens_q.dtype, query.device.index or 0)
        cu_q_li = _LI_CU_Q_CACHE.get(cu_key)
        if cu_q_li is None:
            cu_q_li = torch.tensor([0, q_groups_4], dtype=cu_seqlens_q.dtype, device=query.device)
            _LI_CU_Q_CACHE[cu_key] = cu_q_li
        grouped_common = dict(
            cu_seqlens_q=cu_q_li,
            seqused_k=compressed_lengths,
            cmp_residual_k=None,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
        )
        sel_topk = min(block_topk, 127)
        grouped_meta = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
            query.shape[1],
            1,
            _HEAD_DIM,
            sel_topk,
            batch_size=1,
            **grouped_common,
        )
        groups_4, _ = torch.ops.cann_ops_transformer.lightning_indexer(
            q_for_li,
            compressed_key_cache,
            w_for_li,
            sel_topk,
            block_table=attn_metadata.block_table[:1],
            metadata=grouped_meta,
            return_value=0,
            **grouped_common,
        )
        g8 = groups_4.squeeze(1)[1::2]
        can_direct_union = (
            hotpath
            and sel_topk == 127
            and main_key is not None
            and main_value is not None
            and main_key_cache is not None
            and main_value_cache is not None
            and main_slot_mapping is not None
            and main_key_cache.ndim == 4
            and main_value_cache.shape == main_key_cache.shape
            and main_key_cache.shape[2] == 1
            and main_key_cache.stride(3) == 1
            and main_value_cache.stride(3) == 1
        )
        if can_direct_union:
            k_rows = main_key[:, 0] if main_key.ndim == 3 else main_key
            v_rows = main_value[:, 0] if main_value.ndim == 3 else main_value
            slots = main_slot_mapping.reshape(-1)
            if (
                k_rows.ndim == 2
                and v_rows.shape == k_rows.shape
                and k_rows.shape[0] >= rows
                and slots.shape[0] >= rows
                and k_rows.shape[1] == main_key_cache.shape[3]
                and k_rows.stride(1) == 1
                and v_rows.stride(1) == 1
                and k_rows.dtype == main_key_cache.dtype
                and v_rows.dtype == main_value_cache.dtype
            ):
                kv_width = k_rows.shape[1]
                block_d = triton.next_power_of_2(kv_width)
                block_r = 8 if block_d >= 512 else 16
                _store_qsa_kv_2d_kernel[(triton.cdiv(rows, block_r),)](
                    k_rows,
                    v_rows,
                    main_key_cache,
                    main_value_cache,
                    slots,
                    rows,
                    main_key_cache.shape[0],
                    k_rows.stride(0),
                    v_rows.stride(0),
                    main_key_cache.stride(0),
                    main_key_cache.stride(1),
                    main_value_cache.stride(0),
                    main_value_cache.stride(1),
                    PAGE_SIZE=main_key_cache.shape[1],
                    BLOCK_R=block_r,
                    KV_WIDTH=kv_width,
                    BLOCK_D=block_d,
                )
                g8_sorted = torch.where(g8 >= 0, g8, 536870912).sort(dim=-1).values
                out_w = sel_topk + 2
                u_idx = torch.empty((1, q_groups_8, out_w), dtype=torch.int32, device=query.device)
                u_cnt = torch.empty((1, q_groups_8), dtype=torch.int32, device=query.device)
                u_ext = torch.empty((1, q_groups_8, out_w * 4), dtype=torch.int32, device=query.device)
                _g8_sorted_union_2d_kernel[(triton.cdiv(q_groups_8, 16),)](
                    g8_sorted,
                    attn_metadata.logical_positions[:rows],
                    u_idx,
                    u_cnt,
                    u_ext,
                    q_groups_8,
                    g8_sorted.stride(0),
                    SEL_TOPK=sel_topk,
                    OUT_W=out_w,
                    BLOCK_G=16,
                    PAD_C=256,
                )
                _G8_COMPACT_WIDTH.pop((out.data_ptr(), rows), None)
                _G8_PREBUILT_UNION[(out.data_ptr(), rows)] = (u_idx, u_cnt, u_ext)
                return out
        _G8_PREBUILT_UNION.pop((out.data_ptr(), rows), None)
        g8_exp = (
            g8.unsqueeze(1)
            .expand(q_groups_8, 8, sel_topk)
            .reshape(rows, sel_topk)
        )
        max_complete_block = (attn_metadata.logical_positions[:rows] + 1).div(
            compress_ratio, rounding_mode="floor"
        ).to(g8.dtype)
        g8_masked = g8_exp.masked_fill(g8_exp >= max_complete_block.unsqueeze(1), -1)
        if sel_topk == block_topk:
            groups_2d = g8_masked.contiguous()
        else:
            groups_2d = torch.full((rows, block_topk), -1, dtype=g8.dtype, device=query.device)
            groups_2d[:, :sel_topk] = g8_masked
        if sel_topk <= 127:
            _G8_COMPACT_WIDTH[(out.data_ptr(), rows)] = 130
        elif sel_topk <= 255:
            _G8_COMPACT_WIDTH[(out.data_ptr(), rows)] = 258
    else:
        _G8_COMPACT_WIDTH.pop((out.data_ptr(), rows), None)
        _G8_PREBUILT_UNION.pop((out.data_ptr(), rows), None)
        # MRV2 prepares one schedule outside the layer loop. A caller that trims
        # the query further must regenerate it for the new boundary instead.
        metadata = getattr(attn_metadata, "qsa_lightning_v2_metadata", None)
        if metadata is None or rows != prepared_rows:
            metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                query.shape[1],
                1,
                _HEAD_DIM,
                block_topk,
                batch_size=requests,
                **common,
            )
        groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
            query,
            compressed_key_cache,
            weights,
            block_topk,
            block_table=attn_metadata.block_table[:requests],
            metadata=metadata,
            return_value=0,
            **common,
        )
        groups_2d = groups.squeeze(1)
    pack_args = (
        groups_2d,
        attn_metadata.logical_positions[:rows],
        lengths,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
    )
    if main_key is None or not hotpath:
        pack_qsa_group_indices_npu(*pack_args)
    else:
        pack_qsa_group_indices_npu(
            *pack_args,
            key=main_key,
            value=main_value,
            key_cache=main_key_cache,
            value_cache=main_value_cache,
            slot_mapping=main_slot_mapping,
            source_row_map=main_source_row_map,
        )
    return out
