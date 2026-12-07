# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill attention using the existing Ascend C8 sparse attention operator."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

C8_QUERY_DIM = 576
C8_ROPE_DIM = 64
MIN_FUSED_PREFILL_QUERIES = 128
WINDOW_QUERY_BATCH = 4096
INDEX_SCORE_QUERY_BATCH = 256


def prefill_window_indices(logical, offsets, window):
    """Build causal sliding-window rows with invalid entries at the end."""
    first = (logical - window + 1).clamp_min(0)
    candidates = first[:, None] + offsets
    return candidates.masked_fill_(candidates > logical[:, None], -1)


def apply_attention_sink(context, maximum, total, sink):
    """Extend the native softmax denominator with a zero-valued learned sink."""
    log_partition = maximum + total.log()
    retained_mass = (log_partition - sink).sigmoid()
    return (context.float() * retained_mass.unsqueeze(-1)).to(context.dtype)


@triton.jit
def _apply_live_mass(context, mass, logical, counts, result, HEADS: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    statistic = row * HEADS + head
    channels = statistic * DIM + tl.arange(0, DIM)
    active = (tl.load(logical + row) >= 0) & (tl.load(counts + row) > 0)
    value = tl.load(context + channels).to(tl.float32)
    retained_mass = tl.load(mass + statistic)
    tl.store(result + channels, tl.where(active, value * retained_mass, 0.0))


@triton.jit
def _apply_live_mass_fused(
    context,
    maximum,
    total,
    sink,
    logical,
    counts,
    result,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    HEAD_TILE: tl.constexpr,
):
    row = tl.program_id(0)
    heads = tl.program_id(1) * HEAD_TILE + tl.arange(0, HEAD_TILE)
    valid_heads = heads < HEADS
    statistic = row * HEADS + heads
    channels = statistic[:, None] * DIM + tl.arange(0, DIM)[None, :]
    active = (tl.load(logical + row) >= 0) & (tl.load(counts + row) > 0)
    value = tl.load(context + channels, valid_heads[:, None], 0).to(tl.float32)
    log_partition = tl.load(maximum + statistic, valid_heads, 0) + tl.log(tl.load(total + statistic, valid_heads, 1))
    difference = log_partition - tl.load(sink + heads, valid_heads, 0)
    retained_mass = 1.0 / (1.0 + tl.exp(-difference))
    tl.store(result + channels, tl.where(active, value * retained_mass[:, None], 0.0), valid_heads[:, None])


def apply_live_attention_sink(context, maximum, total, sink, logical, counts):
    """Apply the learned sink in FP32 and zero inactive rows in a single launch."""
    rows, heads, width = context.shape
    head_tile = 8 if heads >= 8 and heads % 8 == 0 else (4 if heads >= 4 and heads % 4 == 0 else 1)
    output = torch.empty_like(context, memory_format=torch.contiguous_format)
    _apply_live_mass_fused[(rows, triton.cdiv(heads, head_tile))](
        context.contiguous(),
        maximum.contiguous(),
        total.contiguous(),
        sink.contiguous(),
        logical.contiguous(),
        counts.contiguous(),
        output,
        heads,
        width,
        head_tile,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output


def attend_packed_c8(query, packed_kv, selected, sink, scale, *, decode_rows=None):
    """Use logical candidate rows in a contiguous request-local C8 view."""
    kv = packed_kv.view(1, -1, 1, C8_ROW_BYTES).view(torch.float8_e4m3fn)
    context, maximum, total = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
        query.contiguous().unsqueeze(0),
        kv,
        kv,
        selected.to(torch.int32).unsqueeze(0).unsqueeze(2).contiguous(),
        scale,
        key_quant_mode=2,
        value_quant_mode=2,
        layout_query="BSND",
        layout_kv="BSND",
        sparse_mode=0,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=SFA_QSFA_TILE_SIZE,
        rope_head_dim=C8_ROPE_DIM,
        return_softmax_lse=True,
    )
    if decode_rows is not None:
        logical, counts = decode_rows
        return apply_live_attention_sink(context[0], maximum[0, 0], total[0, 0], sink, logical, counts)
    return apply_attention_sink(context[0], maximum[0, 0], total[0, 0], sink)
