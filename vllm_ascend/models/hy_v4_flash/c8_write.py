# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.models.hy_v4_flash.reference import INDEX_DIM
from vllm.triton_utils import tl, triton

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

from .cache_pages import (
    INDEX_PAGE_BYTES,
    PAGE_BYTES,
    PAGE_TOKENS,
    POOL_START,
    RAW_START,
    TOKEN_BYTES,
    raw_rows_per_page,
)

_WORD_BYTES = torch.int32.itemsize
_LATENT_WORDS = 512 // _WORD_BYTES
_ROPE_END = (512 + 64 * torch.bfloat16.itemsize) // _WORD_BYTES
_C8_END = C8_ROW_BYTES // _WORD_BYTES
_INDEX_END = _C8_END + INDEX_DIM * torch.bfloat16.itemsize // _WORD_BYTES
_POSITIONS_END = _INDEX_END + 3 * torch.int64.itemsize // _WORD_BYTES
_DECODE_ROWS = 4
_PREFILL_ROWS = 16
_PREFILL_THRESHOLD = 256


@triton.jit(do_not_specialize=["tokens", "position_axis_stride"])
def _write_c8_rows(
    cache,
    slots,
    latent,
    rope,
    scales,
    keys,
    positions,
    tokens,
    position_axis_stride,
    POSITION_TOKEN_STRIDE: tl.constexpr,
    HAS_INDEXER: tl.constexpr,
    ROW_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    WORDS: tl.constexpr,
    LATENT_WORDS: tl.constexpr,
    ROPE_END: tl.constexpr,
    C8_END: tl.constexpr,
    INDEX_END: tl.constexpr,
    POSITIONS_END: tl.constexpr,
    RAW_ROWS: tl.constexpr,
    LAYOUT_PAGE_BYTES: tl.constexpr = PAGE_BYTES,
    LAYOUT_PAGE_TOKENS: tl.constexpr = PAGE_TOKENS,
    LAYOUT_POOL_START: tl.constexpr = POOL_START,
    LAYOUT_RAW_START: tl.constexpr = RAW_START,
    LAYOUT_TOKEN_BYTES: tl.constexpr = TOKEN_BYTES,
):
    token = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    slot = tl.load(slots + token, token < tokens, -1).to(tl.int64)
    valid = (token < tokens) & (slot >= 0)
    word = tl.arange(0, WORDS)
    row = token[:, None]
    live = valid[:, None]
    lane = word[None, :]

    raw_live = live
    if HAS_INDEXER and RAW_ROWS < LAYOUT_PAGE_TOKENS:
        # An unpadded run is ordered by token within its allocated page.
        # During prefill, only the last writer to a ring slot retains raw keys.
        later = tl.load(slots + token + RAW_ROWS, token + RAW_ROWS < tokens, -1).to(tl.int64)
        superseded = (later == slot + RAW_ROWS) & (slot % LAYOUT_PAGE_TOKENS < LAYOUT_PAGE_TOKENS - RAW_ROWS)
        raw_live = live & (~superseded[:, None])

    bits = tl.load(latent + row * LATENT_WORDS + lane, live & (lane < LATENT_WORDS), 0)
    bits |= tl.load(
        rope + row * (ROPE_END - LATENT_WORDS) + lane - LATENT_WORDS,
        live & (lane >= LATENT_WORDS) & (lane < ROPE_END),
        0,
    )
    bits |= tl.load(
        scales + row * (C8_END - ROPE_END) + lane - ROPE_END,
        live & (lane >= ROPE_END) & (lane < C8_END),
        0,
    )
    if HAS_INDEXER:
        bits |= tl.load(
            keys + row * (INDEX_END - C8_END) + lane - C8_END,
            raw_live & (lane >= C8_END) & (lane < INDEX_END),
            0,
        )
        position_lane = lane - INDEX_END
        bits |= tl.load(
            positions + row * POSITION_TOKEN_STRIDE + position_lane // 2 * position_axis_stride + position_lane % 2,
            raw_live & (lane >= INDEX_END) & (lane < POSITIONS_END),
            0,
        )
    if ROW_WIDTH == LAYOUT_PAGE_BYTES // 4:
        start = (slot // LAYOUT_PAGE_TOKENS * ROW_WIDTH)[:, None]
        token_in_page = (slot % LAYOUT_PAGE_TOKENS)[:, None]
        raw_words = POSITIONS_END - C8_END
        c8_address = token_in_page * C8_END + lane
        raw_address = LAYOUT_RAW_START // 4 + token_in_page % RAW_ROWS * raw_words + lane - C8_END
        if RAW_ROWS < LAYOUT_PAGE_TOKENS:
            address = tl.where(lane < C8_END, c8_address, raw_address)
            writable = live & (lane < C8_END)
            if HAS_INDEXER:
                writable |= raw_live & (lane >= C8_END) & (lane < POSITIONS_END)
        else:
            pool_words = LAYOUT_TOKEN_BYTES // 4 - POSITIONS_END
            pool_address = LAYOUT_POOL_START // 4 + token_in_page * pool_words + lane - POSITIONS_END
            address = tl.where(lane < C8_END, c8_address, tl.where(lane < POSITIONS_END, raw_address, pool_address))
            writable = live & (lane < LAYOUT_TOKEN_BYTES // 4)
        tl.store(cache + start + address, bits, writable)
    else:
        tl.store(cache + slot[:, None] * ROW_WIDTH + lane, bits, live & (lane < ROW_WIDTH))


def write_c8_rows(cache, slots, latent, rope, scales, keys=None, positions=None):
    """Pack the quantizer outputs and token metadata directly into unique cache slots."""
    tokens = slots.numel()
    cache_width = cache.shape[-1]
    native_page = cache_width in INDEX_PAGE_BYTES
    row_width = cache_width // _WORD_BYTES
    rows = _PREFILL_ROWS if tokens >= _PREFILL_THRESHOLD else _DECODE_ROWS
    has_indexer = keys is not None
    if has_indexer:
        assert positions is not None
        positions = positions.to(torch.int64)
        if positions.stride(-1) != 1:
            positions = positions.contiguous()
        token_stride = positions.stride(-1) * 2
        axis_stride = positions.stride(0) * 2 if positions.ndim == 2 else 0
        position_words = positions.view(torch.int32)
    else:
        token_stride = 0
        axis_stride = 0
        position_words = None
    _write_c8_rows[(triton.cdiv(tokens, rows),)](
        cache.view(torch.int32),
        slots.contiguous(),
        latent.view(torch.int32),
        rope.contiguous().view(torch.int32),
        scales.view(torch.int32),
        keys.contiguous().view(torch.int32) if has_indexer else None,
        position_words,
        tokens,
        axis_stride,
        token_stride,
        has_indexer,
        row_width,
        rows,
        triton.next_power_of_2(TOKEN_BYTES // _WORD_BYTES if native_page else row_width),
        _LATENT_WORDS,
        _ROPE_END,
        _C8_END,
        _INDEX_END,
        _POSITIONS_END,
        raw_rows_per_page(cache_width),
        LAYOUT_PAGE_BYTES=cache_width if native_page else PAGE_BYTES,
        num_warps=1,
    )
