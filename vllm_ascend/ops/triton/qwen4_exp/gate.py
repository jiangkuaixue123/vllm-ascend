# SPDX-License-Identifier: Apache-2.0
"""Fused QSA output-gate activation for Ascend."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _qsa_sigmoid_mul_kernel(
    output,
    gate,
    output_row_stride,
    gate_row_stride,
    width,
    num_actual_tokens,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < width
    live = row < num_actual_tokens
    values = tl.load(
        output + row * output_row_stride + offsets,
        mask=mask & live,
        other=0.0,
    ).to(tl.float32)
    gates = tl.load(
        gate + row * gate_row_stride + offsets,
        mask=mask & live,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        output + row * output_row_stride + offsets,
        tl.where(live, values * tl.sigmoid(gates), 0.0),
        mask=mask,
    )


@triton.jit
def _qsa_sigmoid_mul_2d_kernel(
    output,
    gate,
    rows,
    output_row_stride,
    gate_row_stride,
    width,
    num_actual_tokens,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    row = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    col = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    rmask = row < rows
    cmask = col < width
    live = row < num_actual_tokens
    load_mask = (rmask & live)[:, None] & cmask[None, :]
    store_mask = rmask[:, None] & cmask[None, :]
    values = tl.load(
        output + row[:, None] * output_row_stride + col[None, :],
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    gates = tl.load(
        gate + row[:, None] * gate_row_stride + col[None, :],
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        output + row[:, None] * output_row_stride + col[None, :],
        tl.where(live[:, None], values * tl.sigmoid(gates), 0.0),
        mask=store_mask,
    )


def qsa_sigmoid_mul_(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    """Gate live QSA rows and zero graph-padding rows in one launch."""
    if output.shape != gate.shape:
        raise ValueError("QSA output and gate must have the same shape")
    if output.ndim != 2:
        raise ValueError("QSA output and gate must be two-dimensional")
    if output.stride(1) != 1 or gate.stride(1) != 1:
        raise ValueError("QSA output and gate must be contiguous in the last dimension")

    rows, width = output.shape
    if not 0 <= num_actual_tokens <= rows:
        raise ValueError("QSA actual token count must be within the output row count")
    if rows == 0:
        return
    if rows > 256 and width >= 1024:
        block_r = 8
        block_c = 1024
        _qsa_sigmoid_mul_2d_kernel[(triton.cdiv(rows, block_r), triton.cdiv(width, block_c))](
            output,
            gate,
            rows,
            output.stride(0),
            gate.stride(0),
            width,
            num_actual_tokens,
            BLOCK_R=block_r,
            BLOCK_C=block_c,
        )
        return
    block = triton.next_power_of_2(width)
    _qsa_sigmoid_mul_kernel[(rows,)](
        output,
        gate,
        output.stride(0),
        gate.stride(0),
        width,
        num_actual_tokens,
        BLOCK=block,
        num_warps=8,
    )


def _qsa_sigmoid_mul_fake(output: torch.Tensor, gate: torch.Tensor, num_actual_tokens: int) -> None:
    return None


direct_register_custom_op(
    op_name="qwen4_exp_ascend_qsa_sigmoid_mul_",
    op_func=qsa_sigmoid_mul_,
    fake_impl=_qsa_sigmoid_mul_fake,
    mutates_args=["output"],
    dispatch_key="PrivateUse1",
)


__all__ = ["qsa_sigmoid_mul_"]
