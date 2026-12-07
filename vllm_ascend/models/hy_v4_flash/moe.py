# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.config import get_current_vllm_config
from vllm.logger import logger
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.models.hy_v4_flash.moe import HYV4FlashMoE

from vllm_ascend.utils import attention_calculation_stream, npu_stream_switch

from .attention import get_flash_attention_metadata

ROUTER_TILE_ROWS = 64


class FlashGateLinear(GateLinear):
    def forward(self, x: torch.Tensor):
        batch = get_flash_attention_metadata()
        if batch is None or len(batch.precise_decode_reqs) < 2 or not all(batch.precise_decode_reqs):
            return super().forward(x)

        # Keep the FP32 router GEMM shape fixed across ordinary decode and
        # speculative verification. Strip padded logits before expert routing.
        logits = []
        for tile in x.split(ROUTER_TILE_ROWS, dim=0):
            rows = tile.shape[0]
            padded = torch.nn.functional.pad(tile, (0, 0, 0, ROUTER_TILE_ROWS - rows))
            scores, bias = super().forward(padded)
            logits.append(scores[:rows])
        return (logits[0] if len(logits) == 1 else torch.cat(logits, dim=0)), bias


class AscendFlashMoE(HYV4FlashMoE):
    gate_cls = FlashGateLinear

    def __init__(self, config, quant_config, prefix):
        parallel_config = get_current_vllm_config().parallel_config
        super().__init__(
            config,
            quant_config,
            prefix,
            is_sequence_parallel=parallel_config.use_sequence_parallel_moe,
        )

    def _run_moe_experts(self, hidden_states: torch.Tensor, *, return_split: bool = False):
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        flat_hidden = hidden_states.view(-1, hidden_dim)
        down = self.routed_expert_down_proj
        if down is not None and flat_hidden.device.type == "npu":
            main_stream = torch.npu.current_stream()
            aux_stream = attention_calculation_stream()
            aux_stream.wait_stream(main_stream)
            with npu_stream_switch(aux_stream, enabled=True):
                flat_hidden.record_stream(aux_stream)
                routed_input = down(flat_hidden)[0]
            router_logits, _ = self.gate(flat_hidden)
            main_stream.wait_stream(aux_stream)
            routed_input.record_stream(main_stream)
            logger.info_once("HYV4 Flash overlaps MoE routed latent down-projection with expert routing.")
            kwargs = {"shared_experts_input": flat_hidden}
            if return_split:
                kwargs["return_split"] = True
            out = self.experts(hidden_states=routed_input, router_logits=router_logits, **kwargs)
        else:
            router_logits, _ = self.gate(flat_hidden)
            kwargs = {"return_split": True} if return_split else {}
            out = self.experts(hidden_states=flat_hidden, router_logits=router_logits, **kwargs)
        if return_split and isinstance(out, tuple):
            return out[0].view(orig_shape), out[1].view(orig_shape)
        return out.view(orig_shape)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        result = self._run_moe_experts(hidden_states, return_split=False)
        return self.combine_output_norm(result) if self.combine_output_norm is not None else result
