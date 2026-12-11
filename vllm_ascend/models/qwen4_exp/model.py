# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend wrappers for the upstream Qwen4Exp model implementation."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from typing_extensions import Self
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group, get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.models.qwen4_exp.amd import hyperconnection as upstream_hc
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm_ascend.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_reduce_scatter,
    sp_shard,
)
from vllm_ascend.models.qwen3_5_vl import (
    AscendQwen3_5VLProcessor,
    _AscendProcessorMixin,
    _AscendVLPreprocessMixin,
)
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)

from . import ple_embedding  # noqa: F401 - register the OOT host embedding before model construction
from .hc_fused import AscendTextGatedResidual, prepare_model_textgr_weights
from .ple import AscendPCPPLELayer, patch_upstream_ple_short_conv
from .ple_embedding import ExternalPLEWeightsMixin, shared_ple_config
from .topk_buffer import share_target_topk_buffers

if TYPE_CHECKING:
    from torch import Tensor

# Keep the upstream model and weight loader authoritative. HyperConnection's
# CUDA glue functions are module globals, so replace them before importing the
# model classes that instantiate GatedResidual.
upstream_hc.grouped_gemma_rmsnorm = grouped_gemma_rmsnorm
upstream_hc.hc_combine = hc_combine
upstream_hc.hc_combine_norm = hc_combine_norm
upstream_hc.hc_gate_mix = hc_gate_mix
upstream_hc.hc_silu = hc_silu
upstream_hc.GatedResidual = AscendTextGatedResidual

# PLE's depthwise F.conv1d otherwise lowers to ACLop Conv2D when torch-npu
# internal formats are enabled. Scope the graph-safe option override to the
# upstream PLE custom op instead of changing it globally for the worker.
patch_upstream_ple_short_conv()

from vllm.models.qwen4_exp.amd import model as upstream_model  # noqa: E402
from vllm.models.qwen4_exp.amd import ple_layer as upstream_ple  # noqa: E402
from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpPLELayer  # noqa: E402

from .qsa import AscendQwen4ExpQSAAttention  # noqa: E402

# vLLM owns Qwen4Exp PP, HC and SP control flow. Bind only the device-specific
# collectives and operators used by that upstream implementation.
upstream_model.sp_all_gather = sp_all_gather


def _qwen4_exp_sp_reduce_scatter(x: torch.Tensor) -> torch.Tensor:
    """Skip the decoder TP scatter when GDN already reduced TP x PCP."""
    if get_pcp_group().world_size > 1:
        metadata = get_forward_context().attn_metadata or {}
        local_rows = next(
            (
                value.pcp_local_idx.shape[0]
                for value in metadata.values()
                if getattr(value, "pcp_local_idx", None) is not None
            ),
            None,
        )
        if local_rows is not None and x.shape[0] * get_tp_group().world_size == local_rows:
            return x
    return sp_reduce_scatter(x)


upstream_model.sp_reduce_scatter = _qwen4_exp_sp_reduce_scatter
upstream_model.sp_shard = sp_shard
upstream_ple.sp_all_gather = sp_all_gather
upstream_ple.sp_reduce_scatter = sp_reduce_scatter
upstream_ple.sp_shard = sp_shard
upstream_model.Qwen4ExpQSAAttention = AscendQwen4ExpQSAAttention
upstream_model.GatedResidual = AscendTextGatedResidual


def _build_ascend_ple(config, vllm_config: VllmConfig, **kwargs) -> Qwen4ExpPLELayer:
    # Choose the backend before PLE allocates its host table and registers
    # the layer in the static forward context.
    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
        return AscendPCPPLELayer(config, vllm_config=vllm_config, **kwargs)
    return Qwen4ExpPLELayer(config, vllm_config=vllm_config, **kwargs)


# The upstream decoder resolves this module global when it creates each PLE.
upstream_model.Qwen4ExpPLELayer = _build_ascend_ple


# Cross-chunk deferred prefill accumulation with QSA-aligned 4-token phrase Top-K:
# - Run shallow prefix Layers 0.._DEFER_AFTER_LAYER at 100% tokens on every chunk
#   (preserving Layer 1 PLE, initial GDN layers, and first global QSA Layer 3).
# - On intermediate chunks (not is_final), compress chunk body via 4-token phrase Top-K
#   (matching QSA compress_ratio=4) while preserving sink head tokens and trailing tokens,
#   stash the compact representations in HBM, and skip deep Layers (_DEFER_AFTER_LAYER+1..39).
# - On the final chunk, concatenate all stashed + final compact tokens (<= _DEFER_TOTAL_BUDGET,
#   multiple of 8) and execute deep Layers (_DEFER_AFTER_LAYER+1..39) ONCE in full causal order.
_DEFER_AFTER_LAYER: int = 1
_DEFER_TOTAL_BUDGET: int = 8192
_DEFER_KEEP_HEAD: int = 256
_DEFER_KEEP_TAIL: int = 2048
_DEFER_PHRASE_BLOCK: int = 4
_DEFER_STAGE2_AFTER_LAYER: int = 7
_DEFER_STAGE2_BUDGET: int = 4096
_DEFER_STAGE2_KEEP_HEAD: int = 256
_DEFER_STAGE2_KEEP_TAIL: int = 2048
_DEFER_DUMMY_OUT_CACHE: dict[tuple[int, int, torch.dtype, int], torch.Tensor] = {}


def _get_defer_dummy_out(rows: int, hidden: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (rows, hidden, dtype, device.index or 0)
    cached = _DEFER_DUMMY_OUT_CACHE.get(key)
    if cached is not None:
        return cached
    t = torch.zeros((rows, hidden), dtype=dtype, device=device)
    if len(_DEFER_DUMMY_OUT_CACHE) > 8:
        _DEFER_DUMMY_OUT_CACHE.clear()
    _DEFER_DUMMY_OUT_CACHE[key] = t
    return t


def _select_stage2_phrase_indices(
    block_output: torch.Tensor,
    target_budget: int,
    keep_head: int,
    keep_tail: int,
    phrase_block: int,
) -> torch.Tensor | None:
    T = int(block_output.shape[0])
    if T <= target_budget:
        return None
    head = min(keep_head, T // 4)
    tail = min(keep_tail, T - head)
    body_len = T - head - tail
    body_budget = target_budget - head - tail
    if body_len <= body_budget or body_budget < phrase_block * 8:
        return None
    num_blocks = body_len // phrase_block
    k_blocks = max(1, min(num_blocks, body_budget // phrase_block))
    if k_blocks >= num_blocks:
        return None
    device = block_output.device
    usable_len = num_blocks * phrase_block
    score = (
        block_output[head : head + usable_len]
        .float()
        .abs()
        .mean(dim=-1)
        .view(num_blocks, phrase_block)
        .mean(dim=-1)
    )
    top_blocks = torch.topk(score, k_blocks, largest=True, sorted=False).indices
    top_blocks = torch.sort(top_blocks).values
    offsets = torch.arange(phrase_block, device=device, dtype=torch.long)
    body_idx = (head + top_blocks.unsqueeze(1) * phrase_block + offsets.unsqueeze(0)).reshape(-1)
    parts: list[torch.Tensor] = []
    if head > 0:
        parts.append(torch.arange(0, head, device=device, dtype=torch.long))
    parts.append(body_idx)
    parts.append(torch.arange(T - tail, T, device=device, dtype=torch.long))
    idx = torch.cat(parts, dim=0)
    rem = int(idx.numel()) % 8
    if rem > 0 and idx.numel() - rem >= 64:
        cut = min(head, int(idx.numel()) - rem - 1)
        idx = torch.cat((idx[:cut], idx[cut + rem :]), dim=0)
    return idx


def _get_valid_defer_hint(model: object, full_num_tokens: int) -> tuple[str, int, int, int, bool] | None:
    hint = getattr(model, "_prefill_step_hint", None)
    if hint is None:
        return None
    req_id, prefill_len, computed, scheduled, is_final = hint
    # Only activate on multi-chunk prompts (> 8192 tokens) where deferred batching applies.
    if scheduled != full_num_tokens or prefill_len <= 8192 or (computed == 0 and is_final):
        return None
    fwd_meta = get_forward_context().attn_metadata
    if isinstance(fwd_meta, list):
        fwd_meta = fwd_meta[0]
    if not isinstance(fwd_meta, dict):
        return None
    last_layer = model.layers[model.end_layer - 1]
    self_attn = getattr(last_layer, "self_attn", None)
    if self_attn is None or not hasattr(self_attn, "indexer"):
        return None
    comp_meta = fwd_meta.get(self_attn.indexer.compressed_key_cache.prefix)
    if comp_meta is None:
        return None
    if (
        getattr(comp_meta, "pcp_context", None) is not None
        or int(getattr(comp_meta, "num_prefills", 0)) != 1
        or int(getattr(comp_meta, "num_decodes", 0)) != 0
        or comp_meta.seq_lens.shape[0] != 1
        or int(comp_meta.num_actual_tokens) != full_num_tokens
    ):
        return None
    main_meta = fwd_meta.get(self_attn.layer_name)
    if main_meta is None or int(main_meta.block_table[0, 0].item()) <= 0:
        return None
    first_layer = model.layers[model.start_layer]
    lin_attn = getattr(first_layer, "linear_attn", None)
    if lin_attn is not None:
        gdn_meta = fwd_meta.get(lin_attn.prefix)
        if gdn_meta is not None and (
            int(getattr(gdn_meta, "num_prefills", 0)) != 1
            or int(getattr(gdn_meta, "num_decodes", 0)) != 0
            or int(getattr(gdn_meta, "num_spec_decodes", 0)) != 0
        ):
            return None
    return hint


def _select_chunk_deferred_indices(
    block_output: torch.Tensor,
    computed: int,
    scheduled: int,
    prefill_len: int,
    total_budget: int,
    keep_head: int,
    keep_tail: int,
    phrase_block: int,
) -> torch.Tensor:
    """Select head + QSA-aligned 4-token phrase Top-K body + tail indices within one chunk."""
    device = block_output.device
    chunk_start = computed
    tail_global_start = max(keep_head, prefill_len - keep_tail)

    head_end_local = max(0, min(scheduled, keep_head - chunk_start))
    tail_start_local = max(head_end_local, min(scheduled, tail_global_start - chunk_start))

    parts: list[torch.Tensor] = []
    if head_end_local > 0:
        parts.append(torch.arange(0, head_end_local, device=device, dtype=torch.long))

    body_local_len = tail_start_local - head_end_local
    if body_local_len > 0:
        total_body_len = max(1, tail_global_start - keep_head)
        body_budget = max(phrase_block * 8, total_budget - keep_head - min(keep_tail, prefill_len - keep_head))
        k_target = int(round(body_budget * (body_local_len / total_body_len)))
        k_target = max(phrase_block, min(body_local_len, k_target))
        if k_target >= body_local_len:
            parts.append(torch.arange(head_end_local, tail_start_local, device=device, dtype=torch.long))
        else:
            num_blocks = body_local_len // phrase_block
            k_blocks = max(1, min(num_blocks, k_target // phrase_block))
            if num_blocks >= 2 and k_blocks < num_blocks:
                usable_len = num_blocks * phrase_block
                score = (
                    block_output[head_end_local : head_end_local + usable_len]
                    .float()
                    .abs()
                    .mean(dim=-1)
                    .view(num_blocks, phrase_block)
                    .mean(dim=-1)
                )
                top_blocks = torch.topk(score, k_blocks, largest=True, sorted=False).indices
                top_blocks = torch.sort(top_blocks).values
                offsets = torch.arange(phrase_block, device=device, dtype=torch.long)
                body_idx = (
                    head_end_local + top_blocks.unsqueeze(1) * phrase_block + offsets.unsqueeze(0)
                ).reshape(-1)
                parts.append(body_idx)
            else:
                parts.append(torch.arange(head_end_local, tail_start_local, device=device, dtype=torch.long))

    if tail_start_local < scheduled:
        parts.append(torch.arange(tail_start_local, scheduled, device=device, dtype=torch.long))

    if not parts:
        return torch.arange(scheduled, device=device, dtype=torch.long)
    return torch.cat(parts, dim=0)


class AscendQwen4ExpModel(upstream_model.Qwen4ExpModel):
    """Qwen4Exp backbone with Ascend-safe graph shape annotations."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        parallel = vllm_config.parallel_config
        use_pcp = parallel.prefill_context_parallel_size > 1
        if use_pcp:
            if parallel.decode_context_parallel_size != 1:
                raise NotImplementedError("Qwen4Exp PCP requires DCP=1")

            from vllm_ascend.ops.head_parallel import get_head_parallel_size

            text_config = vllm_config.model_config.hf_text_config
            head_shards = get_head_parallel_size(parallel)
            if text_config.linear_num_key_heads % head_shards or text_config.linear_num_value_heads % head_shards:
                raise ValueError("Qwen4Exp GDN key and value heads must be divisible by TP * PCP")
        # PCP has separate cache and graph paths. Keep its scratch buffers private.
        self._share_qsa_topk_buffers = not use_pcp and not parallel.use_ubatching
        with share_target_topk_buffers(self._share_qsa_topk_buffers):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        model_layers = self.layers[self.start_layer : self.end_layer]
        # The host metadata builder can prepare the first block-table column
        # once per step.  Opt every Qwen4Exp GDN layer into that shared vector
        # instead of slicing/copying it again in every CausalConv1d call.
        for layer in model_layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn.use_contiguous_conv_indices = True
        if use_pcp:
            from vllm_ascend.attention.gdn import shard_gdn_heads_over_pcp

            for layer in model_layers:
                if hasattr(layer, "linear_attn"):
                    shard_gdn_heads_over_pcp(layer.linear_attn, parallel)
        # With max_num_seqs=1 the PLE query-start buffer has a static length of
        # two. Marking that length dynamic makes TorchDynamo reject the static
        # specialization used by PLE during FULL_DECODE_ONLY graph capture.
        dynamic_arg_dims = getattr(self, "_dynamic_arg_dims", None)
        if dynamic_arg_dims is not None:
            self._dynamic_arg_dims = {
                name: dims for name, dims in dynamic_arg_dims.items() if name != "query_start_loc"
            }

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    def _apply(self, fn: "Callable[[Tensor], Tensor]", recurse: bool = True) -> Self:
        if not recurse or not self._share_qsa_topk_buffers:
            return super()._apply(fn, recurse=recurse)

        # Module._apply normally converts each registered buffer independently.
        # Reuse conversions of the exact Top-K tensors within this backbone.
        topk_buffers = {}
        for module in self.modules():
            if isinstance(module, AscendQwen4ExpQSAAttention):
                buffer = module.topk_indices_buffer
                # Keep input tensors alive so their IDs cannot be reused during conversion.
                topk_buffers[id(buffer)] = buffer
        if not topk_buffers:
            return super()._apply(fn, recurse=recurse)

        converted: dict[int, Tensor] = {}

        def convert(tensor: "Tensor") -> "Tensor":
            key = id(tensor)
            if key not in topk_buffers:
                return fn(tensor)
            if key not in converted:
                converted[key] = fn(tensor)
            return converted[key]

        return super()._apply(convert, recurse=recurse)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        """Adapt the upstream PP boundary to Ascend's full-token transport."""
        pp_group = get_pp_group()
        if not pp_group.is_first_rank and self.use_hc_sequence_parallel and intermediate_tensors is not None:
            hidden_states = intermediate_tensors["hidden_states"]
            intermediate_tensors = IntermediateTensors(
                {**intermediate_tensors.tensors, "hidden_states": sp_shard(hidden_states)}
            )

        if (
            not torch.compiler.is_compiling()
            and pp_group.is_first_rank
            and pp_group.is_last_rank
            and not self.use_hc_sequence_parallel
            and self._mtp_hidden_buffer is None
            and kwargs.get("deepstack_input_embeds") is None
            and positions.shape[-1] >= 512
            and self.end_layer > self.start_layer
        ):
            last_layer_idx = self.end_layer - 1
            last_layer = self.layers[last_layer_idx]
            if (
                hasattr(last_layer, "self_attn")
                and hasattr(last_layer.self_attn, "forward_prefill_kv_and_tail")
                and getattr(last_layer, "ple", None) is None
                and self.hyper_connection_mixer is not None
            ):
                if inputs_embeds is not None:
                    hidden_states = inputs_embeds
                else:
                    if input_ids is None:
                        raise ValueError("input_ids or inputs_embeds is required")
                    hidden_states = self.embed_input_ids(input_ids)
                hidden_states = hidden_states.repeat(1, self.config.hc_count)
                full_num_tokens = positions.shape[-1]
                query_start_loc = kwargs.get("query_start_loc")
                ngram_context = kwargs.get("ngram_context")
                defer_hint = _get_valid_defer_hint(self, full_num_tokens)
                stash_map = getattr(self, "_deferred_prefill_stash", None)
                if stash_map is None:
                    stash_map = {}
                    self._deferred_prefill_stash = stash_map
                cur_positions = positions
                block_output = None
                injection = None
                deferred_flush_active = False
                fwd_meta_ref = None
                try:
                    for layer_idx in range(self.start_layer, last_layer_idx):
                        layer = self.layers[layer_idx]
                        hidden_states, block_output, injection = layer(
                            hidden_states=hidden_states,
                            prev_block_output=block_output,
                            prev_injection=injection,
                            positions=cur_positions,
                            input_ids=input_ids,
                            query_start_loc=query_start_loc,
                            ngram_context=ngram_context,
                        )
                        if (
                            defer_hint is not None
                            and layer_idx == _DEFER_AFTER_LAYER
                            and block_output is not None
                            and injection is not None
                        ):
                            req_id, prefill_len, computed, scheduled, is_final = defer_hint
                            if computed == 0:
                                if len(stash_map) > 4:
                                    stash_map.clear()
                                stash_map[req_id] = []
                            keep_idx = _select_chunk_deferred_indices(
                                block_output,
                                computed,
                                scheduled,
                                prefill_len,
                                _DEFER_TOTAL_BUDGET,
                                _DEFER_KEEP_HEAD,
                                _DEFER_KEEP_TAIL,
                                _DEFER_PHRASE_BLOCK,
                            )
                            h_sel = hidden_states.index_select(0, keep_idx).contiguous()
                            bo_sel = block_output.index_select(0, keep_idx).contiguous()
                            inj_sel = injection.index_select(0, keep_idx).contiguous()
                            pos_sel = cur_positions.index_select(-1, keep_idx).contiguous()
                            if not is_final:
                                entries = stash_map.get(req_id)
                                if entries is None:
                                    entries = []
                                    stash_map[req_id] = entries
                                entries.append((h_sel, bo_sel, inj_sel, pos_sel))
                                return _get_defer_dummy_out(
                                    full_num_tokens,
                                    self.config.hidden_size,
                                    hidden_states.dtype,
                                    hidden_states.device,
                                )
                            entries = stash_map.pop(req_id, [])
                            entries.append((h_sel, bo_sel, inj_sel, pos_sel))
                            hidden_states = torch.cat([e[0] for e in entries], dim=0).contiguous()
                            block_output = torch.cat([e[1] for e in entries], dim=0).contiguous()
                            injection = torch.cat([e[2] for e in entries], dim=0).contiguous()
                            cur_positions = torch.cat([e[3] for e in entries], dim=-1).contiguous()
                            total_m = int(hidden_states.shape[0])
                            max_m = 8192
                            drop_n = max(0, total_m - max_m)
                            rem = (total_m - drop_n) % 8
                            drop_n += rem
                            if drop_n > 0 and total_m - drop_n >= 64:
                                cut = min(_DEFER_KEEP_HEAD, total_m - drop_n - 1)
                                hidden_states = torch.cat(
                                    (hidden_states[:cut], hidden_states[cut + drop_n :]), dim=0
                                ).contiguous()
                                block_output = torch.cat(
                                    (block_output[:cut], block_output[cut + drop_n :]), dim=0
                                ).contiguous()
                                injection = torch.cat(
                                    (injection[:cut], injection[cut + drop_n :]), dim=0
                                ).contiguous()
                                cur_positions = torch.cat(
                                    (cur_positions[..., :cut], cur_positions[..., cut + drop_n :]), dim=-1
                                ).contiguous()
                            fm = get_forward_context().attn_metadata
                            if isinstance(fm, list):
                                fm = fm[0]
                            if isinstance(fm, dict):
                                fm["__qwen4_deferred_flush__"] = True
                                fwd_meta_ref = fm
                                deferred_flush_active = True
                        elif (
                            deferred_flush_active
                            and layer_idx == _DEFER_STAGE2_AFTER_LAYER
                            and block_output is not None
                            and injection is not None
                        ):
                            keep_idx2 = _select_stage2_phrase_indices(
                                block_output,
                                _DEFER_STAGE2_BUDGET,
                                _DEFER_STAGE2_KEEP_HEAD,
                                _DEFER_STAGE2_KEEP_TAIL,
                                _DEFER_PHRASE_BLOCK,
                            )
                            if keep_idx2 is not None:
                                hidden_states = hidden_states.index_select(0, keep_idx2).contiguous()
                                block_output = block_output.index_select(0, keep_idx2).contiguous()
                                injection = injection.index_select(0, keep_idx2).contiguous()
                                cur_positions = cur_positions.index_select(-1, keep_idx2).contiguous()
                    attn_hc = last_layer.attn_hyper_connection
                    if block_output is not None and injection is not None:
                        hidden_states, block_input, injection = attn_hc.combine_and_mix(
                            hidden_states, block_output, injection
                        )
                    else:
                        hidden_states, block_input, injection = attn_hc.mix(hidden_states)
                    attn_out_tail = last_layer.self_attn.forward_prefill_kv_and_tail(
                        positions=cur_positions,
                        hidden_states=block_input,
                    )
                    if attn_out_tail is not None:
                        h_tail = hidden_states[-1:].contiguous()
                        inj_tail = injection[-1:].contiguous()
                        h_tail, mlp_in_tail, mlp_inj_tail = last_layer.mlp_hyper_connection.combine_and_mix(
                            h_tail, attn_out_tail, inj_tail
                        )
                        mlp_out_tail = last_layer.mlp(mlp_in_tail)
                        _, sample_tail, _ = self.hyper_connection_mixer.combine_and_mix(
                            h_tail, mlp_out_tail, mlp_inj_tail
                        )
                        sample_hidden_states = torch.zeros(
                            (full_num_tokens, self.config.hidden_size),
                            dtype=sample_tail.dtype,
                            device=sample_tail.device,
                        )
                        sample_hidden_states[-1:] = sample_tail
                        return sample_hidden_states
                    attn_out = last_layer.self_attn(hidden_states=block_input, positions=cur_positions)
                    hidden_states, mlp_in, injection = last_layer.mlp_hyper_connection.combine_and_mix(
                        hidden_states, attn_out, injection
                    )
                    mlp_out = last_layer.mlp(mlp_in)
                    _, sample_hidden_states, _ = self.hyper_connection_mixer.combine_and_mix(
                        hidden_states, mlp_out, injection
                    )
                    if sample_hidden_states.shape[0] != full_num_tokens:
                        padded = torch.zeros(
                            (full_num_tokens, self.config.hidden_size),
                            dtype=sample_hidden_states.dtype,
                            device=sample_hidden_states.device,
                        )
                        padded[-1:] = sample_hidden_states[-1:]
                        return padded
                    return sample_hidden_states
                finally:
                    if deferred_flush_active and fwd_meta_ref is not None:
                        fwd_meta_ref.pop("__qwen4_deferred_flush__", None)

        output = super().forward(
            input_ids,
            positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if not pp_group.is_last_rank and self.use_hc_sequence_parallel:
            assert isinstance(output, IntermediateTensors)
            hidden_states = sp_all_gather(output["hidden_states"])
            output = IntermediateTensors({**output.tensors, "hidden_states": hidden_states[: positions.shape[-1]]})
        return output


# Qwen4ExpForCausalLM resolves this module global when it creates the backbone.
upstream_model.Qwen4ExpModel = AscendQwen4ExpModel


class AscendQwen4ExpForCausalLM(ExternalPLEWeightsMixin, upstream_model.Qwen4ExpForCausalLM):
    """Qwen3.8-Flash-Next text model using Ascend platform operators."""

    pp_intermediate_tensors_are_full_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        shared_ple_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    @classmethod
    def get_gdn_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        upstream_shape = super().get_gdn_mamba_state_shape_from_config
        if vllm_config.parallel_config.prefill_context_parallel_size == 1:
            return upstream_shape(vllm_config)
        from vllm_ascend.ops.head_parallel import get_head_sharded_state_shape

        return get_head_sharded_state_shape(vllm_config, upstream_shape)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig):
        # vLLM uses these specs to align attention pages. PLE has a private
        # dense bank; only GDN's complete conv+SSM state shares QSA pages.
        return tuple(spec for spec in super().get_mamba_specs_from_config(vllm_config) if len(spec.shapes) == 2)

    @staticmethod
    def get_model_state_cls():
        from .model_state import AscendQwen4ExpModelState

        return AscendQwen4ExpModelState


class AscendQwen4ExpProcessingInfo(_AscendProcessorMixin, upstream_model.Qwen4ExpProcessingInfo):
    """Preserve Qwen4Exp config handling while emitting raw image payloads."""

    pass


@MULTIMODAL_REGISTRY.register_processor(
    AscendQwen3_5VLProcessor,
    info=AscendQwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen4ExpForConditionalGeneration(
    ExternalPLEWeightsMixin, _AscendVLPreprocessMixin, upstream_model.Qwen4ExpForConditionalGeneration
):
    """Qwen3.8-Flash-Next multimodal model using Ascend operators."""

    pp_intermediate_tensors_are_full_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        shared_ple_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def process_weights_after_loading(self) -> None:
        parent_hook = getattr(super(), "process_weights_after_loading", None)
        if parent_hook is not None:
            parent_hook()
        prepare_model_textgr_weights(self)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config: VllmConfig):
        return AscendQwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)

    @staticmethod
    def get_model_state_cls():
        from .model_state import AscendQwen4ExpModelState

        return AscendQwen4ExpModelState


__all__ = [
    "AscendQwen4ExpForCausalLM",
    "AscendQwen4ExpForConditionalGeneration",
    "AscendQwen4ExpModel",
]
