# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend TextGatedResidual integration for Qwen4Exp HyperConnections.

Keep checkpoint names and layouts inherited from upstream. The matching CANN
package provides the stock path. The A3 candidate uses private prepacked NZ
weights, and both Ascend paths produce final injection weights.
"""

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.compilation.updatable_graph import _ACTIVE_GRAPH
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.qwen4_exp.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_final_norm,
    _hc_combine_final_norm_segmented,
    _hc_down_silu_inject,
    _hc_gate_mix,
    _hc_silu,
    combine_final,
    grouped_gemma_rmsnorm,
    hc_gate_mix,
    hc_silu,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ


def _in_aclgraph_capture_or_warmup() -> bool:
    """Return True during ACLGraph warmup/capture, False in plain eager steps.

    Warmup runs immediately before NPUGraph.capture_begin() execute under
    cudagraph_runtime_mode != NONE so Triton kernels JIT-compile outside stream
    capture, while eager prefill / eager MTP runs keep cudagraph_runtime_mode == NONE.
    """
    if _ACTIVE_GRAPH.get() is not None:
        return True
    if is_forward_context_available() and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
        return True
    npu = getattr(torch, "npu", None)
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    return bool(callable(is_capturing) and is_capturing())


_HC_DECOMPOSED_MAX_ROWS = 256
_HC_LAZY_NZ_CACHE: dict[int, tuple[int, tuple[int, ...], torch.Tensor]] = {}
_HC_LAZY_MXFP8_CACHE: dict[int, tuple[int, tuple[int, ...], torch.Tensor, torch.Tensor]] = {}


def _hc_aligned_nz_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pad N to a multiple of 16 and lazily cast HC BF16 weights to FRACTAL_NZ."""
    if weight.device.type != "npu" or weight.dtype != torch.bfloat16 or weight.ndim != 2:
        return weight
    w_id = id(weight)
    w_ptr = weight.data_ptr()
    w_shape = tuple(weight.shape)
    cached = _HC_LAZY_NZ_CACHE.get(w_id)
    if cached is not None and cached[0] == w_ptr and cached[1] == w_shape:
        return cached[2]
    import torch_npu

    w = weight.detach()
    pad_n = (16 - (w.shape[0] % 16)) % 16
    if pad_n:
        w = F.pad(w, (0, 0, 0, pad_n))
    w = w.contiguous()
    if w.shape[0] % 16 == 0 and w.shape[1] % 16 == 0:
        try:
            w = torch_npu.npu_format_cast(w, ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError:
            pass
    _HC_LAZY_NZ_CACHE[w_id] = (w_ptr, w_shape, w)
    return w


def _hc_lazy_mxfp8_linear(weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor | None:
    """Use Ascend 950DT MXFP8 QuantBatchMatmulV3 for large eager prefill HC up projection."""
    if (
        torch.compiler.is_compiling()
        or x.ndim != 2
        or x.shape[0] < 512
        or x.dtype != torch.bfloat16
        or x.device.type != "npu"
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or weight.shape[0] % 32 != 0
        or weight.shape[1] % 64 != 0
        or weight.shape[1] != x.shape[1]
    ):
        return None
    import torch_npu

    w_id = id(weight)
    w_ptr = weight.data_ptr()
    w_shape = tuple(weight.shape)
    cached = _HC_LAZY_MXFP8_CACHE.get(w_id)
    if cached is None or cached[0] != w_ptr or cached[1] != w_shape:
        w_det = weight.detach()
        if torch_npu.get_npu_format(w_det) != 2:
            w_det = torch_npu.npu_format_cast(w_det, 2)
        wq, ws = torch_npu.npu_dynamic_mx_quant(w_det.contiguous(), dst_type=torch.float8_e4m3fn)
        w_nz = torch_npu.npu_format_cast(wq.transpose(0, 1).contiguous(), 29, customize_dtype=torch.float8_e4m3fn)
        ws_t = ws.transpose(0, 1).contiguous()
        _HC_LAZY_MXFP8_CACHE[w_id] = (w_ptr, w_shape, w_nz, ws_t)
    else:
        _, _, w_nz, ws_t = cached
    qx, xs = torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=torch.float8_e4m3fn)
    return torch_npu.npu_quant_matmul(
        qx,
        w_nz,
        ws_t,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=xs,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=x.dtype,
        group_sizes=[1, 1, 32],
    )


def _hc_decomposed_scope_active() -> bool:
    # Dynamo traces the graph implementation, not the host capture lifecycle.
    # The caller already checks shape, dtype and prepared NZ weights. Keep the
    # decomposed implementation traceable without reading host ContextVars.
    if torch.compiler.is_compiling():
        return True
    return _in_aclgraph_capture_or_warmup()


def _textgr_decomposed_mix(
    normalized: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    use_combine: bool,
    *,
    fuse_down_activation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run TextGR's projections and gates on an already-normalized input."""
    direct_npu = normalized.device.type == "npu" and not torch.compiler.is_compiling()
    if direct_npu and normalized.shape[0] > _HC_DECOMPOSED_MAX_ROWS:
        down = _hc_aligned_nz_weight(down)
    down_output = F.linear(normalized, down)
    injection = None
    if use_combine and fuse_down_activation:
        activated, injection = _hc_down_silu_inject(down_output, lowrank, hc_count)
    else:
        silu_fn = _hc_silu if direct_npu else hc_silu
        activated = silu_fn(down_output[:, :lowrank], hc_count)
    gate = _hc_lazy_mxfp8_linear(up, activated) if direct_npu else None
    if gate is None:
        gate = F.linear(activated, up)
    mix_fn = _hc_gate_mix if direct_npu else hc_gate_mix
    mixed = mix_fn(normalized, gate, hc_count)
    if use_combine and not fuse_down_activation:
        logits = down_output[:, lowrank : lowrank + hc_count]
        injection = (2.0 * torch.sigmoid(logits.float() / hc_count)).to(normalized.dtype)
    return mixed, injection


class AscendTextGatedResidual(GatedResidual):
    """Preserve the upstream checkpoint and prepare both Ascend weight layouts."""

    _textgr_gamma: torch.Tensor | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True
        self.register_buffer("_textgr_down", None, persistent=False)
        self.register_buffer("_textgr_up", None, persistent=False)
        self.register_buffer("_textgr_gate", None, persistent=False)
        self.register_buffer("_textgr_nz_down", None, persistent=False)
        self.register_buffer("_textgr_nz_up", None, persistent=False)

    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        self._textgr_nz_down = self._textgr_nz_up = None
        if not getattr(self, "_textgr_enabled", True):
            return

        # Keep the upstream implementation available when the optional CANN
        # extension is absent.  The operator is registered by the import below.
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        if self.use_combine:
            merged = self.input_mix_weight_down_block_inject.weight.detach()
            self._textgr_down = merged[: self.config.hc_lowrank].contiguous()
            self._textgr_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count].contiguous()
        else:
            self._textgr_down = self.input_mix_weight_down.weight.detach().contiguous()
            self._textgr_gate = None
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()

    def _merged_textgr_down(self) -> torch.Tensor:
        if self.use_combine:
            return self.input_mix_weight_down_block_inject.weight.detach()
        return self.input_mix_weight_down.weight.detach()

    def prepare_textgr_nz_weights(self) -> bool:
        """Build an immutable BF16 NZ pair for the A3 decomposed backend."""
        self._textgr_nz_down = self._textgr_nz_up = None
        if not self._textgr_enabled or self._textgr_up is None:
            return False
        down, up = self._merged_textgr_down(), self._textgr_up
        if any(
            weight.dtype != torch.bfloat16
            or weight.device.type != "npu"
            or weight.ndim != 2
            or any(dim == 0 or dim % 16 for dim in weight.shape)
            for weight in (down, up)
        ) or not get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_TEXTGR_DECOMPOSED_NZ):
            return False
        import torch_npu

        try:
            nz_down = torch_npu.npu_format_cast(down.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            nz_up = torch_npu.npu_format_cast(up, ACL_FORMAT_FRACTAL_NZ)
        except RuntimeError as exc:
            logger.warning_once("TextGR NZ weight preparation failed, retaining the stock path: %s", exc)
            return False
        if any(torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ for weight in (nz_down, nz_up)):
            return False
        self._textgr_nz_down, self._textgr_nz_up = nz_down, nz_up
        return True

    def _can_mix_textgr_nz(self, hidden_states: torch.Tensor) -> bool:
        if (
            self._textgr_gamma is None
            or self._textgr_up is None
            or hidden_states.device != self._textgr_gamma.device
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.shape[0] <= 0
            or hidden_states.stride(-1) != 1
        ):
            return False
        if hidden_states.shape[0] > _HC_DECOMPOSED_MAX_ROWS:
            return True
        return (
            self._textgr_nz_down is not None
            and self._textgr_nz_up is not None
            and _hc_decomposed_scope_active()
        )

    def mix_textgr_decomposed(
        self,
        hidden_states: torch.Tensor,
        *,
        use_nz: bool,
        normalized: torch.Tensor | None = None,
        fuse_down_activation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Experimentally compare stock, decomposed ND, and decomposed NZ."""
        if (
            not self._textgr_enabled
            or self._textgr_gamma is None
            or hidden_states.ndim != 2
            or hidden_states.shape[1] != self.hyper_hidden_size
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device != self._textgr_gamma.device
        ):
            return self.mix(hidden_states)
        if use_nz:
            down, up = self._textgr_nz_down, self._textgr_nz_up
            if down is None or up is None:
                return self.mix(hidden_states)
        else:
            down, up = self._merged_textgr_down(), self._textgr_up
        if normalized is None:
            norm_fn = (
                _grouped_gemma_rmsnorm
                if hidden_states.device.type == "npu" and not torch.compiler.is_compiling()
                else grouped_gemma_rmsnorm
            )
            normalized = norm_fn(hidden_states, self._textgr_gamma, self.config.rms_norm_eps, self.hc_count)
        elif (
            normalized.shape != hidden_states.shape
            or normalized.dtype != hidden_states.dtype
            or normalized.device != hidden_states.device
        ):
            raise ValueError("TextGR normalized input must match the residual shape, dtype, and device")
        mixed, injection = _textgr_decomposed_mix(
            normalized,
            down,
            up,
            self.config.hc_lowrank,
            self.hc_count,
            self.use_combine,
            fuse_down_activation=fuse_down_activation,
        )
        return hidden_states, mixed, injection

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        if self._can_mix_textgr_nz(hidden_states):
            use_nz = self._textgr_nz_down is not None and self._textgr_nz_up is not None
            return self.mix_textgr_decomposed(hidden_states, use_nz=use_nz, fuse_down_activation=True)
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        if self.use_combine:
            merged = down.weight.detach()
            w_down = merged[: self.config.hc_lowrank]
            w_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count]
        else:
            w_down = down.weight.detach()
            w_gate = None
        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            hidden_states.unsqueeze(0),
            w_down,
            self.input_mix_weight_up.weight.detach(),
            w_gate=w_gate,
            channels=self.hc_count,
            gamma=self._textgr_gamma,
            eps=self.config.rms_norm_eps,
            need_backward=False,
        )
        mixed = outputs[0]
        injection = outputs[1].squeeze(0) if self.use_combine else None
        return hidden_states, mixed.squeeze(0), injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        if self._can_mix_textgr_nz(hidden_states):
            use_nz = self._textgr_nz_down is not None and self._textgr_nz_up is not None
            if hidden_states.shape[0] >= 80:
                streams = 4 if hidden_states.shape[0] > _HC_DECOMPOSED_MAX_ROWS and self.hc_count >= 4 else 2
                inplace_res = (
                    hidden_states.shape[0] > _HC_DECOMPOSED_MAX_ROWS
                    and not torch.compiler.is_compiling()
                    and not _in_aclgraph_capture_or_warmup()
                )
                combined, normalized = _hc_combine_final_norm_segmented(
                    hidden_states,
                    prev_block_output,
                    prev_injection,
                    self._textgr_gamma,
                    self.config.rms_norm_eps,
                    self.hc_count,
                    streams_per_program=streams,
                    inplace_residual=inplace_res,
                )
            else:
                combined, normalized = _hc_combine_final_norm(
                    hidden_states,
                    prev_block_output,
                    prev_injection,
                    self._textgr_gamma,
                    self.config.rms_norm_eps,
                    self.hc_count,
                )
            return self.mix_textgr_decomposed(combined, use_nz=use_nz, normalized=normalized, fuse_down_activation=True)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    nz_bytes = 0
    nz_modules = 0
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
            if module.prepare_textgr_nz_weights():
                nz_modules += 1
                nz_bytes += sum(
                    weight.untyped_storage().nbytes() for weight in (module._textgr_nz_down, module._textgr_nz_up)
                )
    if nz_modules:
        logger.info("Prepared TextGR FRACTAL_NZ copies for %d modules (%d bytes)", nz_modules, nz_bytes)
