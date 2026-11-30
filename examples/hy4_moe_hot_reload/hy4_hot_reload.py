"""MRV2 worker extension for the isolated HY4-Flash MoE replay proof."""

import functools
import hashlib
import os
import time

import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton

from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager
from vllm_ascend.models.hy_v4_flash.aclgraph import FlashAclGraphManager
from vllm_ascend.models.hy_v4_flash.moe import AscendFlashMoE

CANARY = 271828


@triton.jit
def hy4_hot_moe_identity(input_ptr, output_ptr, marker, count, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offset = block * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(input_ptr + offset, offset < count, other=0)
    tl.store(output_ptr + offset, values, offset < count)
    if block == 0:
        tl.store(marker, 271828)


class Hy4HotReloadExtension:
    @torch.inference_mode()
    def hy4_poc_prepare(self):
        config = self.vllm_config
        parallel = config.parallel_config
        if (
            parallel.tensor_parallel_size != 8
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or not parallel.enable_expert_parallel
            or not config.use_v2_model_runner
            or config.speculative_config is not None
            or config.compilation_config.mode != CompilationMode.NONE
            or config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        ):
            raise RuntimeError("Expected HY4 TP8/EP DP1 MRV2 FULL_DECODE_ONLY, mode 0, no draft")

        manager = self.model_runner.cudagraph_manager
        if not isinstance(manager, FlashAclGraphManager) or not manager.graphs:
            raise RuntimeError("No captured HY4 target ACLGraphs")
        self.hy4_poc_graph_owner = manager
        self.hy4_poc_model = self.get_model()
        self.hy4_poc_layer_name, self.hy4_poc_layer = next(
            (name, layer) for name, layer in self.hy4_poc_model.named_modules() if isinstance(layer, AscendFlashMoE)
        )
        self.hy4_poc_original = self.hy4_poc_layer.forward
        self.hy4_poc_had_instance_forward = "forward" in vars(self.hy4_poc_layer)
        self.hy4_poc_marker = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.hy4_poc_active = False
        self.hy4_poc_recapturing = False
        self.hy4_poc_python_launches = 0
        self.hy4_poc_replays = 0
        self.hy4_poc_last_replay = None
        original_replay = manager.run_fullgraph

        @functools.wraps(original_replay)
        def record_replay(desc):
            result = original_replay(desc)
            self.hy4_poc_replays += 1
            self.hy4_poc_last_replay = [desc.num_reqs, desc.num_tokens]
            return result

        manager.run_fullgraph = record_replay
        return self.hy4_poc_status()

    def hy4_poc_set_candidate(self, enabled):
        if self.hy4_poc_active == enabled:
            return enabled
        self.synchronize_device()
        module = self.hy4_poc_layer
        original = self.hy4_poc_original
        if enabled:

            @functools.wraps(original)
            def candidate(*args, **kwargs):
                output = original(*args, **kwargs)
                if not self.hy4_poc_recapturing and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL:
                    return output
                self.hy4_poc_python_launches += 1
                source = output.contiguous()
                result = torch.empty_like(source)
                count = source.numel()
                hy4_hot_moe_identity[(triton.cdiv(count, 1024),)](source, result, self.hy4_poc_marker, count, 1024)
                return result

            module.forward = candidate
        elif self.hy4_poc_had_instance_forward:
            module.forward = original
        else:
            del module.forward
        self.hy4_poc_active = enabled
        return enabled

    def hy4_poc_recapture(self):
        self.synchronize_device()
        cleanup = AclGraphSleepWakeupManager(self.vllm_config, lambda: self.model_runner)
        cleanup.sleep()
        # Clearing the last graph releases the allocator's private pool.
        self.hy4_poc_graph_owner.pool = torch.npu.graph_pool_handle()
        started = time.monotonic()
        self.hy4_poc_recapturing = True
        try:
            cleanup.wakeup()
        finally:
            self.hy4_poc_recapturing = False
        self.synchronize_device()
        if not self.hy4_poc_graph_owner.graphs:
            raise RuntimeError("HY4 target graph recapture produced no graphs")
        return {"seconds": time.monotonic() - started, **self.hy4_poc_status()}

    @torch.inference_mode()
    def hy4_poc_clear_marker(self):
        self.synchronize_device()
        self.hy4_poc_marker.zero_()
        self.synchronize_device()
        self.hy4_poc_replays = 0
        self.hy4_poc_last_replay = None
        return self.hy4_poc_status()

    def hy4_poc_status(self):
        self.synchronize_device()
        graph_owner = self.hy4_poc_graph_owner
        layout = hashlib.sha256()
        for name, param in self.hy4_poc_model.named_parameters():
            layout.update(repr((name, param.data_ptr(), param.shape, param.dtype)).encode())
        return {
            "pid": os.getpid(),
            "rank": self.rank,
            "layer": self.hy4_poc_layer_name,
            "weights": layout.hexdigest(),
            "active": self.hy4_poc_active,
            "python_launches": self.hy4_poc_python_launches,
            "replays": self.hy4_poc_replays,
            "last_replay": self.hy4_poc_last_replay,
            "marker": self.hy4_poc_marker.item(),
            "pool": repr(graph_owner.pool),
            "graphs": sorted((desc.num_reqs, desc.num_tokens) for desc in graph_owner.graphs),
        }
