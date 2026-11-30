# HY4-Flash MoE hot-reload PoC

Run an A/B/rollback comparison in one offline HY4-Flash engine on eight Ascend 950DT NPUs. The example uses Model Runner V2, TP8 with expert parallelism, DP1, and `FULL_DECODE_ONLY` ACLGraph. The candidate wraps the first target MoE with a Triton identity kernel.

## Run

Use the HY4-Flash A5 container `quay.io/ascend/vllm-ascend:hy4-flash-a5-openeuler` with all eight NPUs visible, a mounted HY4-Flash FP8 checkpoint, and this example directory available inside the container. Run these commands from this directory, with paths that are accessible inside the container.

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

python3 run_poc.py --model /models/Hy4-flash-FP8 --output ./results
```

Pass `--profile` to collect a torch_npu profile during candidate generation. The runner writes `evidence.json` and prints `HY4_MOE_HOT_RELOAD_PASSED` after all checks pass.

## What the check measures

- The driver clears the prefix cache between sequential requests and changes the MoE implementation via the existing worker RPC interface. Each switch clears the target graphs and rebuilds them with a fresh NPU graph pool.
- The candidate kernel writes a device marker. The driver clears it after capture, then checks it after generation on all eight ranks. The candidate's Python launch count must stay constant while decode replay runs.
- The rollback restores the original forward and recaptures the graphs. All three generations must return identical token IDs and retain the same worker PIDs and parameter storage.

The proof covers the fixed batch sizes and single prompt in the example. Run it in a dedicated offline engine.
