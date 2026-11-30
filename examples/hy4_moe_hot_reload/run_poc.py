"""Compare the original, hot-swapped, and restored decode graph in one engine."""

import argparse
import json
import time
from pathlib import Path

from hy4_hot_reload import CANARY
from vllm import LLM, SamplingParams


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(args):
    """Start one engine and verify baseline, candidate, and rollback in order."""
    profiler = None
    if args.profile:
        profiler = {
            "profiler": "torch",
            "torch_profiler_dir": str(args.output / "profile"),
            "torch_profiler_with_stack": False,
        }

    started = time.monotonic()
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=8,
        data_parallel_size=1,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        max_model_len=2048,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        kv_cache_dtype="fp8",
        kv_cache_memory_bytes=2 * 1024**3,
        enable_prefix_caching=True,
        async_scheduling=True,
        speculative_config=None,
        engram_config={"cpu_offload": True, "dp_shared_memory": False},
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2, 4],
            "max_decode_cudagraph_capture_tokens": 4,
        },
        additional_config={
            "multistream_overlap_shared_expert": True,
            "ascend_compilation_config": {"enable_npugraph_ex": True},
        },
        profiler_config=profiler,
        worker_extension_cls="hy4_hot_reload.Hy4HotReloadExtension",
        seed=1024,
    )
    evidence = {"startup_s": time.monotonic() - started, "stages": {}}

    def rpc(method, *params):
        return llm.collective_rpc(method, timeout=600, args=params)

    def record(label, rows):
        evidence["stages"][label] = rows
        print(json.dumps({"stage": label, "result": rows}), flush=True)

    initial = rpc("hy4_poc_prepare")
    record("setup", initial)
    check({row["rank"] for row in initial} == set(range(8)), "Expected eight distinct ranks")
    residents = {row["rank"]: (row["pid"], row["weights"]) for row in initial}

    def reset_cache():
        check(llm.reset_prefix_cache(), "Idle prefix cache reset failed")

    def verify_stage(label, expected_active, profile=False):
        reset_cache()
        before = rpc("hy4_poc_clear_marker")
        check(all(row["marker"] == 0 for row in before), "Marker reset failed")
        if profile:
            llm.start_profile(profile_prefix=label)
        try:
            result = llm.generate(
                ["Complete the phrase with the name of the city: The capital of France is"],
                SamplingParams(temperature=0, max_tokens=12, min_tokens=12, ignore_eos=True),
                use_tqdm=False,
            )[0].outputs[0]
        finally:
            if profile:
                llm.stop_profile()
        after = rpc("hy4_poc_status")
        token_ids = list(result.token_ids)
        record(label, {"ranks": after, "tokens": token_ids, "text": result.text})
        check(
            {row["rank"]: (row["pid"], row["weights"]) for row in after} == residents,
            f"{label}: workers or weight storage changed",
        )
        first = {row["rank"]: row for row in before}
        for row in after:
            check(row["active"] == expected_active, f"{label}: wrong variant on {row}")
            check(
                row["replays"] > 0 and row["last_replay"] == [1, 1], f"{label}: no single-token decode replay on {row}"
            )
            check(row["marker"] == (CANARY if expected_active else 0), f"{label}: wrong on-device marker on {row}")
            check(
                row["python_launches"] == first[row["rank"]]["python_launches"],
                f"{label}: candidate Python ran inside the measurement on {row}",
            )
        return token_ids

    baseline = verify_stage("baseline", False)
    reset_cache()
    try:
        check(all(rpc("hy4_poc_set_candidate", True)), "Couldn't install every rank")
        captured = rpc("hy4_poc_recapture")
        record("candidate_capture", captured)
        check(all(row["python_launches"] > 0 for row in captured), "Candidate not called during capture")
        candidate = verify_stage("candidate", True, profile=args.profile)
        check(baseline == candidate, "Identity candidate changed generation")
    finally:
        reset_cache()
        check(not any(rpc("hy4_poc_set_candidate", False)), "Couldn't restore every rank")
        record("rollback_capture", rpc("hy4_poc_recapture"))
        restored = verify_stage("rollback", False)
        check(baseline == restored, "Restored generation changed")

    evidence["passed"] = True
    (args.output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("HY4_MOE_HOT_RELOAD_PASSED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    params = parser.parse_args()
    params.output = params.output.resolve()
    params.output.mkdir(parents=True, exist_ok=True)
    run(params)
