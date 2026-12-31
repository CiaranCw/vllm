"""Repeat measurements without restarting the engine. Each seed gets fresh keys."""

import hashlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from prometheus_client import REGISTRY

from gpu import LLM, SamplingParams, base, manager, metrics


def prompt_work():
    return {
        s.labels["source"]: int(s.value)
        for f in REGISTRY.collect()
        if f.name == "vllm:prompt_tokens_by_source"
        for s in f.samples
        if s.name.endswith("_total")
    }


def main():
    trial = Path.cwd().name == "trial"
    assert Path(manager.__file__).resolve().is_relative_to(Path.cwd())
    assert hasattr(base.TieringOffloadingMetrics, "PROMOTED_CHUNKS") == trial
    with tempfile.TemporaryDirectory(dir=os.environ["ROOT"]) as folder:
        e = LLM(
            model=os.environ["MODEL"],
            tensor_parallel_size=2,
            max_model_len=2048,
            block_size=64,
            enforce_eager=True,
            seed=0,
            num_gpu_blocks_override=48,
            gpu_memory_utilization=0.35,
            disable_log_stats=False,
            kv_transfer_config={
                "kv_connector": "OffloadingConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "spec_name": "TieringOffloadingSpec",
                    "cpu_bytes_to_use": 24000000,
                    "secondary_tiers": [{"type": "fs", "root_dir": folder}],
                },
            },
        )
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        for seed in [-1, 0, 1, 2, 3]:
            assert e.reset_prefix_cache(reset_connector=True)
            rng = random.Random(seed)
            prompts = [
                {"prompt_token_ids": [k + 20 + 12 * seed] * 1537}
                for _ in range(4)
                for k in rng.sample(range(12), 12)
            ]
            before = metrics()
            tokens = prompt_work()
            outputs = []
            start = time.perf_counter()
            cpu = time.thread_time()
            for i in range(0, len(prompts), 6):
                outputs.extend(e.generate(prompts[i : i + 6], params, use_tqdm=False))
            cpu = time.thread_time() - cpu
            wall = time.perf_counter() - start
            ids = [list(o.outputs[0].token_ids) for o in outputs]
            assert len(ids) == 48 and all(len(t) == 8 for t in ids)
            data = metrics() - before
            assert data["read_bytes"] > 0 and not data["promotion_job_failures"]
            if trial:
                assert data["promoted_chunks"] * 786432 == data["read_bytes"]
                assert (
                    data["loaded"] + data["evicted_unloaded"] == data["promoted_chunks"]
                )
            work = {k: v - tokens.get(k, 0) for k, v in prompt_work().items()}
            print(
                "WARM",
                json.dumps(
                    {
                        "block": int(sys.argv[1]),
                        "seed": seed,
                        "trial": trial,
                        "digest": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        "wall": wall,
                        "cpu": cpu,
                        "tokens": work,
                        "stats": data,
                    }
                ),
                flush=True,
            )
        del e


if __name__ == "__main__":
    main()
