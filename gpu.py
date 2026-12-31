"""One real-engine GPU regression run. Import the chosen checkout via PYTHONPATH."""

import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import vllm
import vllm._C
from prometheus_client import REGISTRY
from vllm import LLM, SamplingParams
from vllm.v1.kv_offload.tiering import base, manager

PREFIX = "vllm:kv_offload_tiering_"
TRACKED = ("promoted_chunks", "promoted_chunk_outcomes", "chunk_repromotions")


def metrics():
    out = Counter()
    for family in REGISTRY.collect():
        if not family.name.startswith(PREFIX):
            continue
        key = family.name[len(PREFIX) :]
        if key not in (*TRACKED, "read_bytes", "promotion_job_failures"):
            continue
        for sample in family.samples:
            if not sample.name.endswith("_total"):
                continue
            if sample.labels.get("tier") != "1:fs":
                continue
            out[sample.labels.get("outcome", key)] += int(sample.value)
    return out


def main():
    root = Path.cwd()
    trial = root.name.startswith("trial")
    for mod in (vllm, vllm._C, manager):
        assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__
    assert hasattr(base.TieringOffloadingMetrics, "PROMOTED_CHUNKS") == trial
    tp, con, seed = map(int, sys.argv[1:])
    with tempfile.TemporaryDirectory(dir=os.environ["ROOT"]) as tmp:
        engine = LLM(
            model=os.environ["MODEL"],
            tensor_parallel_size=tp,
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
                    "secondary_tiers": [{"type": "fs", "root_dir": tmp}],
                },
            },
        )
        rng = random.Random(seed)
        prompts = [
            {"prompt_token_ids": [20 + k] * 1537}
            for _ in range(4)
            for k in rng.sample(range(12), 12)
        ]
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        ids = []
        start = time.perf_counter()
        cpu = time.thread_time()
        for i in range(0, 48, con):
            results = engine.generate(prompts[i : i + con], params, use_tqdm=False)
            ids.extend([list(result.outputs[0].token_ids) for result in results])
        cpu = time.thread_time() - cpu
        wall = time.perf_counter() - start
        assert len(ids) == 48 and all(len(t) == 8 for t in ids)
        data = metrics()
        print("METRICS", data, flush=True)
        assert data["read_bytes"] > 0 and not data["promotion_job_failures"]
        if trial:
            assert data["promoted_chunks"] * 786432 == data["read_bytes"]
            assert data["loaded"] + data["evicted_unloaded"] == data["promoted_chunks"]
            assert data["loaded"] > 0
            assert data["chunk_repromotions"] <= data["evicted_unloaded"]
        else:
            assert not data["promoted_chunks"]
        print(
            "RESULT",
            json.dumps(
                {
                    "tp": tp,
                    "con": con,
                    "seed": seed,
                    "trial": trial,
                    "wall": wall,
                    "cpu": cpu,
                    "counts": data,
                    "ids": ids,
                }
            ),
            flush=True,
        )
        del engine


if __name__ == "__main__":
    main()
