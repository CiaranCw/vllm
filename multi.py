"""Paired, disjoint FS origins. Each process owns one real TP=2 engine."""

import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import vllm
import vllm._C
from prometheus_client import REGISTRY
from vllm import LLM, SamplingParams
from vllm.v1.kv_offload.tiering import base, manager

ROOT = Path(os.environ["ROOT"])
SIDE = Path.cwd().name
MODE = sys.argv[1]
SIZE = int(sys.argv[2])
SEEDS = list(map(int, sys.argv[3:]))
STRIDE = 786432
GEN = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
COUNTERS = {
    "vllm:kv_offload_tiering_read_bytes": "bytes",
    "vllm:kv_offload_tiering_promoted_chunk_evictions": "promoted",
    "vllm:kv_offload_tiering_promotion_job_failures": "fail",
    "vllm:kv_offload_tiering_promotion_allocation_failures": "alloc",
    "vllm:kv_offload_cpu_chunk_evictions": "ev",
    "vllm:kv_offload_tiering_chunk_hits": "hits",
    "vllm:prompt_tokens_by_source": "tok",
}


def counts():
    out = Counter()
    for family in REGISTRY.collect():
        if family.name not in COUNTERS:
            continue
        for s in family.samples:
            if not s.name.endswith("_total"):
                continue
            key = COUNTERS[family.name]
            labels = s.labels
            if "tier" in labels:
                tier, kind = labels["tier"].split(":", 1)
                if tier == "0":
                    continue
                assert kind == "fs" and 1 <= int(tier) <= len(MODE)
                key += "_" + MODE[int(tier) - 1]
            if "ever_used" in labels:
                key += "_" + labels["ever_used"]
            if "source" in labels:
                key += "_" + labels["source"]
            out[key] += int(s.value)
    return out


def build():
    for mod in (vllm, vllm._C, manager):
        assert Path(mod.__file__).resolve().is_relative_to(Path.cwd())
    assert hasattr(base.TieringOffloadingMetrics, "PROMOTED_CHUNK_EVICTIONS") == (
        SIDE == "trial"
    )
    assert torch.cuda.device_count() == 2
    tiers = [
        {"type": "fs", "root_dir": str(ROOT / k), "access_mode": "read"} for k in MODE
    ]
    if MODE == "seed":
        tiers = [{"type": "fs", "root_dir": str(ROOT / "writer")}]
    return LLM(
        model=os.environ["MODEL"],
        tensor_parallel_size=2,
        max_model_len=2048,
        block_size=64,
        enforce_eager=True,
        seed=0,
        num_gpu_blocks_override=int(os.environ.get("GPU_BLOCKS", "48")),
        **({"max_num_seqs": int(os.environ["LIMIT"])} if "LIMIT" in os.environ else {}),
        gpu_memory_utilization=0.35,
        disable_log_stats=False,
        kv_transfer_config={
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": SIZE * 1000000,
                "secondary_tiers": tiers,
            },
        },
    )


def prompt(k):
    return {"prompt_token_ids": [20 + k] * 1537}


def seed(e):
    writer = ROOT / "writer"
    seen = set()
    for j, group in enumerate("AB"):
        for k in range(j * 12, j * 12 + 12):
            e.generate([prompt(k)], GEN, use_tqdm=False)
        assert e.reset_prefix_cache(reset_connector=True)
        files = set(writer.rglob("*.bin"))
        added = files - seen
        print(
            "FILES", group, len(added), sum(p.stat().st_size for p in added), flush=True
        )
        assert len(added) == 12 * 24
        for f in sorted(added):
            dest = ROOT / group / f.relative_to(writer)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(f, dest)
        seen = files
    print("SEEDED", flush=True)


def measure(e, seed, ca, cb):
    assert e.reset_prefix_cache(reset_connector=True)
    rng = random.Random(seed)
    groups = [("A", 0, ca), ("B", 12, cb)]
    if seed % 2:
        groups.reverse()
    batches = []
    for name, start, con in groups:
        order = rng.sample(range(start, start + 12), 12)
        batches.extend((name, order[i : i + con]) for i in range(0, 12, con))
    # End with disjoint cold requests so the last source is not protected.
    batches += [("C", [50 + k]) for k in range(3)]
    before = counts()
    times = Counter()
    ids = {}
    for name, keys in batches:
        prompts = [prompt(k) for k in keys]
        t0 = time.perf_counter()
        outputs = e.generate(prompts, GEN, use_tqdm=False)
        times[name] += time.perf_counter() - t0
        for k, o in zip(keys, outputs, strict=True):
            ids[k] = list(o.outputs[0].token_ids)
            assert len(ids[k]) == 8
    assert len(ids) == 27
    delta = counts() - before
    for k in "AB":
        assert delta["bytes_" + k] % STRIDE == 0
        assert not delta["fail_" + k]
        delta["read_" + k] = delta["bytes_" + k] // STRIDE
    total = sum(
        delta[k]
        for k in (
            "tok_local_compute",
            "tok_local_cache_hit",
            "tok_external_kv_transfer",
        )
    )
    assert total == len(ids) * 1537, (total, delta)
    for used in ("false", "true"):
        promoted = sum(delta[f"promoted_{k}_{used}"] for k in "AB")
        assert promoted <= delta[f"ev_{used}"], delta
        if SIDE == "main":
            assert not promoted, delta
    if SIDE == "trial" and SIZE == 24:
        # Each prefix is requested once. Three cold prompts displace the last
        # source before reset, so all promoted slots should be accounted for.
        for k in "AB":
            assert (
                delta[f"promoted_{k}_true"] + delta[f"promoted_{k}_false"]
                == delta[f"read_{k}"]
            ), delta
        assert (
            sum(delta[f"promoted_{k}_true"] for k in "AB") * 64
            == delta["tok_external_kv_transfer"]
        ), delta
    digests = hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()
    row = {
        "gpu_blocks": int(os.environ.get("GPU_BLOCKS", "48")),
        "limit": os.environ.get("LIMIT"),
        "side": SIDE,
        "mode": MODE,
        "size": SIZE,
        "seed": seed,
        "ca": ca,
        "cb": cb,
        "seconds": times,
        "wall": sum(times.values()),
        "stats": delta,
        "digest": digests,
    }
    with open(os.environ["RESULTS"], "a") as f:
        print(json.dumps(row), file=f)
    print(
        "DONE",
        SIDE,
        MODE,
        SIZE,
        seed,
        ca,
        cb,
        delta["ev_false"],
        delta["promoted_A_false"],
        delta["promoted_B_false"],
        delta["promoted_A_true"],
        delta["promoted_B_true"],
        delta["read_A"],
        delta["read_B"],
        delta["tok_local_compute"],
        round(row["wall"], 3),
        flush=True,
    )


if __name__ == "__main__":
    e = build()
    if MODE == "seed":
        seed(e)
    else:
        for s in SEEDS:
            if os.environ.get("CROSSOVER"):
                cases = [(1, 6), (1, 2), (1, 1), (6, 1), (2, 1), (6, 6)]
                for ca, cb in cases[s:] + cases[:s]:
                    measure(e, s, ca, cb)
            else:
                measure(e, s, 1, 6)
                measure(e, s, 6, 1)
    del e
