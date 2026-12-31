"""Scheduler replay based on the upstream test_tiering_promotions fixture."""

import hashlib
import random
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import hf_hub_download
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    create_worker_offload_region,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_offload.cpu import shared_offload_region as region

BS, ROW = 64, 786432
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def config():
    config_file = hf_hub_download(
        "Qwen/Qwen2.5-0.5B-Instruct", "config.json", revision=REVISION, token=False
    )
    cfg = create_vllm_config(
        model=str(Path(config_file).parent),
        block_size=BS,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 24000000,
            "secondary_tiers": [{"type": "example"}],
        },
    )
    cfg.scheduler_config.async_scheduling = False
    return cfg


def replay(
    cfg,
    backend,
    capacity,
    concurrency,
    seed,
    mode,
    gpu=48,
    delay_ms=0,
    prompts=12,
    rounds=4,
    chunks=24,
    timing=False,
):
    with (
        tempfile.TemporaryDirectory(dir="helpers") as tmp,
        patch.object(region, "SHM_PATH", str(Path(tmp).resolve())),
    ):
        tier = {"type": backend}
        if backend == "fs":
            tier.update(
                root_dir=str(Path(tmp).resolve() / "cache"),
                n_read_threads=2,
                n_write_threads=2,
            )
        cfg.kv_transfer_config.kv_connector_extra_config.update(
            cpu_bytes_to_use=24000000 if capacity == 30 else capacity * ROW,
            secondary_tiers=[tier],
        )
        cache = KVCacheConfig(
            num_blocks=gpu,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(
                    [f"layer{i}" for i in range(24)],
                    AttentionSpec(
                        block_size=BS,
                        num_kv_heads=2,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                )
            ],
        )
        worker = create_worker_offload_region(cfg, cache)
        try:
            scheduler = create_scheduler(cfg, num_blocks=gpu, kv_cache_config=cache)
            try:
                m = scheduler.connector.connector_scheduler.manager
                assert m.primary_tier._num_chunks == capacity, (
                    m.primary_tier._num_chunks
                )
                assert m._metrics._primary_chunk_size == ROW, (
                    m._metrics._primary_chunk_size
                )
                rng = random.Random(seed)
                order = [
                    k
                    for _ in range(rounds)
                    for k in rng.sample(range(1, prompts + 1), prompts)
                ]
                requests = {}
                steps = submitted = done = 0
                schedule_hash = hashlib.sha256()
                jobs = Counter()
                thread_ns = 0
                while submitted < len(order) or scheduler.has_requests():
                    while submitted < len(order) and submitted - done < concurrency:
                        # Each prefix has fixed token IDs, but each request a fresh id.
                        req = create_request(
                            request_id=order[submitted],
                            num_tokens=chunks * BS + 1,
                            block_size=BS,
                            max_tokens=8,
                        )
                        req.request_id = f"r{submitted}"
                        requests[req.request_id] = req
                        scheduler.add_request(req)
                        submitted += 1
                    steps += 1
                    assert steps < 5000, (submitted, done, steps)
                    start = time.thread_time_ns()
                    output = scheduler.schedule()
                    thread_ns += time.thread_time_ns() - start
                    meta = output.kv_connector_metadata
                    jobs["loads"] += len(meta.load_jobs)
                    jobs["stores"] += len(meta.store_jobs)
                    scheduled = output.num_scheduled_tokens
                    jobs["model_tokens"] += sum(scheduled.values())
                    schedule_hash.update(
                        repr(
                            (
                                list(scheduled.items()),
                                sorted(meta.load_jobs),
                                sorted(meta.store_jobs),
                                [
                                    (r.req_id, r.num_computed_tokens)
                                    for r in output.scheduled_new_reqs
                                ],
                            )
                        ).encode()
                    )
                    finished = {j.req_id for j in meta.load_jobs.values() if not j.sync}
                    worker_meta = OffloadingWorkerMetadata(
                        completed_jobs=dict.fromkeys(
                            [*meta.load_jobs, *meta.store_jobs], 1
                        )
                    )
                    if delay_ms:
                        time.sleep(delay_ms / 1000)
                    records = create_model_runner_output(
                        [requests[k] for k in scheduled],
                        finished_recving=finished or None,
                        kv_connector_worker_meta=worker_meta,
                    )
                    start = time.thread_time_ns()
                    scheduler.update_from_output(output, records)
                    thread_ns += time.thread_time_ns() - start
                    done = sum(r.is_finished() for r in requests.values())
                assert done == len(order)
                assert all(len(r.output_token_ids) == 8 for r in requests.values())
                assert not m._jobs
                if timing:
                    return dict(
                        backend=backend,
                        capacity=capacity,
                        concurrency=concurrency,
                        seed=seed,
                        mode=mode,
                        gpu=gpu,
                        steps=steps,
                        requests=done,
                        trace=schedule_hash.hexdigest(),
                        ns=thread_ns,
                        **jobs,
                    )
            finally:
                scheduler.shutdown()
        finally:
            worker.cleanup()
