"""Measure the residency records separately from KV tensors and policy indexes."""

import gc
import json
import sys
import threading
import tracemalloc
import weakref
from pathlib import Path

from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.tiering.base import ParentContext, TieringOffloadingMetrics
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.metrics import TieringMetricsTracker


def measure(factory, n=100_000):
    gc.collect()
    tracemalloc.start()
    records = [factory(0, 1) for _ in range(n)]
    live = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    assert not any(gc.is_tracked(r) for r in records)
    if hasattr(records[0], "on_evict"):
        assert all(r.on_evict is records[0].on_evict for r in records)
        assert not gc.is_tracked(records[0].on_evict)
    return {"one": sys.getsizeof(records[0]), "live": live, "n": n}


def retained_trackers(n=1000):
    """Count live trackers after dropping all explicit owners."""
    refs = []
    for _ in range(n):
        tracker = TieringMetricsTracker(["fs", "fs"], 30, 786432)
        tracker.take_stats()
        refs.append(weakref.ref(tracker))
    del tracker
    gc.collect()
    return {"created": n, "alive": sum(ref() is not None for ref in refs)}


def main():
    assert (
        Path(sys.modules[ChunkStatus.__module__].__file__)
        .resolve()
        .is_relative_to(Path.cwd())
    )
    trial = hasattr(TieringOffloadingMetrics, "PROMOTED_CHUNK_EVICTIONS")
    assert sys.argv[1] in {"main", "trial"}
    assert trial == (sys.argv[1] == "trial")
    lock = threading.Lock()
    primary = CPUPrimaryTierOffloadingManager(num_chunks=32, mmap_region=None)
    parent = ParentContext(lock, primary.get_kv_memoryview())
    tiers = [ExampleSecondaryTierManager(None, parent, "example") for _ in range(2)]
    m = TieringOffloadingManager(lock, primary, tiers)
    try:
        if trial:
            defaults = CPUOffloadingManager._prepare_store.__kwdefaults__
            assert defaults["chunk_factory"] is ChunkStatus
            factory = m._promotion_chunk_factories[0]
            assert (
                factory(0, 1).on_evict
                is not m._promotion_chunk_factories[1](1, 1).on_evict
            )
        else:
            factory = ChunkStatus
        print(
            json.dumps(
                {
                    "ordinary": measure(ChunkStatus),
                    "promoted": measure(factory),
                    "trackers": retained_trackers(),
                }
            )
        )
    finally:
        m.shutdown()


if __name__ == "__main__":
    main()
