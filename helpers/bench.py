"""Direct manager workloads. Use PYTHONPATH=trial and run from project root."""

import gc
import threading
from contextlib import contextmanager
from time import thread_time_ns

from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.tiering.base import ParentContext
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)

STEP = ScheduleEndContext((), (), ())
TRIGGER = StoreTrigger.ON_COMPUTE


@contextmanager
def fixture(size, mode, tiers=1):
    lock = threading.Lock()
    cpu = CPUPrimaryTierOffloadingManager(num_chunks=size, mmap_region=None)
    parent = ParentContext(lock, cpu.get_kv_memoryview())
    secondary = [
        ExampleSecondaryTierManager(None, parent, "example") for _ in range(tiers)
    ]
    manager = TieringOffloadingManager(lock, cpu, secondary)
    try:
        with lock:
            yield manager
    finally:
        manager.shutdown()


def keys(start, n):
    return [make_offload_key(i.to_bytes(16, "big"), 0) for i in range(start, start + n)]


def cycle(m, case, chunks, positions, ctx):
    m.on_new_request(ctx)
    transfers = ()
    if case == "store":
        output = m.prepare_store(chunks, positions, ctx, trigger=TRIGGER)
        assert output.keys_to_store == chunks
        transfers = [CompletedTransfer(chunks, positions, ctx, TRIGGER)]
    else:
        m.lookup(chunks, ctx)
        if case != "miss":
            assert m.commit_hits(chunks, positions, ctx) is not None
            if case in ("promote", "unread"):
                m.on_schedule_end(STEP)
                m.on_schedule_end(STEP)
            if case != "unread":
                m.prepare_load(chunks, positions, ctx)
                transfers = [CompletedTransfer(chunks, positions, ctx, None)]
    m.on_schedule_end(STEP)
    result = m.on_step_end(StepEndContext(transfers))
    m.on_request_finished(ctx)
    return result.stats


def timed(case, size, mode, reps):
    batches = [keys(0, size), keys(size, size)]
    positions = list(range(64, size * 64 + 1, 64))
    requests = [ReqContext(f"r{i}") for i in range(reps)]
    with fixture(size, mode) as m:
        if case in ("promote", "unread"):
            for batch in batches:
                m.secondary_tiers[0].chunks.update(dict.fromkeys(batch, True))
        if case == "resident":
            cycle(m, "store", batches[0], positions, ReqContext("seed"))
            batches[1] = batches[0]
        gc.disable()
        try:
            start = thread_time_ns()
            for i, ctx in enumerate(requests):
                cycle(m, case, batches[i % 2], positions, ctx)
            ns = thread_time_ns() - start
        finally:
            gc.enable()
        return ns / reps
