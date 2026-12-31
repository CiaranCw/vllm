"""Pair two persistent workers using different checkouts and the same workload."""

import gc
import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path
from time import thread_time_ns


def cpu_stores(bench, size, reps=160):
    from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

    m = CPUOffloadingManager(num_chunks=size)
    batches = [bench.keys(0, size), bench.keys(size, size)]
    positions = list(range(64, size * 64 + 1, 64))
    requests = [bench.ReqContext(f"s{i}") for i in range(reps)]
    gc.disable()
    try:
        start = thread_time_ns()
        for i, ctx in enumerate(requests):
            bench.cycle(m, "store", batches[i % 2], positions, ctx)
        ns = thread_time_ns() - start
    finally:
        gc.enable()
        m.shutdown()
    return ns / reps


def worker():
    import replay
    from vllm.v1.kv_offload.tiering import manager
    from vllm.v1.kv_offload.tiering.base import TieringOffloadingMetrics

    import bench

    assert Path(manager.__file__).is_relative_to(Path(os.environ["TREE"]))
    expected = os.environ["IS_TRIAL"] == "1"
    assert hasattr(TieringOffloadingMetrics, "PROMOTED_CHUNK_EVICTIONS") == expected
    cfg = replay.config()
    for line in sys.stdin:
        case, size, rep = json.loads(line)
        if case == "schedule":
            row = replay.replay(cfg, "example", 30, size, rep, "main", timing=True)
            result = (row["ns"] / row["requests"], row["trace"])
        elif case == "cpu_store":
            result = (cpu_stores(bench, size), "")
        else:
            result = (
                bench.timed(case, size, "main", {1: 400, 24: 130, 128: 32}[size]),
                "",
            )
        print("SAMPLE", json.dumps(result), flush=True)


def sample(proc, query):
    proc.stdin.write(json.dumps(query) + "\n")
    proc.stdin.flush()
    for line in proc.stdout:
        if line.startswith("SAMPLE "):
            return json.loads(line[7:])
    raise RuntimeError(proc.wait())


def run(n, reverse=False, control=False):
    rng = random.Random(67052 + reverse)
    workers = {}
    try:
        paths = [
            ("main", "main"),
            ("trial", "main" if control else "trial"),
        ]
        for name, checkout in reversed(paths) if reverse else paths:
            root = Path(checkout).resolve()
            env = dict(
                os.environ,
                VLLM_TARGET_DEVICE="cpu",
                HF_HUB_OFFLINE="1",
                PYTHONPATH=str(root),
                TREE=str(root),
                IS_TRIAL=str(int(checkout == "trial")),
                PYTHONHASHSEED="0",
                OMP_NUM_THREADS="1",
                VLLM_LOGGING_LEVEL="ERROR",
                PYTHONDONTWRITEBYTECODE="1",
            )
            workers[name] = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import os,sys,runpy; "
                        "sys.path.insert(0,'helpers'); "
                        "runpy.run_path('bench.py')['worker']()"
                    ),
                ],
                env=env,
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
        cases = [
            (case, size)
            for case in ("miss", "store", "resident", "promote", "unread")
            for size in (1, 24, 128)
        ] + [("schedule", 1), ("schedule", 6), ("cpu_store", 24)]
        if "--extra" in sys.argv:
            cases = [
                ("cpu_store", 24),
                ("store", 24),
                ("promote", 24),
                ("unread", 24),
                ("schedule", 6),
            ]
        for case, size in cases:
            for rep in range(-2, n):
                order = list(workers)
                rng.shuffle(order)
                r = {k: sample(workers[k], (case, size, rep)) for k in order}
                assert r["main"][1] == r["trial"][1], (case, size, rep, r)
                if rep >= 0:
                    print(
                        json.dumps(
                            {
                                "case": case,
                                "size": size,
                                "pair": rep,
                                "ns_per_request": {k: t[0] for k, t in r.items()},
                                "trace": r["main"][1],
                            }
                        ),
                        flush=True,
                    )
    finally:
        for p in workers.values():
            p.stdin.close()
            p.wait(timeout=60)


def summarize(filename):
    from collections import defaultdict

    grouped = defaultdict(list)
    for line in Path(filename).read_text().splitlines():
        row = json.loads(line)
        grouped[row["case"], row["size"]].append(row["ns_per_request"])
    for k, rows in grouped.items():
        rng = random.Random(67052)
        delta = [100 * (r["trial"] / r["main"] - 1) for r in rows]
        samples = sorted(
            statistics.median(rng.choices(delta, k=len(delta))) for _ in range(4000)
        )
        print(
            *k,
            len(rows),
            round(statistics.median(r["main"] for r in rows) / 1000, 3),
            round(statistics.median(r["trial"] - r["main"] for r in rows) / 1000, 3),
            *(
                round(x, 2)
                for x in [statistics.median(delta), samples[99], samples[3899]]
            ),
        )


if __name__ == "__main__":
    if sys.argv[1].isdigit():
        run(int(sys.argv[1]), "--reverse" in sys.argv, "--control" in sys.argv)
    else:
        summarize(sys.argv[1])
