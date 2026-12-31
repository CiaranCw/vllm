"""Verify eviction accounting and report warmed, paired workload measurements."""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "gpu")
SLOT = 786432
DIGESTS = set()


def read(name, expected_side, mode="AB"):
    records = {}
    for line in (ROOT / f"{name}.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["side"] == expected_side and row["mode"] == mode
        assert (row["size"], row["gpu_blocks"]) == (24, 48)
        DIGESTS.add(row["digest"])
        s = Counter(row["stats"])
        assert (
            sum(
                s["tok_" + key]
                for key in ("local_compute", "local_cache_hit", "external_kv_transfer")
            )
            == 27 * 1537
        )
        for key in "AB":
            assert s["bytes_" + key] == s["read_" + key] * SLOT
            assert s["fail_" + key] == 0
            if expected_side == "trial":
                assert (
                    s[f"promoted_{key}_false"] + s[f"promoted_{key}_true"]
                    == s["read_" + key]
                )
        for used in ("true", "false"):
            n = sum(s[f"promoted_{key}_{used}"] for key in "AB")
            assert n <= s["ev_" + used]
            if expected_side == "main":
                assert n == 0
            elif used == "true":
                assert n * 64 == s["tok_external_kv_transfer"]
            s["p_" + used] = n
        if row["seed"] < 0:
            continue
        for source, size in (("A", row["ca"]), ("B", row["cb"])):
            s[f"unused_at_{size}"] += s[f"promoted_{source}_false"]
        row["stats"] = s
        key = (row["seed"], row["ca"], row["cb"])
        assert key not in records
        records[key] = row
    return records


def report(label, rows):
    totals = Counter()
    for r in rows:
        totals.update(r["stats"])
    print(
        label,
        "windows",
        len(rows),
        "CPU",
        totals["ev_true"],
        totals["ev_false"],
        "promoted",
        totals["p_true"],
        totals["p_false"],
        "unused by batch",
        *[totals[f"unused_at_{n}"] for n in (1, 2, 6)],
        "local tokens",
        totals["tok_local_compute"],
        "slots read",
        totals["read_A"] + totals["read_B"],
    )


def compare(label, pairs):
    deltas = [100 * (new["wall"] / old["wall"] - 1) for old, new in pairs]
    changed = sum(
        old["stats"]["tok_local_compute"] != new["stats"]["tok_local_compute"]
        for old, new in pairs
    )
    print(
        label,
        "pairs",
        len(pairs),
        "different compute",
        changed,
        "min/median/max %",
        *(round(x, 2) for x in (min(deltas), statistics.median(deltas), max(deltas))),
    )


def main():
    engines = [
        read(f"order{i}", side)
        for i, side in enumerate(("trial", "main", "main", "trial"))
    ]
    rev = read("reversed", "trial", "BA")
    keys = {(s, a, b) for s in range(4) for a, b in [(1, 6), (6, 1)]}
    assert all(r.keys() == keys for r in [*engines, rev])
    first = [(engines[1][k], engines[0][k]) for k in sorted(keys)]
    second = [(engines[2][k], engines[3][k]) for k in sorted(keys)]
    print("Count columns are physical slots, true first and false second.")
    compare("Trial first", first)
    compare("Main first", second)
    compare("Combined", first + second)
    report("AB", [t for _, t in first + second])
    report("BA", list(rev.values()))
    cross = read("cross", "trial")
    assert len(cross) == 36
    pairs = []
    for seed in range(6):
        for a, b in ((6, 1), (1, 6)):
            pairs.append((cross[seed, a, b], cross[seed, min(a, 2), min(b, 2)]))
    for size in (1, 2, 6):
        report(
            f"Crossover 1/{size}",
            [r for (_, a, b), r in cross.items() if sorted((a, b)) == [1, size]],
        )
    report("Crossover 6/6", [cross[s, 6, 6] for s in range(6)])
    compare("Batches 6 to 2", pairs)
    diff = [old["stats"]["p_false"] - new["stats"]["p_false"] for old, new in pairs]
    print(
        "Fewer, equal, more unused slots",
        sum(d > 0 for d in diff),
        diff.count(0),
        sum(d < 0 for d in diff),
    )
    assert len(DIGESTS) == 1
    print("All output digests matched.")


if __name__ == "__main__":
    main()
