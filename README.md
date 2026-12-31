# Reproduce promoted CPU eviction counts

This directory accompanies [vLLM PR #67052](https://github.com/vllm-project/vllm/pull/67052).
It checks `vllm:kv_offload_tiering_promoted_chunk_evictions_total{tier, ever_used}`
against CPU evictions. The requests use synthetic token IDs. The checks run
locally and do not require access to a serving endpoint.

| Entry point | Purpose |
| --- | --- |
| [run_tests.py](run_tests.py) | Run the offload suites with two upstream logging fixtures |
| [run_gpu.sh](run_gpu.sh) and [multi.py](multi.py) | Seed two FS tiers, compare two checkouts, swap tier order and vary batch size |
| [summarize.py](summarize.py) | Check output digests and counter identities, then summarize per-window data |
| [bench.py](bench.py) | Compare CPU thread time with [manager workloads](helpers/bench.py) and [scheduler replay](helpers/replay.py) |
| [memory.py](memory.py) | Measure record sizes and check tracker lifetime |
| [query.yaml](query.yaml) | Exercise the documented PromQL query on synthetic counters |

## Source revisions

Use Bash from a fresh copy of this directory. The runners expect `main` and
`trial` as sibling directories. The commands pin both commits and verify the candidate tree.

```bash
set -euo pipefail
export ROOT="$PWD" RUN="$PWD"
base=051b29b9ed79ed25ddad64805c4afecc90df9502
candidate=335c06363643135fa075e21451ff51fd1678a21a
expected_tree=ba157ff894082e6a1d7c0c3b2de8798369ecad34
checkout_source() {
  git init -q "$1"
  git -C "$1" fetch --quiet --no-tags --depth=1 "$3" "$2"
  git -C "$1" checkout --quiet --detach FETCH_HEAD
  test "$(git -C "$1" rev-parse HEAD)" = "$2"
}
checkout_source main "$base" https://github.com/vllm-project/vllm.git
checkout_source trial "$candidate" https://github.com/CiaranCw/vllm.git
test "$(git -C main rev-parse HEAD)" = "$base"
test "$(git -C trial rev-parse 'HEAD^{tree}')" = "$expected_tree"
```

## Linux GPU environment

The GPU runs used CPython 3.13.18, PyTorch 2.14.0+cu130,
2 × NVIDIA RTX PRO 5000 Blackwell (48 GB each) and `Qwen/Qwen2.5-0.5B-Instruct`.
Both checkouts used the same native extensions and bundled third-party modules from
the community wheel below. Run these commands on Linux x86-64 with `uv` and GNU
coreutils in the same shell. Use a clean checkout for each side.

```bash
uv venv --python 3.13.18 .venv
source .venv/bin/activate
wheel=https://wheels.vllm.ai/c314ea5e6cf09bdc389a86412c08f918126a1fa3/vllm-0.36.0rc1.dev1215%2Bgc314ea5e6-cp311-abi3-manylinux_2_28_x86_64.whl
uv pip install "$wheel" pytest pytest-asyncio
uv pip check
native="$(python -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm"
add_extensions() (
  set -e
  cd "$native"
  dest="$ROOT/$1/vllm"
  cp -an _version.py third_party vllm_flash_attn "$dest/"
  find . -name '*.so' -exec cp -n --parents -t "$dest" {} +
)
add_extensions main
add_extensions trial
```

## Linux offload tests

The launcher loads `caplog_vllm` and `temporary_enable_log_propagate`
from each checkout's `tests/conftest.py` without loading the global model
fixtures. Cache the configuration first, then run the two suites offline.

```bash
opt_config="$(hf download facebook/opt-125m config.json)"
test "$(basename "$(dirname "$opt_config")")" = 27dcfa74d334bc871f3234de431e71c6eeba5dd6
for side in main trial; do
  (
    cd "$ROOT/$side"
    HF_HUB_OFFLINE=1 PYTHONPATH="$PWD" python "$RUN/run_tests.py" --disable-warnings \
      tests/v1/kv_offload/tiering/test_tiering_offloading.py \
      tests/v1/kv_offload/tiering/test_metrics.py \
      tests/v1/kv_offload/cpu/test_manager.py \
      tests/v1/kv_connector/unit/offloading_connector/test_metrics.py \
      tests/v1/kv_connector/unit/offloading_connector/test_worker_metadata.py \
      tests/v1/kv_connector/unit/offloading_connector/test_tiering_promotions.py \
      tests/v1/kv_connector/unit/offloading_connector/test_scheduler.py \
      tests/v1/kv_offload/tiering/test_tier_poll_thread.py \
      tests/v1/kv_offload/tiering/test_backpressure.py \
      tests/v1/kv_offload/test_factory.py \
      tests/v1/kv_connector/unit/offloading_connector/test_config.py \
      tests/v1/kv_offload/cpu/policies \
      tests/v1/kv_offload/cpu/test_retention.py
  )
done
```

## GPU workloads

Run from the scripts directory. Start with empty output directories by
using a fresh workspace. The driver creates `writer`, `A`, `B` and `gpu`.
It needs a filesystem supporting hard links. The measured FS tiers are
read-only. Cache the public model before disconnecting from the network.

```bash
export MODEL=Qwen/Qwen2.5-0.5B-Instruct
bash run_gpu.sh
python summarize.py gpu
```

- The writer creates two disjoint sets of 12 prefixes with 24 chunks each.
  Each process uses TP=2, 48 GPU blocks, 64 tokens per block and eager
  execution. The writer uses a 96 MB CPU tier and the readers use 24 MB.
- A window resets the GPU and CPU caches, replays 12 prompts from each
  source and ends with three cold prompts. Each prompt has 1,537 input
  tokens and eight greedy output tokens. The cold prompts displace the
  promoted copies. Seed −1 warms each configuration and is excluded.
- The four comparison engines run in candidate, base, base, candidate order.
  Match windows by seed and batch sizes. A fifth reader reverses the tier
  order. The final reader rotates six batch combinations across six seeds.
  Changing the group size changes the requests submitted together, leaving
  `max_num_seqs` at its default.
- Timing sums the generate calls, excluding engine startup, cache resets,
  metric collection and output checks. Each window records the digest of
  all output token IDs sorted by request key. Variability includes scheduler
  decisions, FS access and engine order.
- For each source, the two eviction labels should add up to the slots read.
  Here one physical slot is 786,432 bytes. The slots with demand times 64
  should equal external prompt tokens. These checks rely on one request
  per prefix and full displacement in this workload. They do not apply
  to arbitrary traffic, reuse across requests or measurements spanning resets.

## CPU and memory

Use a separate copy of the source setup and a shared `.venv` with the
appropriate PyTorch, vLLM and test dependencies for your platform.
Use CPython 3.13.18 to match the measurements. Download the configuration
before the workers start in offline mode.

```bash
source .venv/bin/activate
hf download Qwen/Qwen2.5-0.5B-Instruct config.json --revision 7ae557604adf67be50417f59c2c2f167def9a775
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1
python bench.py 32 > ab.jsonl
python bench.py 32 --control > aa.jsonl
python bench.py 32 --reverse > ba.jsonl
python bench.py 32 --extra --reverse > revba.jsonl
python bench.py 32 --extra --control --reverse > revaa.jsonl
python bench.py 32 --extra > revab.jsonl
python bench.py <(cat ab.jsonl ba.jsonl)
python bench.py aa.jsonl
python bench.py <(cat revba.jsonl revab.jsonl)
python bench.py revaa.jsonl
for side in main trial; do
  (cd "$side" && PYTHONPATH="$PWD" VLLM_TARGET_DEVICE=cpu python "$RUN/memory.py" "$side")
done
```

Two independent processes interleave identical inputs after two warmups
per case. `--reverse` reverses worker startup and changes the interleaving
seed. `--control` runs two base workers. `--extra` repeats five cases.
The scheduler is real and worker completions are simulated. The driver
checks scheduling traces and times only scheduling and output processing
in the scheduler replay. The summary prints the case, size, pair count,
median base µs, median difference in µs, median percentage change and
a 95% paired percentile interval from 4,000 resamples.

The memory check measures 100,000 residency records with a shared integer
ID to isolate object size. It excludes KV tensors and policy structures.
It also creates 1,000 two-tier trackers, drains stats on each and counts
weak references still alive after a collection. This measures object lifetime
when an application repeatedly creates and destroys trackers.

The query check is independent of Python and the source checkouts.

```bash
promtool test rules query.yaml
```
