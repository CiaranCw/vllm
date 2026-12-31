# Reproduce the KV promotion measurements

These scripts accompany [vLLM PR #67052](https://github.com/vllm-project/vllm/pull/67052).
They compare community vLLM before and after adding the promotion counters.
The inputs are synthetic. No weights, output tokens or run logs are included.

| Entry point | What it checks |
| --- | --- |
| [run_tests.py](run_tests.py) | The offloading pytest suites with the two upstream logging fixtures |
| [gpu.py](gpu.py) | Fresh TP=2 engines, per-request token IDs, counters and elapsed time |
| [warm.py](warm.py) | Repeated rounds in one engine, output digests and recomputed tokens |
| [bench.py](bench.py) | Paired CPU thread time using the [manager](helpers/bench.py) and [scheduler](helpers/replay.py) |
| [query.yaml](query.yaml) | The documented PromQL ratio with missing and idle series |

## Prepare the checkouts

Start in a fresh copy of this directory. Use Bash and Git.
The names `main` and `trial` identify the base and candidate throughout the scripts.
The revisions below fix both trees even if the PR or upstream main moves.

```bash
export ROOT="$PWD" RUN="$PWD"
base=67984f11fcb851af104f67a1382d759c176c7a6a
candidate=014bada3b3a9c4d633d9b5a0403b3cf23bf4675b
checkout_source() {
  git init -q "$1" &&
    git -C "$1" fetch --quiet --no-tags --depth=1 "$2" "$3" &&
    git -C "$1" checkout --quiet --detach FETCH_HEAD &&
    test "$(git -C "$1" rev-parse HEAD)" = "$3"
}
checkout_source main https://github.com/vllm-project/vllm.git "$base"
checkout_source trial https://github.com/CiaranCw/vllm.git "$candidate"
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

### Offloading tests

Run from the scripts directory. The launcher loads the upstream logging
fixtures without importing unrelated global model fixtures. Configuration
tests also need the public `facebook/opt-125m` configuration.

```bash
for side in main trial; do
  (
    cd "$ROOT/$side" || exit 1
    PYTHONPATH="$PWD" python "$RUN/run_tests.py" --disable-warnings \
      tests/v1/kv_offload/tiering/{test_tiering_offloading,test_metrics}.py \
      tests/v1/kv_offload/cpu/test_manager.py \
      tests/v1/kv_connector/unit/offloading_connector/{test_metrics,test_worker_metadata,test_tiering_promotions,test_scheduler}.py \
      tests/v1/kv_offload/tiering/{test_tier_poll_thread,test_backpressure}.py \
      tests/v1/kv_offload/test_factory.py \
      tests/v1/kv_connector/unit/offloading_connector/test_config.py
  )
done
```

### Fresh engines

```bash
export ROOT="$PWD" RUN="$PWD" MODEL=Qwen/Qwen2.5-0.5B-Instruct
export CUDA_VISIBLE_DEVICES=0,1 VLLM_BATCH_INVARIANT=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0
export OMP_NUM_THREADS=1 PYTHONHASHSEED=0
for pair in "3 trial main" "3 main trial" "0 main trial" "1 trial main" "2 main trial"; do
  read -r seed first second <<< "$pair"
  for side in "$first" "$second"; do
    (cd "$ROOT/$side" && PYTHONPATH="$PWD" python "$RUN/gpu.py" 2 6 "$seed")
  done
done
```

Each process creates an offline engine and its own FS directory. Each run generates eight tokens for 48 synthetic requests in batches of six. The clock excludes engine construction. The wall-time change is computed per pair. The CPU value is parent-thread time.

Compare the `RESULT` JSON records by pair, including both runs with seed 3.
Compare `ids` in request order. For each candidate run check that `loaded` plus
`evicted_unloaded` equals `promoted_chunks`. Missing counts mean zero.
The relative time change is `100 * (trial_wall / main_wall - 1)` percent.
Cache activity and timing depend on the order of asynchronous completions.

### Warmed engines

The earlier warmed experiment used the preceding base commit. The following
commands create two **additional** trees under `warm-run` and copy just the
five changed Python files onto its candidate. Those files were unchanged
between the two base commits. Keep the same GPU environment as above.

```bash
(
  set -e
  older=dabe2a512f5d57022c129a61c67e48a7ddb8c6ad
  mkdir warm-run
  cd warm-run
  export ROOT="$PWD"
  checkout_source main https://github.com/vllm-project/vllm.git "$older"
  checkout_source trial https://github.com/vllm-project/vllm.git "$older"
  for file in vllm/v1/kv_offload/tiering/{base,manager,spec}.py \
      tests/v1/kv_connector/unit/offloading_connector/test_metrics.py \
      tests/v1/kv_offload/tiering/test_tiering_offloading.py; do
    cmp "main/$file" "$RUN/main/$file"
    cp "$RUN/trial/$file" "trial/$file"
  done
  add_extensions main
  add_extensions trial
  i=0
  for side in main trial trial main; do
    (cd "$side" && PYTHONPATH="$PWD" python "$RUN/warm.py" "$i")
    i=$((i+1))
  done
)
```

For each seed compare blocks 0 and 1, then 3 and 2, with the base first in
each comparison. Exclude seed −1, which warms each engine. Check output digests
and token counts separately.

## CPU replay and PromQL

Use the original `main` and `trial` trees. Run the CPU replay with a shared
`.venv` containing vLLM's dependencies and test dependencies for your platform.
The workers import each checkout directly. The scheduler is real and the worker
completions are simulated. Download the public model configuration before the
offline run. Run `python bench.py 1` first for a quick check of all 17 cases.

```bash
.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct config.json --revision 7ae557604adf67be50417f59c2c2f167def9a775
.venv/bin/python bench.py 32 > first.jsonl
.venv/bin/python bench.py 32 --reverse > second.jsonl
.venv/bin/python bench.py 32 --control > control.jsonl
.venv/bin/python bench.py <(cat first.jsonl second.jsonl)
.venv/bin/python bench.py control.jsonl
```

The summary reports the case, size, pair count, median base microseconds, median delta in microseconds, median percentage delta and a paired percentile interval from 4,000 resamples. The query test uses synthetic counter series and covers missing outcomes and tiers with no activity.

Run `promtool test rules query.yaml` separately with Prometheus 3.17.0.
This check only needs the YAML file.
