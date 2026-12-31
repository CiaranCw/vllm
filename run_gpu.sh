#!/usr/bin/env bash
# Run from a clean parent directory with main/ and trial/ as described in README.md.
set -euo pipefail
RUN="$(cd "$(dirname "$0")" && pwd)"
export ROOT="$PWD"
export MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 VLLM_BATCH_INVARIANT=1
export VLLM_NO_USAGE_STATS=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=0,1
export VLLM_LOGGING_LEVEL=WARNING
unset LIMIT GPU_BLOCKS CROSSOVER
P="$(command -v python)"
[[ -d main/vllm && -d trial/vllm && ! -e writer && ! -e A && ! -e B ]]
mkdir gpu
engine() {
    local side="$1" mode="$2" size="$3" tag="$4"
    shift 4
    export RESULTS="$ROOT/gpu/$tag.jsonl"
    echo START "$tag"
    (cd "$ROOT/$side" && PYTHONPATH="$PWD" "$P" "$RUN/multi.py" "$mode" "$size" "$@")
    echo FINISH "$tag"
}
engine main seed 96 writer
i=0
for side in trial main main trial; do
    engine "$side" AB 24 "order$i" -1 0 1 2 3
    i=$((i+1))
done
engine trial BA 24 reversed -1 0 1 2 3
CROSSOVER=1 engine trial AB 24 cross -1 0 1 2 3 4 5
echo GPU_OK
