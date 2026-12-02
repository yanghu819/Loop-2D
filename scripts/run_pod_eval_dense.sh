#!/usr/bin/env bash
# 8-GPU data-parallel shard launcher + aggregator for scripts/eval_dense_math.py
# Usage: bash scripts/run_pod_eval_dense.sh <ckpt> <tokenizer> <bench_dir> <out_dir> <benchmarks> <samples> [extra eval_dense_math args...]
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${PYTHON_BIN:-python3}"

CKPT="$1"
TOK="$2"
BENCH_DIR="$3"
OUT_DIR="$4"
BENCHES="$5"
SAMPLES="$6"
shift 6

mkdir -p "$OUT_DIR"
NGPUS="${NUM_GPUS:-8}"

pids=()
for ((r=0; r<NGPUS; r++)); do
  CUDA_VISIBLE_DEVICES="$r" "$PY" scripts/eval_dense_math.py \
    --ckpt "$CKPT" --tokenizer "$TOK" --bench-dir "$BENCH_DIR" \
    --benchmarks "$BENCHES" --samples "$SAMPLES" \
    --rank "$r" --world "$NGPUS" \
    --out "$OUT_DIR/rank${r}.json" "$@" > "$OUT_DIR/rank${r}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=$?
done
if [ "$rc" -ne 0 ]; then
  echo "[run_pod_eval_dense] ERROR: one or more shard workers failed (rc=$rc)" >&2
  tail -n 30 "$OUT_DIR"/rank*.log >&2 || true
  exit "$rc"
fi

"$PY" scripts/score_eval.py --arms "target=$OUT_DIR" --ref target --out "$OUT_DIR/summary.json"
