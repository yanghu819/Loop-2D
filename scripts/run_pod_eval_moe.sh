#!/usr/bin/env bash
# 8-GPU data-parallel shard launcher + aggregator for scripts/eval_looped_moe.py
# Usage: bash scripts/run_pod_eval_moe.sh <ckpt> <bench_dir> <out_dir> <mode> <loop_passes> <benchmarks> <samples> [extra eval_looped_moe args...]
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PY="${PYTHON_BIN:-python3}"

CKPT="$1"
BENCH_DIR="$2"
OUT_DIR="$3"
MODE="$4"
LPASSES="$5"
BENCHES="$6"
SAMPLES="$7"
shift 7

if [ -s "$OUT_DIR/summary.json" ]; then
  echo "[run_pod_eval_moe] SKIP $OUT_DIR (summary.json already complete)"
  exit 0
fi

mkdir -p "$OUT_DIR"
NGPUS="${NUM_GPUS:-8}"

for _w in $(seq 1 60); do
  [ -f "$CKPT/config.json" ] && break
  echo "[run_pod_eval_moe] waiting for checkpoint $CKPT ($_w/60)..."
  sleep 20
done

if [ "${RBA_PAGE_PREFETCH:-1}" = "1" ]; then
  t_pf0=$(date +%s)
  cat "$CKPT"/*.safetensors "$CKPT"/*.pt > /dev/null 2>&1 || true
  echo "[run_pod_eval_moe] RBA page-cache prefetch finished in $(($(date +%s) - t_pf0))s"
fi

pids=()
for ((r=0; r<NGPUS; r++)); do
  (
    sleep "$((r + 2))"
    for _att in 1 2 3; do
      if env CUDA_VISIBLE_DEVICES="$r" RANK="$r" WORLD_SIZE="$NGPUS" "$PY" scripts/eval_looped_moe.py \
        --ckpt "$CKPT" --bench-dir "$BENCH_DIR" --out-dir "$OUT_DIR" \
        --mode "$MODE" --loop-passes "$LPASSES" \
        --benchmarks "$BENCHES" --samples-per-prob "$SAMPLES" \
        --rank "$r" --world "$NGPUS" "$@"; then
        exit 0
      fi
      echo "[run_pod_eval_moe] rank=$r attempt=$_att/3 failed; retrying in 6s..." >&2
      sleep 6
    done
    exit 1
  ) > "$OUT_DIR/rank${r}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=$?
done
if [ "$rc" -ne 0 ]; then
  all_ok=1
  for ((r=0; r<NGPUS; r++)); do
    [ -s "$OUT_DIR/rank${r}.json" ] || all_ok=0
  done
  if [ "$all_ok" -eq 0 ]; then
    echo "[run_pod_eval_moe] ERROR: one or more shard workers failed (rc=$rc)" >&2
    tail -n 30 "$OUT_DIR"/rank*.log >&2 || true
    exit "$rc"
  fi
fi

"$PY" scripts/score_eval.py --arms "target=$OUT_DIR" --ref target --out "$OUT_DIR/summary.json"
