#!/usr/bin/env bash
# ==============================================================================
# Unified Official Inkling + Multi-Turn Agentic Benchmark Suite for Loop-2D
# ==============================================================================
# Evaluates any Loop-2D NVFP4 checkpoint (or Stock + surgical attnres_2d_extra.pt
# cartridge) via `python -m loop2d.vllm_serve` under the exact audited protocols:
#   1. official_single : GPQA-Diamond, GraphWalks BFS 256K, MRCR v2 8n 256K-512K (top_p=1.0, avg@4)
#   2. bfcl_v4         : BFCL v4 Full 4-Split Multi-Turn Tool Calling (N=800, T=0.001, APC ON)
#   3. tau2_bench      : tau2-bench v2 Airline/Retail/Telecom (N=278, Fixed Mini-3p User Sim, APC ON)
#   4. swebench        : SWE-bench Verified (N=155, APC ON, two-sided gold-patch verified)
#   5. browsecomp      : BrowseComp-Plus (N=830, BM25 + blind Qwen3-32B-FP8 judge, APC ON)
# ==============================================================================
set -euo pipefail
mkdir -p /dev/shm/tmp && export TMPDIR=/dev/shm/tmp
ulimit -n 65536 2>/dev/null || ulimit -n 16384 2>/dev/null || true

SUITE="${1:?Usage: $0 <official_single|bfcl_v4|tau2_bench|swebench|browsecomp> <LABEL> <MODEL_DIR> <PASSES> [EXTRA_PT] [PLUGIN_MODE:min|full|stock] [PF_PASSES]}"
LABEL="${2:?Missing LABEL}"
MODEL_DIR="${3:?Missing MODEL_DIR}"
PASSES="${4:?Missing PASSES}"
EXTRA_PT="${5:-}"
PLUGIN_MODE="${6:-full}"
PF_PASSES="${7:-2}"
# Multi-turn agentic (<tool_response>) and 256K-512K long-context prefills are 85-99% prefill tokens:
# PF=1 leaves h_carry=0 (K=1 cold OOD KV cache) on every tool schema & <tool_response>, whereas PF=2
# warms h_carry=H_{t-1}^{(0)} across 100% of prefill/APC tokens with 0.0% penalty to decode tok/s!
if [ "$PLUGIN_MODE" != "stock" ] && [ "${LOOP2D_FORCE_PF1:-0}" != "1" ] && [ "$PF_PASSES" -lt 2 ]; then
  PF_PASSES=2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_PY="${VLLM_PY:-/dev/shm/vllm-venv/bin/python}"
INKLING_ROOT="${INKLING_ROOT:-/dev/shm/inkling}"
OUT_ROOT="${OUT_ROOT:-/dev/shm/loop2d/runs/authoritative_evals}"
export PYTHONPATH="${INKLING_ROOT}/code:${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$OUT_ROOT/$SUITE/$LABEL" "$OUT_ROOT/vllm_logs"

SRV_PIDS=()

clean_ports() {
  local g_list="$1"
  for p in "${SRV_PIDS[@]:-}"; do kill -9 "$p" 2>/dev/null || true; done
  SRV_PIDS=()
  for g in $g_list; do
    for p in $(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d " "); do
      kill -9 "$p" 2>/dev/null || true
    done
  done
  for _ in $(seq 1 40); do
    local maxu=0
    for g in $g_list; do
      local u
      u=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d " ")
      [ "${u:-0}" -gt "$maxu" ] && maxu="$u"
    done
    [ "$maxu" -lt 600 ] && return 0
    sleep 2
  done
}

start_loop2d_replicas() {
  local g_list="$1" max_len="$2" gpu_util="$3" apc="$4"
  local plug_flags=()
  if [ "$PLUGIN_MODE" = "stock" ]; then
    plug_flags+=(--stock)
  elif [ "$PLUGIN_MODE" = "min" ]; then
    plug_flags+=(--minimal-plugin)
  fi
  if [ -n "$EXTRA_PT" ] && [ "$EXTRA_PT" != "none" ]; then
    plug_flags+=(--extra "$EXTRA_PT")
  fi
  [ "$apc" = "1" ] && plug_flags+=(--enable-prefix-caching)

  for g in $g_list; do
    local port=$((8000 + g))
    CUDA_VISIBLE_DEVICES="$g" "$VLLM_PY" -m loop2d.vllm_serve \
      --model "$MODEL_DIR" --loop-passes "$PASSES" --prefill-passes "$PF_PASSES" \
      --port "$port" --max-model-len "$max_len" --gpu-memory-utilization "$gpu_util" \
      "${plug_flags[@]}" > "$OUT_ROOT/vllm_logs/${SUITE}_${LABEL}_gpu${g}.log" 2>&1 &
    SRV_PIDS+=($!)
    sleep 1.2
  done

  for g in $g_list; do
    local port=$((8000 + g))
    local ok=0
    for _ in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        echo "[$(date +%H:%M:%S)] ${SUITE}/${LABEL} GPU ${g} (port ${port}) READY"
        ok=1
        break
      fi
      sleep 2
    done
    if [ "$ok" = "0" ]; then
      echo "[$(date +%H:%M:%S)] Retrying vLLM startup on GPU ${g} (port ${port})..."
      clean_ports "$g"
      CUDA_VISIBLE_DEVICES="$g" "$VLLM_PY" -m loop2d.vllm_serve \
        --model "$MODEL_DIR" --loop-passes "$PASSES" --prefill-passes "$PF_PASSES" \
        --port "$port" --max-model-len "$max_len" --gpu-memory-utilization "$gpu_util" \
        "${plug_flags[@]}" >> "$OUT_ROOT/vllm_logs/${SUITE}_${LABEL}_gpu${g}.log" 2>&1 &
      SRV_PIDS+=($!)
      for _ in $(seq 1 180); do
        curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1 && break
        sleep 2
      done
    fi
    curl -sf "http://127.0.0.1:${port}/health" >/dev/null
  done
}

URLS_8="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006 http://127.0.0.1:8007"
URLS_7="http://127.0.0.1:8000 http://127.0.0.1:8001 http://127.0.0.1:8002 http://127.0.0.1:8003 http://127.0.0.1:8004 http://127.0.0.1:8005 http://127.0.0.1:8006"

case "$SUITE" in
  official_single)
    clean_ports "0 1 2 3 4 5 6 7"
    start_loop2d_replicas "0 1 2 3 4 5 6 7" 655360 0.92 0
    "$VLLM_PY" -u -m inkling.eval_vllm \
      --urls $URLS_8 --model "$MODEL_DIR" \
      --data "$INKLING_ROOT/data/eval_official_exact" \
      --output "$OUT_ROOT/official_single/$LABEL" \
      --benches gpqa_diamond_high graphwalks_bfs_256k mrcr_8n_256k_512k \
      --n-samples 4 --temperature 1.0 --top-p 1.0 --concurrency 32 --seed 42 \
      --max-new-tokens-map "graphwalks_bfs_256k=196608,gpqa_diamond_high=131072,mrcr_8n_256k_512k=131072"
    clean_ports "0 1 2 3 4 5 6 7"
    ;;

  bfcl_v4)
    clean_ports "0 1 2 3 4 5 6 7"
    start_loop2d_replicas "0 1 2 3 4 5 6 7" 131072 0.90 1
    "$VLLM_PY" -u -m inkling.eval_bfcl_multiturn \
      --urls $URLS_8 --model "$MODEL_DIR" --bfcl-root "$INKLING_ROOT/bfcl_v4" \
      --output "$OUT_ROOT/bfcl_v4/$LABEL" \
      --splits multi_turn_base multi_turn_long_context multi_turn_miss_func multi_turn_miss_param \
      --reasoning-effort high --max-tokens-per-step 8192 --max-steps-per-turn 20 \
      --max-context-tokens 131072 --n-samples 1 --concurrency 32 \
      --temperature 0.001 --top-p 1.0 --seed 42
    clean_ports "0 1 2 3 4 5 6 7"
    ;;

  tau2_bench)
    clean_ports "0 1 2 3 4 5 6"
    if ! curl -sf "http://127.0.0.1:8007/health" >/dev/null 2>&1; then
      clean_ports "7"
      CUDA_VISIBLE_DEVICES=7 "$VLLM_PY" -m loop2d.vllm_serve \
        --model "$INKLING_ROOT/model" --stock --loop-passes 0 --enable-prefix-caching \
        --port 8007 --max-model-len 131072 --gpu-memory-utilization 0.92 \
        > "$OUT_ROOT/vllm_logs/tau2_fixed_user_sim_gpu7.log" 2>&1 &
      for _ in $(seq 1 240); do
        curl -sf "http://127.0.0.1:8007/health" >/dev/null 2>&1 && break
        sleep 2
      done
    fi
    start_loop2d_replicas "0 1 2 3 4 5 6" 131072 0.90 1
    "$INKLING_ROOT/tau2_venv/bin/python" -u -m inkling.eval_tau2_bench \
      --agent-urls $URLS_7 --agent-model "$MODEL_DIR" \
      --user-url "http://127.0.0.1:8007" --user-model "$INKLING_ROOT/model" \
      --output "$OUT_ROOT/tau2_bench/$LABEL" \
      --domains airline retail telecom --split base \
      --reasoning-effort high --user-effort low \
      --max-steps 200 --max-tokens-per-step 8192 --max-context-tokens 131072 \
      --temperature 1.0 --top-p 1.0 --seed 300 --concurrency 21
    clean_ports "0 1 2 3 4 5 6"
    ;;

  swebench)
    clean_ports "0 1 2 3 4 5 6 7"
    start_loop2d_replicas "0 1 2 3 4 5 6 7" 262144 0.92 1
    "$VLLM_PY" -u -m inkling.eval_swebench_verified \
      --urls $URLS_8 --model "$MODEL_DIR" \
      --output "$OUT_ROOT/swebench/$LABEL" \
      --reasoning-effort high --max-steps 200 \
      --max-tokens-per-step 16384 --max-context-tokens 245760 \
      --n-samples 1 --concurrency 24 --limit 155 \
      --temperature 1.0 --top-p 1.0 --seed 42
    clean_ports "0 1 2 3 4 5 6 7"
    ;;

  browsecomp)
    clean_ports "0 1 2 3 4 5 6 7"
    start_loop2d_replicas "0 1 2 3 4 5 6 7" 262144 0.92 1
    "$INKLING_ROOT/bc_venv/bin/python" -u -m inkling.eval_browsecomp_plus \
      --bc-root "$INKLING_ROOT/browsecomp_plus" \
      --urls $URLS_8 --model "$MODEL_DIR" \
      --output "$OUT_ROOT/browsecomp/$LABEL" \
      --reasoning-effort high --max-steps 100 --max-tokens-per-step 16384 --max-context-tokens 245760 \
      --temperature 1.0 --top-p 1.0 --seed 42 --concurrency 32 --limit 830
    clean_ports "0 1 2 3 4 5 6 7"
    ;;

  *)
    echo "Unknown suite: $SUITE" >&2
    exit 1
    ;;
esac
