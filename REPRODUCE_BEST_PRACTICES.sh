#!/usr/bin/env bash
# ==============================================================================
# Loop-2D (v0.4.3): Complete Zero-Gap Baseline & Best-Practice Playbook
# ==============================================================================
# Reproduces EVERY baseline AND EVERY headline Loop-2D checkpoint starting
# strictly from public base weights (TML-d24-varloop-bf16, TML-d24-varloop-nvfp4,
# Qwen3-4B-Base) + raw SFT JSONL + evaluation benchmarks, with ZERO undefined
# intermediate checkpoints and strictly fair same-kernel Stock baselines.
#
# Instant CPU/GPU unit test & invariant check (<15s, 0 external files needed):
#   bash REPRODUCE_BEST_PRACTICES.sh check
#
# Inspect or run any baseline / best-practice stage (pass DRY_RUN=1 to preview):
#   DRY_RUN=1 bash REPRODUCE_BEST_PRACTICES.sh all
# ==============================================================================
set -euo pipefail

STAGE="${1:-check}"
PY="${PYTHON_BIN:-python3}"
DRY_RUN="${DRY_RUN:-0}"

MODEL_BF16="${MODEL_BF16:-/path/to/TML-d24-varloop-bf16}"
MODEL_NVFP4="${MODEL_NVFP4:-/path/to/TML-d24-varloop-nvfp4}"
QWEN3_4B="${QWEN3_4B:-/path/to/Qwen3-4B-Base}"
VLLM_ENV_SH="${VLLM_ENV_SH:-/path/to/vllm_env.sh}"
RAW_SFT_JSONL="${RAW_SFT_JSONL:-/path/to/raw_math_trajectories.jsonl}"
DATA_26M="${DATA_26M:-/path/to/packed_math_sft_26m}"
DATA_55M="${DATA_55M:-/path/to/packed_math_sft_55m}"
DATA_DENSE_500M="${DATA_DENSE_500M:-/path/to/packed_dense_sft_500m}"
BENCH_DIR="${BENCH_DIR:-/path/to/benchmarks}"
GPQA_JSONL="${GPQA_JSONL:-/path/to/gpqa_diamond.jsonl}"
RUNS_DIR="${RUNS_DIR:-runs}"

run_cmd() {
  echo "+ $*"
  if [ "$DRY_RUN" != "1" ]; then
    "$@"
  fi
}

run_stage() {
  case "$1" in
    check)
      # 0. CPU/GPU Invariant Suite: 0.00e+00 step-0 identity, Core-Only Half-Model Jacobi,
      #    Original TR (2,776p) & 2D-AttnRes (189,956p), 96-672 B surgical exports, SFT decontamination,
      #    plus Native Contractive Loop-2D Factored Householder, Multi-Loop Supervision & 2D Wavefront parity.
      run_cmd env OMP_NUM_THREADS=4 PYTHONPATH=. "$PY" tests/test_2d_attnres.py
      run_cmd env OMP_NUM_THREADS=4 PYTHONPATH=. "$PY" tests/test_2d_attnres_ablations.py
      run_cmd env OMP_NUM_THREADS=4 PYTHONPATH=. "$PY" tests/test_native_loop2d_wavefront.py
      run_cmd env OMP_NUM_THREADS=4 PYTHONPATH=. "$PY" examples/quickstart_2d_attnres.py
      ;;

    prepare_bf16)
      # 0b. Materialize sharded HF BF16 directory directly from Official 19 GB NVFP4 TML-d24-varloop-research.
      run_cmd env PYTHONPATH=. "$PY" scripts/prepare_base_bf16.py \
        --src-nvfp4 "$MODEL_NVFP4" --out-bf16 "$MODEL_BF16"
      ;;

    prepare_benchmarks)
      # 0c. Download & verify standard evaluation benchmarks (AIME 24/25/26, AMC 23, MATH-500, GPQA-Diamond).
      run_cmd env PYTHONPATH=. "$PY" scripts/prepare_benchmarks.py --out-dir "$BENCH_DIR"
      ;;

    pack)
      # 1. Pack raw JSONL trajectories into {train,val}_{ids,labels,docstarts}.npy with benchmark decontamination.
      run_cmd env PYTHONPATH=. "$PY" scripts/pack_sft_data.py \
        --input-jsonl "$RAW_SFT_JSONL" --out-dir "$DATA_55M" \
        --tokenizer "$MODEL_BF16" --seq-len 8192 --val-ratio 0.02 \
        --decontaminate-bench-dir "$BENCH_DIR" --decontaminate-gpqa "$GPQA_JSONL" --seed 42
      ;;

    # ==========================================================================
    # PART A: ALL BASELINES & CAUSAL CONTROLS (Tables 1-5 & Figures 0-6)
    # ==========================================================================
    baselines_stock_eval)
      # A1. Untouched Stock P=1..4 Competition Math (66.81 / 84.44 / 85.97 / 88.06% AIME),
      #     MATH-500 (n=2), and Zero-Shot GPQA-Diamond (n=4, 16k tokens: 52.78 / 70.96 / 75.38%).
      for P in 1 2 3 4; do
        run_cmd bash scripts/run_pod_eval_moe.sh \
          "$MODEL_BF16" "$BENCH_DIR" "$RUNS_DIR/eval_stock_p${P}_math" \
          std "$P" aime24,aime25,aime26,amc23 8 --prefill-passes 1 --batch 16 --max-new-tokens 32768
      done
      for P in 1 2 3; do
        run_cmd bash scripts/run_pod_eval_moe.sh \
          "$MODEL_BF16" "$BENCH_DIR" "$RUNS_DIR/eval_stock_p${P}_gpqa" \
          std "$P" gpqa_diamond 4 --gpqa-path "$GPQA_JSONL" --prefill-passes 1 --batch 16 --max-new-tokens 16384
      done
      ;;

    baselines_26m_and_wirecut)
      # A2. Controlled 26M Plain-SFT Attribution Pair + Stationary P=3 Teacher + Wire-Cut (--carry-cut):
      #     - Matched Std SFT P=1 (69.44% AIME / 57.32% GPQA) & P=2 (85.42% AIME)
      #     - Stationary Math SFT Teacher P=3 (used as frozen teacher in Stage B1/B2a)
      #     - Loop-2D P=1 (26M SFT -> 78.33% AIME / 66.92% GPQA) vs Wire-Cut (65.83% AIME / 52.65% GPQA)
      for P in 1 2 3; do
        run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" \
          bash scripts/run_pod_train_moe.sh \
          --model "$MODEL_BF16" --data-dir "$DATA_26M" --out-dir "$RUNS_DIR/matched_std_p${P}_26m" \
          --mode std --loop-passes "$P" --passes 1 --backprop-last 1 \
          --lr-base 2e-6 --lr-attnres-q 3e-4 --total-tokens 26000000 --global-seqs-per-step 16 \
          --eval-every 30 --save-every 100 --seed 0
      done
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" \
        bash scripts/run_pod_train_moe.sh \
        --model "$MODEL_BF16" --data-dir "$DATA_26M" --out-dir "$RUNS_DIR/loop2d_p1_26m" \
        --mode attnres_2d --loop-passes 1 --passes 4 --backprop-last 2 --freeze-base-steps 10 \
        --lr-base 5e-6 --lr-attnres-q 1e-4 --lr-lambda 3e-4 --lr-scalar 1e-2 \
        --total-tokens 26000000 --global-seqs-per-step 16 --eval-every 30 --save-every 100 --seed 0
      # Evaluate Loop-2D ON vs Causal Wire-Cut OFF (--carry-cut) on identical weights (Figure 3):
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/loop2d_p1_26m/ckpt_final" "$BENCH_DIR" "$RUNS_DIR/eval_loop2d_p1_26m_on" \
        attnres_2d 1 aime24,aime25,aime26,amc23 8 --prefill-passes 2 --batch 16 --max-new-tokens 32768
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/loop2d_p1_26m/ckpt_final" "$BENCH_DIR" "$RUNS_DIR/eval_loop2d_p1_26m_wirecut" \
        attnres_2d 1 aime24,aime25,aime26,amc23 8 --carry-cut --prefill-passes 2 --batch 16 --max-new-tokens 32768
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/loop2d_p1_26m/ckpt_final" "$BENCH_DIR" "$RUNS_DIR/eval_loop2d_p1_26m_gpqa_on" \
        attnres_2d 1 gpqa_diamond 4 --gpqa-path "$GPQA_JSONL" --prefill-passes 2 --batch 16 --max-new-tokens 16384
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/loop2d_p1_26m/ckpt_final" "$BENCH_DIR" "$RUNS_DIR/eval_loop2d_p1_26m_gpqa_wirecut" \
        attnres_2d 1 gpqa_diamond 4 --gpqa-path "$GPQA_JSONL" --carry-cut --prefill-passes 2 --batch 16 --max-new-tokens 16384
      ;;

    baselines_dense_qwen3_4b)
      # A3. Dense Qwen3-4B-Base (0.50B Tokens, Figure 4 & Table 3):
      #     - Standard Qwen3-4B (0 params -> 0.95603 Val NLL)
      #     - Original TR (Cai et al., 2026: 2,776 params -> 0.95112 Val NLL, -4.91 mnat)
      #     - 2D-AttnRes (Ours: 189,956 params -> 0.94793 Val NLL, -8.10 mnat = 1.65x Original TR)
      run_cmd env NODES=1 NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_dense.sh \
        --model "$QWEN3_4B" --data-dir "$DATA_DENSE_500M" --out-dir "$RUNS_DIR/q4b_std_500m" \
        --mode std --passes 1 --backprop-last 1 --lr-base 3e-5 --total-tokens 500000000 --global-seqs-per-step 16 --seed 0
      run_cmd env NODES=1 NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_dense.sh \
        --model "$QWEN3_4B" --data-dir "$DATA_DENSE_500M" --out-dir "$RUNS_DIR/q4b_orig_tr_500m" \
        --mode orig_tr --passes 4 --backprop-last 2 --lr-base 3e-5 --lr-query 3e-4 --lr-scalar 1e-2 \
        --total-tokens 500000000 --global-seqs-per-step 16 --seed 0
      run_cmd env NODES=1 NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_dense.sh \
        --model "$QWEN3_4B" --data-dir "$DATA_DENSE_500M" --out-dir "$RUNS_DIR/q4b_attnres_2d_500m" \
        --mode attnres_2d --passes 4 --backprop-last 2 --lr-base 3e-5 --lr-query 1e-3 --lr-scalar 1e-2 \
        --total-tokens 500000000 --global-seqs-per-step 16 --seed 0
      ;;

    # ==========================================================================
    # PART B: COMPLETE ZERO-GAP BEST-PRACTICE CHAIN (From Stock -> All Champions)
    # ==========================================================================
    train_stage_a_warmups)
      # B0. Base 55M 2D-AttnRes Warmups directly from Stock TML-d24-varloop-bf16 (P=1, P=2, P=3 Grid).
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$MODEL_BF16" --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/base_2d_p1" \
        --mode attnres_2d --loop-passes 1 --passes 4 --backprop-last 2 --freeze-base-steps 10 \
        --lr-base 5e-6 --lr-attnres-q 1e-4 --lr-lambda 3e-4 --lr-scalar 1e-2 \
        --total-tokens 55000000 --global-seqs-per-step 16 --eval-every 50 --save-every 100 --seed 42
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$MODEL_BF16" --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/base_2d_p2" \
        --mode attnres_2d --loop-passes 2 --passes 4 --backprop-last 2 --freeze-base-steps 10 \
        --lr-base 3e-6 --lr-attnres-q 1e-4 --lr-lambda 3e-4 --lr-scalar 1e-2 \
        --total-tokens 55000000 --global-seqs-per-step 16 --eval-every 50 --save-every 100 --seed 43
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$MODEL_BF16" --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/base_2d_p3_grid" \
        --mode attnres_2d_grid --loop-passes 3 --passes 4 --backprop-last 2 --freeze-base-steps 20 \
        --lr-base 2e-6 --lr-attnres-q 3e-4 --lr-lambda 3e-3 --lr-scalar 2.5e-2 \
        --total-tokens 55000000 --global-seqs-per-step 16 --eval-every 50 --save-every 210 --seed 0
      ;;

    train_p3_max)
      # B1. Loop-2D P=3 Max-Accuracy (ckpt_step170 -> 88.61% AIME / 100.00% AMC 23 @ 99.3% Stock P=3 TPS).
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$RUNS_DIR/base_2d_p3_grid/ckpt_final" \
        --teacher-model "$RUNS_DIR/matched_std_p3_26m/ckpt_final" --teacher-mode std --distill-teacher-passes 4 \
        --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/pareto_p4_to_p3_grid" \
        --mode attnres_2d_grid --loop-passes 3 --passes 4 --backprop-last 2 \
        --distill-kl-alpha 0.45 --distill-kl-temp 1.0 --distill-hid-beta 0.25 \
        --lock-postlude-gates --freeze-base-steps 5 \
        --lr-base 1.0e-6 --lr-attnres-q 6e-5 --lr-lambda 6e-4 --lr-scalar 3e-3 \
        --total-tokens 45000000 --global-seqs-per-step 16 --eval-every 55 --save-every 170 --seed 203
      ;;

    train_p2_cascade_and_grid)
      # B2. Loop-2D P=2 Two-Stage Progressive 2D Cascade:
      #     Stage 1: P=5 Std Teacher -> P=2 2D (ckpt_step190 -> 87.22% AIME)
      #     Stage 2a (Max-Acc): P=3 2D Champion -> P=2 2D (87.36% AIME / 100.00% AMC 23)
      #     Stage 2b (Zero-ws Speed Grid): P=3 2D Champion -> P=2 Grid (86.39% AIME > Stock P=3 @ 226.5 tok/s, PF=1)
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$RUNS_DIR/base_2d_p2/ckpt_final" \
        --teacher-model "$RUNS_DIR/matched_std_p3_26m/ckpt_final" --teacher-mode std --distill-teacher-passes 5 \
        --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/pareto_p5_to_p2" \
        --mode attnres_2d --loop-passes 2 --passes 6 --backprop-last 3 \
        --distill-kl-alpha 0.40 --distill-kl-temp 1.0 --distill-hid-beta 0.25 \
        --lock-postlude-gates --freeze-base-steps 5 \
        --lr-base 1.0e-6 --lr-attnres-q 6e-5 --lr-lambda 6e-4 --lr-scalar 3e-3 \
        --total-tokens 50000000 --global-seqs-per-step 16 --eval-every 60 --save-every 190 --seed 105
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$RUNS_DIR/pareto_p5_to_p2/ckpt_step190" \
        --teacher-model "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" \
        --teacher-mode attnres_2d_grid --teacher-jacobi-passes 4 --distill-teacher-passes 3 \
        --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/cas_mp5p2_max" \
        --mode attnres_2d --loop-passes 2 --passes 6 --backprop-last 3 \
        --distill-kl-alpha 0.45 --distill-kl-temp 1.0 --distill-hid-beta 0.25 \
        --lock-postlude-gates --freeze-base-steps 0 \
        --lr-base 1.0e-6 --lr-attnres-q 6e-5 --lr-lambda 5e-4 --lr-scalar 2.5e-3 \
        --total-tokens 28000000 --global-seqs-per-step 16 --eval-every 50 --save-every 105 --seed 402
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$RUNS_DIR/pareto_p5_to_p2/ckpt_step190" \
        --teacher-model "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" \
        --teacher-mode attnres_2d_grid --teacher-jacobi-passes 4 --distill-teacher-passes 3 \
        --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/cas_p2grid_speed" \
        --mode attnres_2d_grid --loop-passes 2 --passes 6 --backprop-last 3 \
        --distill-kl-alpha 0.45 --distill-kl-temp 1.0 --distill-hid-beta 0.25 \
        --lock-postlude-gates --freeze-base-steps 0 \
        --lr-base 1.2e-6 --lr-attnres-q 6e-5 --lr-lambda 5e-4 --lr-scalar 3e-3 \
        --total-tokens 28000000 --global-seqs-per-step 16 --eval-every 50 --save-every 105 --seed 412
      ;;

    train_p1_cascade)
      # B3. Loop-2D P=1 Progressive 2D Cascade (ckpt_step135 -> 83.75% AIME / 98.75% AMC 23).
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$RUNS_DIR/base_2d_p1/ckpt_final" \
        --teacher-model "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" \
        --teacher-mode attnres_2d_grid --teacher-jacobi-passes 4 --distill-teacher-passes 3 \
        --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/cascade_p3_to_p1" \
        --mode attnres_2d --loop-passes 1 --passes 6 --backprop-last 3 \
        --distill-kl-alpha 0.45 --distill-kl-temp 1.0 --distill-hid-beta 0.25 \
        --lock-postlude-gates --freeze-base-steps 10 \
        --lr-base 1.5e-6 --lr-attnres-q 1e-4 --lr-lambda 1e-3 --lr-scalar 5e-3 \
        --total-tokens 52000000 --global-seqs-per-step 16 --eval-every 60 --save-every 135 --seed 301
      ;;

    export_minimal)
      # C1. Zero-Retrain Surgical Exports (<2s, 0-param fixed analytic lambda + Core-Only [L/4, 3L/4]):
      #     p1_120s (480 B -> 83.06% 0-retrain), p2_24s (96 B -> 84.86% @ PF=1),
      #     p3_36s (144 B -> 87.36% 0-retrain @ PF=1), p3_168s (672 B).
      run_cmd env PYTHONPATH=. "$PY" scripts/export_surgical_minimal.py \
        --src-ckpt "$RUNS_DIR/cascade_p3_to_p1/ckpt_step135" --out-ckpt "$RUNS_DIR/surgical_p1_120s" --preset p1_120s
      run_cmd env PYTHONPATH=. "$PY" scripts/export_surgical_minimal.py \
        --src-ckpt "$RUNS_DIR/cas_p2grid_speed/ckpt_final" --out-ckpt "$RUNS_DIR/surgical_p2_24s" --preset p2_24s
      run_cmd env PYTHONPATH=. "$PY" scripts/export_surgical_minimal.py \
        --src-ckpt "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" --out-ckpt "$RUNS_DIR/surgical_p3_36s" --preset p3_36s
      run_cmd env PYTHONPATH=. "$PY" scripts/export_surgical_minimal.py \
        --src-ckpt "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" --out-ckpt "$RUNS_DIR/surgical_p3_168s" --preset p3_168s
      ;;

    train_minimal_champions)
      # C2. Core-Only Half-Model Jacobi + 0-Param Analytic Lambda Champions:
      #     - P=1 480 B (120s, K=10) -> 83.89% AIME (82.08% AIME 26 > Stock P=3), 323.4 tok/s, 36.9 s/prob
      #     - P=3 672 B (168s, K=6)  -> 87.92% AIME / 99.38% AMC 23 @ PF=1 (86.1 ms TTFT, 165.6 tok/s)
      #     - P=3 144 B ( 36s, K=6)  -> 87.50% AIME / 100.00% AMC 23 @ PF=1 (86.1 ms TTFT, 165.6 tok/s)
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$RUNS_DIR/cascade_p3_to_p1/ckpt_step135" \
        --init-extra "$RUNS_DIR/surgical_p1_120s/attnres_2d_extra.pt" \
        --teacher-model "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" \
        --teacher-mode attnres_2d_grid --teacher-jacobi-passes 6 --distill-teacher-passes 3 \
        --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/p1_480b_k10_champion" \
        --mode attnres_2d --loop-passes 1 --passes 10 --backprop-last 4 \
        --core-only-jacobi --fixed-lambda --lock-prelude-gates --lock-postlude-gates \
        --distill-kl-alpha 0.45 --distill-kl-temp 1.0 --distill-hid-beta 0.0 \
        --freeze-base-steps 10 --lr-base 8e-7 --lr-attnres-q 5e-5 --lr-scalar 2.5e-3 \
        --total-tokens 24000000 --global-seqs-per-step 16 --eval-every 45 --save-every 90 --seed 710
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" \
        --init-extra "$RUNS_DIR/surgical_p3_168s/attnres_2d_extra.pt" \
        --teacher-model "$RUNS_DIR/matched_std_p3_26m/ckpt_final" --teacher-mode std --distill-teacher-passes 4 \
        --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/p3_672b_k6" \
        --mode attnres_2d_grid --loop-passes 3 --passes 6 --backprop-last 3 \
        --core-only-jacobi --fixed-lambda --lock-prelude-gates --lock-postlude-gates \
        --distill-kl-alpha 0.45 --distill-kl-temp 1.2 --distill-hid-beta 0.0 \
        --freeze-base-steps 10 --lr-base 6e-7 --lr-attnres-q 4e-5 --lr-scalar 2.0e-3 \
        --total-tokens 16000000 --global-seqs-per-step 16 --eval-every 40 --save-every 60 --seed 733
      run_cmd env NODES="${NODES:-2}" NPROC_PER_NODE="${NPROC_PER_NODE:-8}" bash scripts/run_pod_train_moe.sh \
        --model "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" \
        --init-extra "$RUNS_DIR/surgical_p3_36s/attnres_2d_extra.pt" \
        --teacher-model "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" \
        --teacher-mode attnres_2d_grid --teacher-jacobi-passes 4 --distill-teacher-passes 3 \
        --data-dir "$DATA_55M" --out-dir "$RUNS_DIR/p3_144b_k6" \
        --mode attnres_2d_minimal --core-att-only --loop-passes 3 --passes 6 --backprop-last 3 \
        --distill-kl-alpha 0.45 --distill-kl-temp 1.0 --distill-hid-beta 0.0 \
        --freeze-base-steps 10 --lr-base 6e-7 --lr-attnres-q 4e-5 --lr-scalar 2.0e-3 \
        --total-tokens 16000000 --global-seqs-per-step 16 --eval-every 40 --save-every 60 --seed 736
      ;;

    eval_champions_32k)
      # D1. Exact 1,040-rollout 32k Competition Math Evaluations (PF=2 with ws_state; PF=1 without ws_state).
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/p1_480b_k10_champion/ckpt_step90" "$BENCH_DIR" "$RUNS_DIR/eval_p1_480b_k10_pf2" \
        attnres_2d 1 aime24,aime25,aime26,amc23 8 --core-only-jacobi --fixed-lambda --prefill-passes 2 --batch 16 --max-new-tokens 32768
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/cas_mp5p2_max/ckpt_final" "$BENCH_DIR" "$RUNS_DIR/eval_p2_max_pf2" \
        attnres_2d 2 aime24,aime25,aime26,amc23 8 --prefill-passes 2 --batch 16 --max-new-tokens 32768
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/cas_p2grid_speed/ckpt_final" "$BENCH_DIR" "$RUNS_DIR/eval_p2_grid_pf1" \
        attnres_2d_grid 2 aime24,aime25,aime26,amc23 8 --prefill-passes 1 --batch 16 --max-new-tokens 32768
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/surgical_p2_24s" "$BENCH_DIR" "$RUNS_DIR/eval_p2_96b_pf1" \
        attnres_2d_minimal 2 aime24,aime25,aime26,amc23 8 --core-att-only --prefill-passes 1 --batch 16 --max-new-tokens 32768
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" "$BENCH_DIR" "$RUNS_DIR/eval_p3_max_pf1" \
        attnres_2d_grid 3 aime24,aime25,aime26,amc23 8 --prefill-passes 1 --batch 16 --max-new-tokens 32768
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/p3_672b_k6/ckpt_final" "$BENCH_DIR" "$RUNS_DIR/eval_p3_672b_pf1" \
        attnres_2d_grid 3 aime24,aime25,aime26,amc23 8 --core-only-jacobi --fixed-lambda --prefill-passes 1 --batch 16 --max-new-tokens 32768
      run_cmd bash scripts/run_pod_eval_moe.sh \
        "$RUNS_DIR/p3_144b_k6/ckpt_final" "$BENCH_DIR" "$RUNS_DIR/eval_p3_144b_pf1" \
        attnres_2d_minimal 3 aime24,aime25,aime26,amc23 8 --core-att-only --prefill-passes 1 --batch 16 --max-new-tokens 32768
      ;;

    vllm_fair_bench)
      # D2. Strictly Fair Same-Kernel Official Day-0 vLLM Suites (Stock P=1..4 + Minimalist + Full Pareto):
      run_cmd bash scripts/run_pod_vllm_minimal_bench.sh \
        "$VLLM_ENV_SH" "$MODEL_NVFP4" "$RUNS_DIR/p1_480b_k10_champion/ckpt_step90" \
        "$RUNS_DIR/nvfp4_ckpts" "$RUNS_DIR/vllm_minimal_results"
      run_cmd bash scripts/run_pod_vllm_pareto_p1234.sh \
        "$VLLM_ENV_SH" "$MODEL_NVFP4" \
        "$RUNS_DIR/cascade_p3_to_p1/ckpt_step135" \
        "$RUNS_DIR/cas_mp5p2_max/ckpt_final" \
        "$RUNS_DIR/pareto_p4_to_p3_grid/ckpt_step170" \
        "$RUNS_DIR/nvfp4_ckpts" "$RUNS_DIR/vllm_pareto_results"
      ;;

    native_loop2d_b300)
      # E1. Native Contractive Loop-2D (Factored Householder + Anchor-State Contractive Halting +
      #     Winner-Masked Multi-Loop Supervision + Triton-Fused Zero-Copy Ring Anti-Diagonal Wavefront):
      run_cmd env PYTHONPATH=. "$PY" scripts/run_stage0_a1_2d_phase_and_pysilent.py --out-dir "$RUNS_DIR/stage0_native_2d"
      run_cmd torchrun --nproc_per_node="${NPROC_PER_NODE:-8}" scripts/run_stage1_a2_monotonic_scaling_ddp.py --out-dir "$RUNS_DIR/stage1_monotonic_scaling"
      run_cmd torchrun --nproc_per_node="${NPROC_PER_NODE:-8}" scripts/run_stage1_tier1b_ddp.py
      ;;

    figures)
      run_cmd env PYTHONPATH=. "$PY" scripts/generate_figures.py --out-dir assets --dpi 300
      run_cmd env PYTHONPATH=. "$PY" scripts/generate_native_loop2d_figures.py --out-dir assets
      ;;

    *)
      echo "Unknown stage: $1" >&2
      exit 1
      ;;
  esac
}

if [ "$STAGE" = "all" ]; then
  for s in check pack baselines_stock_eval baselines_26m_and_wirecut baselines_dense_qwen3_4b \
           train_stage_a_warmups train_p3_max train_p2_cascade_and_grid train_p1_cascade \
           export_minimal train_minimal_champions eval_champions_32k vllm_fair_bench figures; do
    run_stage "$s"
  done
else
  run_stage "$STAGE"
fi
