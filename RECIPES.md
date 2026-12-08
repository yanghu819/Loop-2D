# Loop-2D Complete Reproduction Recipes & Hyperparameter Playbook (Native Contractive Loop-2D + 26.4B MoE Retrofit)

Every baseline and every headline **Loop-2D** checkpoint in our report—spanning both **Native Contractive Dense `Loop-2D` (`129M–684M` + Triton Anti-Diagonal Wavefront + `DynGraphExec` / `PySilent-CoT`)** and **Zero-KV `2D-AttnRes` Retrofitting (`26.4B` Looped MoE + `Qwen3-4B-Base`)**—can be reproduced directly from this bundle with **zero undefined intermediate checkpoints**, **100% standard `AdamW`**, and **strictly fair same-hardware baselines**.

For one-command execution or dry-run inspection of all stages, see [`REPRODUCE_BEST_PRACTICES.sh`](REPRODUCE_BEST_PRACTICES.sh) (`DRY_RUN=1 bash REPRODUCE_BEST_PRACTICES.sh all` or `DRY_RUN=1 bash REPRODUCE_BEST_PRACTICES.sh native_loop2d_b300`).

---

## 0. Native Contractive `Loop-2D` + Triton Anti-Diagonal 2D Wavefront (`16× NVIDIA B300`)

```bash
# 1. Unit & Bit-Exact Parity Suite (<1e-5 WY-chunk vs recurrent parity, 5-way Iso-Param/Iso-FLOP
#    audit, Monotonic Multi-Loop Supervision grad check, and 100.000% bit-exact Anti-Diagonal Wavefront greedy parity):
PYTHONPATH=. python3 tests/test_native_loop2d_wavefront.py

# 2. Algorithmic Phase Diagrams & Causal Ablations (DynGraphExec 2D T x k, beta<=1 & No-DeepSup
#    ablations, Zero-Token Test-Time Depth Scaling, and Executable Python PySilent-CoT):
PYTHONPATH=. python3 scripts/run_stage0_a1_2d_phase_and_pysilent.py --out-dir runs/stage0_native_2d

# 3. 3-Scale (129M, 269M, 684M) 32K-Vocab Math+Code+Reasoning Pretraining & Triton Wavefront Audit (8x B300 DDP):
torchrun --nproc_per_node=8 scripts/run_stage1_a2_monotonic_scaling_ddp.py --out-dir runs/stage1_monotonic_scaling
torchrun --nproc_per_node=8 scripts/run_stage1_tier1b_ddp.py

# 4. Regenerate Publication Figures (PNG + PDF):
PYTHONPATH=. python3 scripts/generate_native_loop2d_figures.py --out-dir assets
```

---

## 1. Environment & Instant Sanity Check (`< 15s` on CPU or GPU)

```bash
pip install -r requirements.txt
pip install -e .

# Verifies 0.00e+00 step-0 identity, Core-Only Half-Model Jacobi, Original TR (2,776p) &
# 2D-AttnRes (189,956p), 96-672 B surgical exports, and SFT packing + decontamination:
bash REPRODUCE_BEST_PRACTICES.sh check
```

---

## 2. Packed Dataset Format & Benchmark Decontamination (`scripts/pack_sft_data.py`)

Both `scripts/train_looped_moe.py` and `scripts/train_dense.py` consume memory-mapped NumPy shards `(N_seqs, seq_len)` (`train_ids.npy`, `train_labels.npy` with `-100` on prompts, `train_docstarts.npy` resetting carry $H_{t-1} \leftarrow 0$ at every document start):

```bash
PYTHONPATH=. python3 scripts/pack_sft_data.py \
  --input-jsonl /path/to/raw_math_trajectories.jsonl \
  --out-dir /path/to/packed_math_sft_55m \
  --tokenizer /path/to/TML-d24-varloop-bf16 \
  --seq-len 8192 --val-ratio 0.02 \
  --decontaminate-bench-dir /path/to/benchmarks \
  --decontaminate-gpqa /path/to/gpqa_diamond.jsonl
```

---

## 3. Reproducing All Baselines & Causal Controls

### 3.1 Untouched `Stock P=1, 2, 3, 4` Baselines (Competition Math, MATH-500 & Zero-Shot GPQA-Diamond)

```bash
# Competition Math (AIME 24/25/26 + AMC 23, n=8 = 1,040 rollouts at 32k tokens; Stock AIME = 66.81 / 84.44 / 85.97 / 88.06%)
for P in 1 2 3 4; do
  bash scripts/run_pod_eval_moe.sh \
    /path/to/TML-d24-varloop-bf16 /path/to/benchmarks evals/stock_p${P}_math \
    std "$P" aime24,aime25,aime26,amc23 8 --prefill-passes 1 --batch 16 --max-new-tokens 32768
done

# Zero-Shot OOD PhD Science (GPQA-Diamond, n=4 = 792 rollouts at 16k tokens; Stock P=1/2/3 = 52.78 / 70.96 / 75.38%)
for P in 1 2 3; do
  bash scripts/run_pod_eval_moe.sh \
    /path/to/TML-d24-varloop-bf16 /path/to/benchmarks evals/stock_p${P}_gpqa \
    std "$P" gpqa_diamond 4 --gpqa-path /path/to/gpqa_diamond.jsonl --prefill-passes 1 --batch 16 --max-new-tokens 16384
done
```

### 3.2 Controlled `26M` Plain-SFT Attribution, Stationary `P=3` Teacher & Causal Wire-Cut (`--carry-cut`)

```bash
# 1. Matched Std SFT Baselines (P=1 -> 69.44% AIME / 57.32% GPQA; P=2 -> 85.42% AIME; P=3 -> Stationary Teacher for Stage B)
for P in 1 2 3; do
  NODES=2 NPROC_PER_NODE=8 bash scripts/run_pod_train_moe.sh \
    --model /path/to/TML-d24-varloop-bf16 --data-dir /path/to/packed_math_sft_26m \
    --out-dir runs/matched_std_p${P}_26m --mode std --loop-passes "$P" \
    --passes 1 --backprop-last 1 --lr-base 2e-6 --lr-attnres-q 3e-4 \
    --total-tokens 26000000 --global-seqs-per-step 16 --eval-every 30 --save-every 100 --seed 0
done

# 2. Matched 26M Loop-2D P=1 (78.33% AIME / 66.92% GPQA) & Identical-Weights Wire-Cut (65.83% AIME / 52.65% GPQA)
NODES=2 NPROC_PER_NODE=8 bash scripts/run_pod_train_moe.sh \
  --model /path/to/TML-d24-varloop-bf16 --data-dir /path/to/packed_math_sft_26m \
  --out-dir runs/loop2d_p1_26m --mode attnres_2d --loop-passes 1 \
  --passes 4 --backprop-last 2 --freeze-base-steps 10 \
  --lr-base 5e-6 --lr-attnres-q 1e-4 --lr-lambda 3e-4 --lr-scalar 1e-2 \
  --total-tokens 26000000 --global-seqs-per-step 16 --eval-every 30 --save-every 100 --seed 0

bash scripts/run_pod_eval_moe.sh runs/loop2d_p1_26m/ckpt_final /path/to/benchmarks evals/p1_26m_wirecut \
  attnres_2d 1 aime24,aime25,aime26,amc23 8 --carry-cut --prefill-passes 2 --batch 16 --max-new-tokens 32768
```

### 3.3 Dense `Qwen3-4B-Base` (`0.50B` Tokens): `Standard`, `Original TR` (Cai et al., 2026) & `2D-AttnRes`

```bash
# 1. Standard Qwen3-4B Baseline (0 added params -> 0.95603 Val NLL)
NODES=1 NPROC_PER_NODE=8 bash scripts/run_pod_train_dense.sh \
  --model /path/to/Qwen3-4B-Base --data-dir /path/to/packed_dense_sft_500m \
  --out-dir runs/q4b_std_500m --mode std --passes 1 --backprop-last 1 \
  --lr-base 3e-5 --total-tokens 500000000 --global-seqs-per-step 16 --seed 0

# 2. Original TR Baseline (Cai et al., 2026: 2,776 added params, L_out=L, lambda=1 -> 0.95112 Val NLL, -4.91 mnat)
NODES=1 NPROC_PER_NODE=8 bash scripts/run_pod_train_dense.sh \
  --model /path/to/Qwen3-4B-Base --data-dir /path/to/packed_dense_sft_500m \
  --out-dir runs/q4b_orig_tr_500m --mode orig_tr --passes 4 --backprop-last 2 \
  --lr-base 3e-5 --lr-query 3e-4 --lr-scalar 1e-2 --total-tokens 500000000 --global-seqs-per-step 16 --seed 0

# 3. 2D-AttnRes (Ours: 189,956 added params, L_out=3L/4 -> 0.94793 Val NLL, -8.10 mnat = 1.65x Original TR)
NODES=1 NPROC_PER_NODE=8 bash scripts/run_pod_train_dense.sh \
  --model /path/to/Qwen3-4B-Base --data-dir /path/to/packed_dense_sft_500m \
  --out-dir runs/q4b_attnres_2d_500m --mode attnres_2d --passes 4 --backprop-last 2 \
  --lr-base 3e-5 --lr-query 1e-3 --lr-scalar 1e-2 --total-tokens 500000000 --global-seqs-per-step 16 --seed 0
```

---

## 4. Complete Best-Practice Chain on 26.4B Looped MoE (`2 x 8` 140GB Hopper GPUs)

| Target $P$ | Operating Profile | `--mode` & Key Flags | Added Params | Prefill `PF` | Verified Accuracy & Fair Same-Engine Day-0 `vLLM` Speed |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **`P = 1`** (`1.0x` KV) | **Champion (`480 B` `K=10`)** | `attnres_2d --core-only-jacobi --fixed-lambda` | **`120` (`480 B`)** | `PF=2` | **`83.89%` AIME (`82.08%` AIME 26 > `Stock P=3`) / `98.12%` AMC 23** @ `323.4 tok/s` (`87.9%` of `Stock P=1`, `36.9 s/prob` = `1.22x` faster). |
| **`P = 1`** (`1.0x` KV) | **2D Cascade (`9.8 KB`)** | `attnres_2d` | `2,448` (`9.8 KB`) | `PF=2` | **`83.75%` AIME / `98.75%` AMC 23 / `88.37%` Pooled** @ `321.8 tok/s` (`38.6 s/prob` = `1.17x` faster). |
| **`P = 2`** (`1.5x` KV) | **Max-Accuracy** | `attnres_2d` (2-Stage 2D Cascade) | `2,520` (`10.1 KB`) | `PF=2` | **`87.36%` AIME (`86.25%` A25 > `Stock P=4`) / `100.00%` AMC 23** @ `216.5 tok/s` (`1.30x` faster vs `Stock P=3`). |
| **`P = 2`** (`1.5x` KV) | **Speed-Pareto (Zero-`ws`)** | `attnres_2d_grid` (2-Stage 2D Cascade) | `4,728` (`18.9 KB`) | `PF=1` | **`86.39%` AIME (`> Stock P=3`)** @ **`226.5 tok/s` (`98.2%` of `Stock P=2`, `1.36x` faster vs `Stock P=3`)**, `64.1 ms` TTFT. |
| **`P = 2`** (`1.5x` KV) | **Ultra-Minimal (`96 B`)** | `attnres_2d_minimal --core-att-only` | **`24` (`96 B`)** | **`PF=1`** | **`84.86%` AIME (`> Stock P=2`) / `99.38%` AMC 23** @ `226.5 tok/s`, **`64.1 ms` TTFT (`0.00%` `PF=1` loss)**. |
| **`P = 3`** (`2.0x` KV) | **Max-Accuracy** | `attnres_2d_grid` (`P=4 -> P=3` Folded) | `7,104` (`28.4 KB`) | `PF=1` | **`88.61%` AIME / `100.00%` AMC 23 / `92.12%` Pooled** @ **`165.6 tok/s` (`99.3%` of `Stock P=3`, `> Stock P=4`)**. |
| **`P = 3`** (`2.0x` KV) | **Minimalist (`672 B` / `144 B`)** | `Core-Only + --fixed-lambda` | **`168` / `36`** | **`PF=1`** | **`87.92%` (`672 B`) / `87.50%` (`144 B`, `87.36%` 0-retrain)** @ **`165.6 tok/s` (`99.3%`) & `86.1 ms` TTFT**. |

### Stage A: `55M` Base `2D-AttnRes` SFT Warmups (Directly from `Stock TML-d24-varloop-bf16`)

```bash
# P=1 (80.28% AIME), P=2, and P=3 Grid base warmups:
bash REPRODUCE_BEST_PRACTICES.sh train_stage_a_warmups
```

### Stage B: Deep-Loop Folding & Two-Stage Progressive 2D Cascade

```bash
# 1. Loop-2D P=3 Max-Acc (runs/pareto_p4_to_p3_grid/ckpt_step170 -> 88.61% AIME / 100.00% AMC 23):
NODES=2 NPROC_PER_NODE=8 bash scripts/run_pod_train_moe.sh \
  --model runs/base_2d_p3_grid/ckpt_final \
  --teacher-model runs/matched_std_p3_26m/ckpt_final --teacher-mode std --distill-teacher-passes 4 \
  --data-dir /path/to/packed_math_sft_55m --out-dir runs/pareto_p4_to_p3_grid \
  --mode attnres_2d_grid --loop-passes 3 --passes 4 --backprop-last 2 \
  --distill-kl-alpha 0.45 --distill-kl-temp 1.0 --distill-hid-beta 0.25 \
  --lock-postlude-gates --freeze-base-steps 5 \
  --lr-base 1.0e-6 --lr-attnres-q 6e-5 --lr-lambda 6e-4 --lr-scalar 3e-3 \
  --total-tokens 45000000 --global-seqs-per-step 16 --eval-every 55 --save-every 170 --seed 203

# 2. Loop-2D P=2 Progressive 2D Cascade (Stage 1: P=5 Std -> P=2; Stage 2: 88.61% P=3 2D Teacher -> P=2):
#    Produces both cas_mp5p2_max (87.36% AIME / 100% AMC 23) and cas_p2grid_speed (86.39% AIME @ 98.2% Stock TPS):
bash REPRODUCE_BEST_PRACTICES.sh train_p2_cascade_and_grid

# 3. Loop-2D P=1 Progressive 2D Cascade (88.61% P=3 2D Teacher -> base_2d_p1 -> ckpt_step135: 83.75% AIME):
bash REPRODUCE_BEST_PRACTICES.sh train_p1_cascade
```

### Stage C: Zero-Retrain Surgical Exports (`96–672 B`) & `K = 6–10` Half-Model Jacobi Champions

```bash
# 1. Zero-Retrain Surgical Export (<2s: p1_120s=480B, p2_24s=96B, p3_36s=144B, p3_168s=672B):
bash REPRODUCE_BEST_PRACTICES.sh export_minimal

# 2. K = 10 Core-Only 480 B P=1 Champion (83.89% AIME / 82.08% A26 > Stock P=3) + P=3 672 B (87.92%) & 144 B (87.50%):
bash REPRODUCE_BEST_PRACTICES.sh train_minimal_champions
```

---

## 5. Fair Same-Engine Official Day-0 `vLLM` Speed, TTFT & 64-Token Parity Benchmarks

```bash
# Runs untouched Stock P=1..4 + Minimalist (96B/144B/480B, PF=1 & PF=2) + Full Pareto (P=1..3) + 64-tok Parity
# on isolated GPUs 0, 2, 4, 6 under identical Official vLLM layer.blend kernels:
bash REPRODUCE_BEST_PRACTICES.sh vllm_fair_bench
```

---

## 6. Unified `Any-P` (`P = 1, 2, 3, 4`) Blackwell `B300` End-to-End Training & Standalone Figure Reproduction

```bash
# 1. Pack 100% pure Stock on-policy 32K dataset (0 off-policy sft_* pillars, 0 eval 13-gram leaks):
python3 scripts/pack_wave5_omni_32k.py --pure-onpolicy --out-dir data/packed_wave6_pure_onpolicy_32k

# 2. End-to-end 16x B300 FSDP2 Unified Any-P training (--ws-p1-only: Zero-ws at P >= 2, Stock-frozen experts/routers/Global-Attn):
torchrun --nnodes=2 --nproc_per_node=8 scripts/train_looped_moe.py \
  --model /path/to/TML-d24-varloop-fp32exact --init-extra runs/wave6_init_extra.pt \
  --teacher-model /path/to/TML-d24-varloop-fp32exact --teacher-mode std \
  --elastic-passes 1,2,3,4,1,2,3 --elastic-teacher-passes 4,4,3,4,3,3,3 \
  --per-pass-scalars --clean-deep-passes --ws-p1-only --deep-ws-clamp 0,0 \
  --deep-pass-pure-kl --deep-pass-kl-alpha 1.0 \
  --lock-prelude-gates --lock-postlude-gates --lock-global-carry \
  --freeze-moe-experts --freeze-moe-routers --freeze-global-attn --freeze-attnres-global --freeze-prelude-postlude \
  --distill-kl-alpha 0.70 --distill-kl-temp 1.0 --distill-hid-beta 0.0 \
  --data-dir data/packed_wave6_pure_onpolicy_32k --out-dir runs/b300_wave6_clean_anyp \
  --loop-passes 4 --passes 4 --backprop-last 2 --total-tokens 33030144 --global-seqs-per-step 16 --micro-seqs 1

# 3. Export NVFP4 + 35.14 KB attnres_2d_extra.pt and render standalone B300 Figures 1, 2, and 3:
python3 scripts/export_vllm_nvfp4.py --base-nvfp4 /path/to/model_varloop --hf-dir runs/b300_wave6_clean_anyp/ckpt_final --out-dir nvfp4_exports/b300_wave6_anyp_nvfp4 --keep-base-experts
python3 scripts/plot_b300_pareto_fig1.py && python3 scripts/plot_b300_official_agentic_fig2.py && python3 scripts/plot_b300_elastic_fig3.py
```
