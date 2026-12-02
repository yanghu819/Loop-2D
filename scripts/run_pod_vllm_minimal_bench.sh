#!/usr/bin/env bash
# Day-0 vLLM Speed, TTFT (PF=1 & PF=2), & 64-tok Parity Suite across P=1, 2, 3
# for Minimalist Core-Only `loop2d.vllm_plugin_minimal` (SM90 Hopper PDL + batched [48, D] pass_msgs).
# Runs on isolated GPUs 0, 2, 4, 6 (zero thermal cross-talk).
set -euo pipefail

VLLM_ENV_SH="$1"
BASE_NVFP4="$2"
HF_P1_CHAMP="$3"
NV_OUT_ROOT="$4"
OUT_DIR="$5"

source "$VLLM_ENV_SH"
PY="${VLLM_PY:-python3}"
mkdir -p "$NV_OUT_ROOT" "$OUT_DIR"

NV_P1="$NV_OUT_ROOT/cas_p3to1_s135_nvfp4"
SURG_P1_120S="$OUT_DIR/surgical_p1_120s_extra.pt"

if [ ! -f "$NV_P1/model-00001-of-00001.safetensors" ] || [ ! -f "$NV_P1/attnres_2d_extra.pt" ]; then
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/export_vllm_nvfp4.py \
    --base-nvfp4 "$BASE_NVFP4" --hf-dir "$HF_P1_CHAMP" --out-dir "$NV_P1" > "$OUT_DIR/export_gpu0.log" 2>&1
fi

"$PY" scripts/export_surgical_minimal.py \
  --src "$HF_P1_CHAMP/attnres_2d_extra.pt" --dst "$SURG_P1_120S" --preset p1_120s

run_arm() {
  local gpu="$1"
  local tag="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="$gpu" LOOP2D_SM90_WS_FUSED=1 "$PY" scripts/bench_vllm_minimal.py \
    --tag "$tag" --out-json "$OUT_DIR/${tag}.json" "$@" > "$OUT_DIR/${tag}.log" 2>&1
}

echo "[vllm_minimal] Wave 1/4: Untouched Stock P=1..4 Baselines on isolated GPUs 0, 2, 4, 6..."
run_arm 0 "stock_p1"                --model "$BASE_NVFP4" --num-passes 1 --stock &
run_arm 2 "stock_p2"                --model "$BASE_NVFP4" --num-passes 2 --stock &
run_arm 4 "stock_p3"                --model "$BASE_NVFP4" --num-passes 3 --stock &
run_arm 6 "stock_p4"                --model "$BASE_NVFP4" --num-passes 4 --stock &
wait

echo "[vllm_minimal] Wave 2/4: P=1 Ultra-Minimal (PF=1, PF=2) and P=1 480B Champion (120s+ws, PF=2)..."
run_arm 0 "ultramini_p1_12s_pf1"    --model "$BASE_NVFP4" --num-passes 1 --minimal-plugin --ultramini-smoke --prefill-passes 1 &
run_arm 2 "ultramini_p1_12s_pf2"    --model "$BASE_NVFP4" --num-passes 1 --minimal-plugin --ultramini-smoke --prefill-passes 2 &
run_arm 4 "champ_p1_120s_ws_pf2"    --model "$NV_P1"      --num-passes 1 --extra-path "$SURG_P1_120S" --prefill-passes 2 &
wait

echo "[vllm_minimal] Wave 3/4: P=2 (24s=96B, PF=1 & PF=2) and P=3 (36s=144B, PF=1 & PF=2) on minimal plugin..."
run_arm 0 "ultramini_p2_24s_pf1"    --model "$BASE_NVFP4" --num-passes 2 --minimal-plugin --ultramini-smoke --prefill-passes 1 &
run_arm 2 "ultramini_p2_24s_pf2"    --model "$BASE_NVFP4" --num-passes 2 --minimal-plugin --ultramini-smoke --prefill-passes 2 &
run_arm 4 "ultramini_p3_36s_pf1"    --model "$BASE_NVFP4" --num-passes 3 --minimal-plugin --ultramini-smoke --prefill-passes 1 &
run_arm 6 "ultramini_p3_36s_pf2"    --model "$BASE_NVFP4" --num-passes 3 --minimal-plugin --ultramini-smoke --prefill-passes 2 &
wait

echo "[vllm_minimal] Wave 4/4: 64-tok Exact Zero-Gate Greedy Parity (PF=1 & Core-Only PF=2 vs untouched Stock)..."
run_arm 0 "zero_parity_min_p1_pf1"  --model "$BASE_NVFP4" --num-passes 1 --minimal-plugin --zero-gate-smoke --prefill-passes 1 --decode-lens "2048" --trials 1 &
run_arm 2 "zero_parity_min_p3_pf1"  --model "$BASE_NVFP4" --num-passes 3 --minimal-plugin --zero-gate-smoke --prefill-passes 1 --decode-lens "2048" --trials 1 &
run_arm 4 "zero_parity_min_p3_pf2"  --model "$BASE_NVFP4" --num-passes 3 --minimal-plugin --zero-gate-smoke --prefill-passes 2 --decode-lens "2048" --trials 1 &
run_arm 6 "zero_parity_min_p2_pf2"  --model "$BASE_NVFP4" --num-passes 2 --minimal-plugin --zero-gate-smoke --prefill-passes 2 --decode-lens "2048" --trials 1 &
wait

"$PY" - "$OUT_DIR" << 'PYEOF'
import json, sys
from pathlib import Path
out_dir = Path(sys.argv[1])
summary = {p.stem: json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json")) if not p.name.startswith("summary_")}
for ref_k, cand_k in [("stock_p1", "zero_parity_min_p1_pf1"), ("stock_p3", "zero_parity_min_p3_pf1"), ("stock_p3", "zero_parity_min_p3_pf2"), ("stock_p2", "zero_parity_min_p2_pf2")]:
    if ref_k in summary and cand_k in summary:
        r = summary[ref_k].get("greedy_first64_ids", [])
        c = summary[cand_k].get("greedy_first64_ids", [])
        summary[f"_parity_{cand_k}_vs_{ref_k}"] = {"exact_64tok_match": r == c, "match_len": sum(1 for a, b in zip(r, c) if a == b)}
(out_dir / "summary_vllm_minimal.json").write_text(json.dumps(summary, indent=2) + "\n")
print("=== VLLM MINIMALISM BENCHMARK SUMMARY ===")
for k, v in sorted(summary.items()):
    if k.startswith("_"):
        print(" ", k, v)
    else:
        pr = v["profiles"]
        g2 = pr["gen_2048"]["median_decode_tps"]
        g4 = pr.get("gen_4096", {}).get("median_decode_tps", g2)
        print(f"  {k:24s} | P={v['num_passes']} PF={v['prefill_passes']} min_plug={int(v['minimal_plugin'])} | TTFT_2k={v['prompt2048_ttft_ms']:6.1f}ms | g2048={g2:6.1f} | g4096={g4:6.1f}")
PYEOF
