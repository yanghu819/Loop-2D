#!/usr/bin/env bash
# Export sealed Figure-1 Pareto champions (P=1 83.33%, P=2 87.22%, P=3 88.61%) to Official Day-0 vLLM NVFP4+MXFP8
# and benchmark all 8 arms (Stock P=1..4 + Loop-2D P=1..3 + Zero-Gate Parity) side-by-side on 1x8 H200 (B=1).
set -euo pipefail

VLLM_ENV_SH="$1"
BASE_NVFP4="$2"
HF_P1="$3"
HF_P2="$4"
HF_P3="$5"
NV_OUT_ROOT="$6"
OUT_DIR="$7"

source "$VLLM_ENV_SH"
PY="${VLLM_PY:-python3}"
mkdir -p "$NV_OUT_ROOT" "$OUT_DIR"

NV_P1="$NV_OUT_ROOT/$(basename "$(dirname "$HF_P1")")_$(basename "$HF_P1")_nvfp4"
NV_P2="$NV_OUT_ROOT/$(basename "$(dirname "$HF_P2")")_$(basename "$HF_P2")_nvfp4"
NV_P3="$NV_OUT_ROOT/$(basename "$(dirname "$HF_P3")")_$(basename "$HF_P3")_nvfp4"

export_if_needed() {
  local gpu="$1"
  local hf_dir="$2"
  local nv_dir="$3"
  if [ ! -f "$nv_dir/model-00001-of-00001.safetensors" ] || [ ! -f "$nv_dir/attnres_2d_extra.pt" ]; then
    echo "[vllm_pareto_p1234] Exporting $hf_dir -> $nv_dir on GPU $gpu..."
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/export_vllm_nvfp4.py \
      --base-nvfp4 "$BASE_NVFP4" \
      --hf-dir "$hf_dir" \
      --out-dir "$nv_dir" > "$OUT_DIR/export_gpu${gpu}.log" 2>&1
  else
    echo "[vllm_pareto_p1234] Reusing cached NVFP4 $nv_dir"
  fi
}

export_if_needed 0 "$HF_P1" "$NV_P1" &
export_if_needed 1 "$HF_P2" "$NV_P2" &
export_if_needed 2 "$HF_P3" "$NV_P3" &
wait

run_arm() {
  local gpu="$1"
  local tag="$2"
  local sm90_flag="$3"
  shift 3
  CUDA_VISIBLE_DEVICES="$gpu" LOOP2D_SM90_WS_FUSED="$sm90_flag" "$PY" scripts/bench_vllm_h200.py \
    --tag "$tag" \
    --out-json "$OUT_DIR/${tag}.json" \
    "$@" > "$OUT_DIR/${tag}.log" 2>&1 || echo "[WARN] arm $tag exited non-zero (see $OUT_DIR/${tag}.log)"
}

echo "[vllm_pareto_p1234] Wave 1/2: Benchmarking Stock P=1..4 on isolated GPUs 0,2,4,6 (zero thermal cross-talk)..."
run_arm 0 "stock_p1"         1 --model "$BASE_NVFP4" --num-passes 1 --stock &
run_arm 2 "stock_p2"         1 --model "$BASE_NVFP4" --num-passes 2 --stock &
run_arm 4 "stock_p3"         1 --model "$BASE_NVFP4" --num-passes 3 --stock &
run_arm 6 "stock_p4"         1 --model "$BASE_NVFP4" --num-passes 4 --stock &
wait

echo "[vllm_pareto_p1234] Wave 2/2: Benchmarking Loop-2D P=1..3 + Zero-Parity on isolated GPUs 0,2,4,6..."
run_arm 0 "pareto_p1_sm90"   1 --model "$NV_P1"      --num-passes 1 &
run_arm 2 "pareto_p2_sm90"   1 --model "$NV_P2"      --num-passes 2 &
run_arm 4 "pareto_p3_sm90"   1 --model "$NV_P3"      --num-passes 3 &
run_arm 6 "zero_parity_p3"   1 --model "$BASE_NVFP4" --num-passes 3 --zero-gate-smoke &
wait

"$PY" - "$OUT_DIR" << 'PYEOF'
import json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
summary = {}
for p in sorted(out_dir.glob("*.json")):
    if p.name == "summary_pareto_p1234.json":
        continue
    summary[p.stem] = json.loads(p.read_text())

if "stock_p3" in summary and "zero_parity_p3" in summary:
    r_ids = summary["stock_p3"].get("greedy_sample_first64_ids", [])
    c_ids = summary["zero_parity_p3"].get("greedy_sample_first64_ids", [])
    m = 0
    for a, b in zip(r_ids, c_ids):
        if a != b:
            break
        m += 1
    summary["_zero_gate_parity_p3"] = {
        "exact_64tok_match": r_ids == c_ids,
        "prefix_match_tokens": m,
    }

(out_dir / "summary_pareto_p1234.json").write_text(json.dumps(summary, indent=2) + "\n")
print("=== SUMMARY_PARETO_P1234 ===")
for k, v in sorted(summary.items()):
    if k.startswith("_"):
        print(" ", k, v)
        continue
    p2k = v.get("profiles", {}).get("gen_2048") or {}
    p4k = v.get("profiles", {}).get("gen_4096") or {}
    print(f"  {k:20s} | P={v.get('num_passes')} | gen_2048={p2k.get('median_decode_tps')} (max {p2k.get('max_decode_tps')}) | gen_4096={p4k.get('median_decode_tps')} (max {p4k.get('max_decode_tps')})")
PYEOF
