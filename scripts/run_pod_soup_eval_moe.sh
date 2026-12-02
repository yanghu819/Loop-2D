#!/usr/bin/env bash
# Merge two Loop-2D checkpoints 1 shard at a time on an H200 pod (2 TB host RAM, zero devbox load)
# and immediately run exact 1,040-rollout AIME 24/25/26 + AMC 23 evaluation across all 8 H200 GPUs.
set -euo pipefail

DIR_A="$1"
DIR_B="$2"
W_A="$3"
SOUP_DIR="$4"
BENCH_DIR="$5"
EVAL_OUT="$6"
MODE="$7"
PASSES="$8"
shift 8

PY="${PYTHON_BIN:-python3}"

if [ ! -f "$SOUP_DIR/attnres_2d_extra.pt" ]; then
  echo "[pod_soup_eval] Merging $W_A * $DIR_A + (1 - $W_A) * $DIR_B -> $SOUP_DIR ..."
  CUDA_VISIBLE_DEVICES="" "$PY" - "$DIR_A" "$DIR_B" "$W_A" "$SOUP_DIR" << 'PYEOF'
import json, os, shutil, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

da, db = Path(sys.argv[1]), Path(sys.argv[2])
wa = float(sys.argv[3])
wb = 1.0 - wa
od = Path(sys.argv[4])
od.mkdir(parents=True, exist_ok=True)

for fn in os.listdir(da):
    if not fn.endswith(".safetensors") and fn != "attnres_2d_extra.pt" and (da / fn).is_file():
        shutil.copy2(da / fn, od / fn)

shards = sorted(set(json.loads((da / "model.safetensors.index.json").read_text())["weight_map"].values()))
for sh in shards:
    merged = {}
    with safe_open(str(da / sh), framework="pt", device="cpu") as fa, safe_open(str(db / sh), framework="pt", device="cpu") as fb:
        for k in fa.keys():
            ta, tb = fa.get_tensor(k), fb.get_tensor(k)
            if ta.is_floating_point():
                merged[k] = (wa * ta.float() + wb * tb.float()).to(ta.dtype).contiguous()
            else:
                merged[k] = ta
    save_file(merged, str(od / sh))
    del merged

ea = torch.load(da / "attnres_2d_extra.pt", map_location="cpu", weights_only=False)
eb = torch.load(db / "attnres_2d_extra.pt", map_location="cpu", weights_only=False)
ea["attnres_2d_state"] = {
    k: (wa * v.float() + wb * eb["attnres_2d_state"][k].float()).to(v.dtype).contiguous()
    for k, v in ea["attnres_2d_state"].items()
}
torch.save(ea, od / "attnres_2d_extra.pt")
print(f"[pod_soup_eval] Successfully wrote {len(shards)} shards + extra to {od}", flush=True)
PYEOF
fi

PYTHON_BIN="$PY" bash scripts/run_pod_eval_moe.sh "$SOUP_DIR" "$BENCH_DIR" "$EVAL_OUT" "$MODE" "$PASSES" "$@"
