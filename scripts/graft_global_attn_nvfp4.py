#!/usr/bin/env python3
"""Surgical Zero-Requantization Global-Attention Graft for NVFP4 Loop-2D Checkpoints.

In TML-d24-varloop (24 layers, 0 RoPE, relative position bias extent = 1024), ONLY 4 layers
(L05, L11, L17, L23) perform Global Full Attention across 256K-512K tokens under log_scaling
tau(p) = 1 + 0.1 * ln(max(1, (p+1)/8192)), while the remaining 20 layers are 1024-token SWA.

When fine-tuning exclusively on <=16K sequences, subtle drift in Global Attention QK/VO/sconv
and their 3-stream AttnRes input queries (attn_queries.{4,10,16,22}) perturbs 256K-512K multi-needle
ordinal counting (MRCR v2). Because 100% of Global Attention & AttnRes tensors are stored in exact
BF16/FP32 inside NVFP4 safetensors, this script restores untouched Stock Global Attention weights
onto a trained Loop-2D NVFP4 checkpoint on CPU in ~20s with ZERO re-quantization loss, preserving
all 20 trained SWA layers, MoE routers, shared MLPs, Loop message controllers, and 2D carry gates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def should_restore_from_stock(
    key: str,
    global_layers: set[int],
    include_attn_queries: bool,
    include_controllers: bool,
) -> bool:
    if include_attn_queries:
        for gl in global_layers:
            if gl > 0 and key == f"model.llm.attn_res.attn_queries.{gl - 1}":
                return True
    for gl in global_layers:
        pref = f"model.llm.layers.{gl}."
        if not key.startswith(pref):
            continue
        rest = key[len(pref) :]
        if ".mlp." in f".{rest}":
            return False
        if rest.startswith(("attn.", "attn_sconv.", "q_input_norm.", "k_input_norm.", "v_input_norm.", "attn_norm.")):
            return True
        if include_controllers and rest.startswith(("controllers.attn.", "controllers.k.", "controllers.v.")):
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-nvfp4", type=Path, required=True, help="Untouched Stock NVFP4 model dir")
    ap.add_argument("--src-nvfp4", type=Path, required=True, help="Trained Loop-2D NVFP4 model dir")
    ap.add_argument("--out-nvfp4", type=Path, required=True, help="Output grafted NVFP4 model dir")
    ap.add_argument("--global-layers", type=str, default="5,11,17,23", help="Comma-separated 0-based global attention layer indices")
    ap.add_argument("--no-attn-queries", action="store_true", help="Do not restore attn_res.attn_queries.{gl-1}")
    ap.add_argument("--restore-global-controllers", action="store_true", help="Also restore Loop K/V/Attn controllers on global layers")
    ap.add_argument("--zero-global-carry-gates", action="store_true", help="Also zero 2D carry scalar gates directly targeting Core global layers")
    args = ap.parse_args()

    t0 = time.perf_counter()
    global_layers = {int(x.strip()) for x in args.global_layers.split(",") if x.strip()}
    args.out_nvfp4.mkdir(parents=True, exist_ok=True)

    for item in args.src_nvfp4.iterdir():
        if item.name.endswith(".safetensors"):
            continue
        dst = args.out_nvfp4 / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    src_sf = args.src_nvfp4 / "model-00001-of-00001.safetensors"
    stk_sf = args.stock_nvfp4 / "model-00001-of-00001.safetensors"
    out_sf = args.out_nvfp4 / "model-00001-of-00001.safetensors"

    tensors: dict[str, torch.Tensor] = {}
    restored_keys: list[str] = []
    with safe_open(str(src_sf), framework="pt", device="cpu") as f_src, safe_open(
        str(stk_sf), framework="pt", device="cpu"
    ) as f_stk:
        stk_keys = set(f_stk.keys())
        meta = f_src.metadata() or {}
        for k in f_src.keys():
            if k in stk_keys and should_restore_from_stock(
                k,
                global_layers=global_layers,
                include_attn_queries=not args.no_attn_queries,
                include_controllers=args.restore_global_controllers,
            ):
                tensors[k] = f_stk.get_tensor(k)
                restored_keys.append(k)
            else:
                tensors[k] = f_src.get_tensor(k)

    save_file(tensors, str(out_sf), metadata=meta)

    extra_p = args.out_nvfp4 / "attnres_2d_extra.pt"
    if args.zero_global_carry_gates and extra_p.is_file():
        payload = torch.load(extra_p, map_location="cpu", weights_only=False)
        st = payload.get("attnres_2d_state", payload)
        cfg = json.loads((args.src_nvfp4 / "config.json").read_text())
        tc = cfg.get("text_config", cfg)
        core_start = int(tc.get("loop_start_layer", 6))
        core_len = int(tc.get("loop_num_layers", 12))
        for gl in global_layers:
            if core_start <= gl < core_start + core_len:
                loc = gl - core_start
                for gname in ("g_h_core_att", "g_h_core_mlp", "g_h_msg_pool", "g_h_msg0", "g_h_msg0_pool"):
                    if gname in st and st[gname].shape[0] > loc:
                        st[gname] = st[gname].clone()
                        st[gname][loc].zero_()
        torch.save(payload, extra_p)

    print(
        f"[graft_global_attn_nvfp4] Restored {len(restored_keys)} exact Stock Global-Attention tensors "
        f"(layers={sorted(global_layers)}) -> {args.out_nvfp4} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
