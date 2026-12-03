#!/usr/bin/env python3
"""Surgical Pure-Global-Attention Repair for Loop-2D NVFP4 Checkpoints.

Restores bit-exact FP32 Stock Global Attention readout/cross-pass queries on Global layers
`{5, 11, 17, 23}` (`Core loc = {5, 11}`) and zeros temporal carry injection (`g_h_core_att`
and Q/K/V channels of `g_h_msg_pool`) strictly on those Global layers while keeping 100%
of 2D temporal carry active across all 20 SWA layers and MLP streams.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch


def _resolve_safetensor_file(model_dir: Path) -> Path:
    single = model_dir / "model-00001-of-00001.safetensors"
    if single.is_file():
        return single
    alt = model_dir / "model.safetensors"
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Single-file NVFP4 safetensors not found in {model_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Create Pure-Global-Attention NVFP4 checkpoint in a new dir.")
    ap.add_argument("--stock-nvfp4", type=Path, default=Path("/dev/shm/inkling/model_varloop"))
    ap.add_argument("--src-nvfp4", type=Path, required=True)
    ap.add_argument("--out-nvfp4", type=Path, required=True)
    ap.add_argument("--restore-global-mlp-crosspass", action="store_true")
    ap.add_argument("--zero-global-mlp-carry", action="store_true")
    ap.add_argument("--restore-global-norm-and-attn", action="store_true")
    args = ap.parse_args()

    stock_dir = args.stock_nvfp4.resolve()
    src_dir = args.src_nvfp4.resolve()
    out_dir = args.out_nvfp4.resolve()
    if out_dir in (stock_dir, src_dir):
        raise ValueError(f"Refusing to overwrite source/stock directory: {out_dir}")

    t0 = time.perf_counter()
    cfg = json.loads((src_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    lc = tc.get("loop_config") or {}
    num_layers = int(tc.get("num_hidden_layers", 24))
    core_start = int(lc.get("core_start", tc.get("loop_layer_index_start", 6)))
    core_end = int(lc.get("core_end", tc.get("loop_layer_index_end", 18)))

    local_ids = tc.get("local_layer_ids")
    if isinstance(local_ids, list):
        local_set = {int(i) for i in local_ids}
        global_layers = sorted(i for i in range(num_layers) if i not in local_set)
    else:
        stride = int(tc.get("global_layer_stride", 6))
        global_layers = sorted(i for i in range(num_layers) if (i + 1) % stride == 0)

    core_global_locs = [gl - core_start for gl in global_layers if core_start <= gl < core_end]

    src_sf = _resolve_safetensor_file(src_dir)
    stk_sf = _resolve_safetensor_file(stock_dir)
    src_extra_p = src_dir / "attnres_2d_extra.pt"
    if not src_extra_p.is_file():
        raise FileNotFoundError(f"Missing attnres_2d_extra.pt in {src_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in os.listdir(src_dir):
        if fn.startswith(".") or fn in (src_sf.name, "attnres_2d_extra.pt", "READY"):
            continue
        s = src_dir / fn
        d = out_dir / fn
        if d.exists() or d.is_symlink():
            if d.is_dir() and not d.is_symlink():
                shutil.rmtree(d)
            else:
                d.unlink()
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)

    exact_fp32_keys = {f"model.llm.attn_res.attn_queries.{gl - 1}" for gl in global_layers if gl > 0}
    exact_fp32_keys |= {f"model.llm.attn_res.mlp_queries.{gl}" for gl in global_layers}
    q_rows = sorted(
        row
        for loc in core_global_locs
        for row in ((2 * loc, 2 * loc + 1) if args.restore_global_mlp_crosspass else (2 * loc,))
    )
    kv_rows = sorted(row for loc in core_global_locs for row in (2 * loc, 2 * loc + 1))

    def _is_global_attn_key(key: str) -> bool:
        for gl in global_layers:
            pref = f"model.llm.layers.{gl}."
            if key.startswith(pref):
                rest = key[len(pref) :]
                if rest.startswith(("attn.", "attn_sconv.", "q_input_norm.", "k_input_norm.", "v_input_norm.", "attn_norm.")):
                    return True
        return False

    tensors: dict[str, torch.Tensor] = {}
    restored_log: list[str] = []
    with safe_open(str(src_sf), framework="pt", device="cpu") as f_src, safe_open(
        str(stk_sf), framework="pt", device="cpu"
    ) as f_stk:
        meta = f_src.metadata() or {}
        for k in f_src.keys():
            t_src = f_src.get_tensor(k)
            if k in exact_fp32_keys:
                t_stk = f_stk.get_tensor(k)
                max_diff = float((t_src.float() - t_stk.float()).abs().max().item())
                tensors[k] = t_stk.contiguous()
                restored_log.append(f"  {k}: fp32 max_diff={max_diff:.6f}")
            elif k == "model.llm.middle_cycle_cross_pass_queries":
                t_stk = f_stk.get_tensor(k)
                merged = t_src.clone()
                max_diff = float((merged[q_rows].float() - t_stk[q_rows].float()).abs().max().item())
                merged[q_rows] = t_stk[q_rows]
                tensors[k] = merged.contiguous()
                restored_log.append(f"  {k} rows={q_rows}: fp32 max_diff={max_diff:.6f}")
            elif k == "model.llm.middle_cycle_cross_pass_kv_queries":
                t_stk = f_stk.get_tensor(k)
                merged = t_src.clone()
                max_diff = float((merged[kv_rows].float() - t_stk[kv_rows].float()).abs().max().item())
                merged[kv_rows] = t_stk[kv_rows]
                tensors[k] = merged.contiguous()
                restored_log.append(f"  {k} rows={kv_rows}: fp32 max_diff={max_diff:.6f}")
            elif args.restore_global_norm_and_attn and _is_global_attn_key(k):
                t_stk = f_stk.get_tensor(k)
                tensors[k] = t_stk.contiguous()
            else:
                tensors[k] = t_src

    out_sf = out_dir / src_sf.name
    tmp_sf = out_dir / f".{src_sf.name}.tmp"
    save_file(tensors, str(tmp_sf), metadata=meta)
    os.replace(tmp_sf, out_sf)

    payload = torch.load(src_extra_p, map_location="cpu", weights_only=False)
    st = payload["attnres_2d_state"] if ("attnres_2d_state" in payload) else payload
    if "g_h_core_att" in st and st["g_h_core_att"].ndim >= 1 and st["g_h_core_att"].shape[0] == (core_end - core_start):
        st["g_h_core_att"] = st["g_h_core_att"].clone()
        st["g_h_core_att"][core_global_locs] = 0.0
    if "g_h_msg_pool" in st and st["g_h_msg_pool"].shape[0] == (core_end - core_start):
        st["g_h_msg_pool"] = st["g_h_msg_pool"].clone()
        st["g_h_msg_pool"][core_global_locs, :, :3] = 0.0
    if args.zero_global_mlp_carry and "g_h_core_mlp" in st and st["g_h_core_mlp"].shape[0] == (core_end - core_start):
        st["g_h_core_mlp"] = st["g_h_core_mlp"].clone()
        st["g_h_core_mlp"][core_global_locs] = 0.0
    for opt_k in ("g_h_msg0", "g_h_msg0_pool"):
        if opt_k in st and st[opt_k].ndim == 2 and st[opt_k].shape[-1] == 4:
            st[opt_k] = st[opt_k].clone()
            st[opt_k][core_global_locs, :3] = 0.0

    out_extra_p = out_dir / "attnres_2d_extra.pt"
    tmp_extra_p = out_dir / ".attnres_2d_extra.pt.tmp"
    torch.save(payload, tmp_extra_p)
    os.replace(tmp_extra_p, out_extra_p)

    print(f"[make_p3_pure_global] Wrote {out_dir} in {time.perf_counter() - t0:.1f}s ({len(restored_log)} tensors/slices restored)")


if __name__ == "__main__":
    main()
