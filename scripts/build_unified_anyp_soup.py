#!/usr/bin/env python3
"""Build a Single Unified Any-P (P=1..4) VarLoop-2D NVFP4 Checkpoint via Core-SWA Anchored Tangent Blending.

Guarantees 100% bit-exact Stock (`TML-d24-varloop`) preservation across:
  - All 15.67B quantized MoE experts, scales, and Top-K routers
  - Embed tokens, LM head, final RMSNorm, and output AttnRes query
  - Entire Prelude (L0..5) and Postlude (L18..23) layers & AttnRes queries
  - All Global Full-Attention layers {5, 11, 17, 23}, including Global Core controllers
    and Global rows [10, 11, 22, 23] of `middle_cycle_cross_pass_{queries,kv_queries}`
  - All ShortConv (`sconv`), `rel_logits_proj`, and RMSNorm weights across all 24 layers

Blends ONLY the 10 Core SWA layers ({6, 7, 8, 9, 10, 12, 13, 14, 15, 16}) in tangent space
around Stock, paired with a deduplicated <24 KB `by_pass['1'..'4']` `attnres_2d_extra.pt`
cartridge (un-lobotomized Layer 10 SWA `loc_idx=4` + co-adapted `ws_state` damping at P=3,4).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ALL_SWA_LAYERS = {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22}
CORE_SWA_LAYERS = {6, 7, 8, 9, 10, 12, 13, 14, 15, 16}
# middle_cycle_cross_pass_* has shape (24, D) = view(12, 2, D); Global loc_idx {5, 11} -> rows {10, 11, 22, 23}
GLOBAL_MC_ROWS = [10, 11, 22, 23]
GLOBAL_CORE_LOC_IDX = [5, 11]


def classify_swa_key(key: str, all_swa: bool = False) -> str | None:
    """Return 'swa_attn', 'swa_ctrl', 'swa_q', or 'mc_q' if key should be blended; else None (100% Stock)."""
    active_layers = ALL_SWA_LAYERS if all_swa else CORE_SWA_LAYERS
    attn_q_idx = {i - 1 for i in active_layers if i >= 1}
    mlp_q_idx = set(active_layers)
    if key in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"):
        return "mc_q"
    if key.startswith("model.llm.attn_res.attn_queries."):
        q_idx = int(key.rsplit(".", 1)[-1])
        return "swa_q" if q_idx in attn_q_idx else None
    if key.startswith("model.llm.attn_res.mlp_queries."):
        q_idx = int(key.rsplit(".", 1)[-1])
        return "swa_q" if q_idx in mlp_q_idx else None
    if not key.startswith("model.llm.layers."):
        return None
    parts = key.split(".")
    lid = int(parts[3])
    if lid not in active_layers:
        return None
    sub = parts[4]
    if sub == "controllers":
        return "swa_ctrl"
    if sub == "attn":
        if any(skip in key for skip in ("sconv", "rel_logits_proj", "norm", "l2_clip")):
            return None
        return "swa_attn"
    return None


def build_dedup_extra(
    w5_extra_path: Path,
    omni_extra_path: Path,
    w5_weight: float,
    p1_scale: float,
    p1_ws_scale: float,
    p2_scale: float,
    p2_ws_scale: float,
    p3_scale: float,
    p3_ws_scale: float,
    p4_scale: float,
    p4_ws_scale: float,
    p4_final_taper: float = 0.65,
) -> dict[str, Any]:
    ex_w5 = torch.load(w5_extra_path, map_location="cpu", weights_only=False)
    ex_om = torch.load(omni_extra_path, map_location="cpu", weights_only=False)
    st_om = ex_om.get("attnres_2d_state", ex_om)
    bp_w5 = ex_w5.get("by_pass", {})
    st_w5_p2 = bp_w5.get("2", ex_w5.get("attnres_2d_state", ex_w5))
    st_w5_p1 = bp_w5.get("1", st_w5_p2)
    st_w5_p3 = bp_w5.get("3", st_w5_p2)
    st_w5_p4 = bp_w5.get("4", st_w5_p3)
    w5_has_native_p3 = "3" in bp_w5
    w5_has_native_p4 = "4" in bp_w5

    w_om = 1.0 - w5_weight
    lam_w5 = st_w5_p2["theta_lambda"].detach().float().cpu()
    lam_om = st_om["theta_lambda"].detach().float().cpu()
    if lam_om.ndim == 2:
        lam_om = lam_om[-1]
    if lam_w5.ndim == 2:
        lam_w5 = lam_w5[-1]
    shared_lam = (w5_weight * lam_w5 + w_om * lam_om).contiguous()

    def _clean_bank(
        src_a: dict[str, torch.Tensor],
        src_b: dict[str, torch.Tensor],
        wa: float,
        target_p: int,
        core_scale: float,
        ws_scale: float,
        mp_scale: float = 1.0,
        om_ca_damp: float = 1.0,
        om_ws_damp: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        wb = 1.0 - wa
        out: dict[str, torch.Tensor] = {
            "g_h_pre_att": torch.zeros(5, dtype=torch.float32),
            "g_h_pre_mlp": torch.zeros(6, dtype=torch.float32),
            "g_h_post_att": torch.zeros(6, dtype=torch.float32),
            "g_h_post_mlp": torch.zeros(6, dtype=torch.float32),
            "g_h_final": torch.zeros((), dtype=torch.float32),
        }

        def _adapt_cols(t: torch.Tensor, cols: int) -> torch.Tensor:
            t = t.detach().float().cpu()
            if t.shape[1] == cols:
                return t
            if t.shape[1] > cols:
                return t[:, :cols].contiguous()
            pad = t[:, -1:].expand(-1, cols - t.shape[1])
            return torch.cat([t, pad], dim=1).contiguous()

        ca = core_scale * (
            wa * _adapt_cols(src_a["g_h_core_att"], target_p)
            + wb * om_ca_damp * _adapt_cols(src_b["g_h_core_att"], target_p)
        )
        cm = core_scale * (
            wa * _adapt_cols(src_a["g_h_core_mlp"], target_p)
            + wb * om_ca_damp * _adapt_cols(src_b["g_h_core_mlp"], target_p)
        )
        ca[GLOBAL_CORE_LOC_IDX] = 0.0
        cm[GLOBAL_CORE_LOC_IDX] = 0.0
        out["g_h_core_att"] = ca.contiguous()
        out["g_h_core_mlp"] = cm.contiguous()

        if target_p > 1:
            need_m = target_p - 1

            def _adapt_mp(t: torch.Tensor) -> torch.Tensor:
                t = t.detach().float().cpu()
                if t.shape[1] == need_m:
                    return t
                if t.shape[1] > need_m:
                    return t[:, :need_m, :].contiguous()
                pad = t[:, -1:, :].expand(-1, need_m - t.shape[1], -1)
                return torch.cat([t, pad], dim=1).contiguous()

            # Preserve AttnRes cross-pass message selection sharpness (do NOT crush by core_scale!)
            mp = mp_scale * (wa * _adapt_mp(src_a["g_h_msg_pool"]) + wb * _adapt_mp(src_b["g_h_msg_pool"]))
            mp[GLOBAL_CORE_LOC_IDX] = 0.0
            out["g_h_msg_pool"] = mp.contiguous()

        if ws_scale > 0.0 and "g_h_msg0" in src_a and "g_h_msg0" in src_b:
            m0 = ws_scale * (
                wa * src_a["g_h_msg0"].detach().float().cpu()
                + wb * om_ws_damp * src_b["g_h_msg0"].detach().float().cpu()
            )
            # Preserve pass-0 warm-start AttnRes pool logits (do NOT crush by ws_scale!)
            m0p = (
                wa * src_a["g_h_msg0_pool"].detach().float().cpu()
                + wb * src_b["g_h_msg0_pool"].detach().float().cpu()
            )
            m0[GLOBAL_CORE_LOC_IDX] = 0.0
            m0p[GLOBAL_CORE_LOC_IDX] = 0.0
            out["g_h_msg0"] = m0.contiguous()
            out["g_h_msg0_pool"] = m0p.contiguous()
        else:
            out["g_h_msg0"] = torch.zeros(12, 4, dtype=torch.float32)
            out["g_h_msg0_pool"] = torch.zeros(12, 4, dtype=torch.float32)
        return out

    by_pass = {
        "1": _clean_bank(st_w5_p1, st_om, w5_weight, target_p=1, core_scale=p1_scale, ws_scale=p1_ws_scale, mp_scale=1.00),
        "2": _clean_bank(st_w5_p2, st_om, w5_weight, target_p=2, core_scale=p2_scale, ws_scale=p2_ws_scale, mp_scale=0.96),
        "3": _clean_bank(
            st_w5_p3, st_om, w5_weight, target_p=3,
            core_scale=p3_scale, ws_scale=p3_ws_scale, mp_scale=1.00,
            om_ca_damp=0.80 if w5_has_native_p3 else 1.0,
            om_ws_damp=0.68 if w5_has_native_p3 else 1.0,
        ),
        "4": _clean_bank(
            st_w5_p4, st_om, w5_weight, target_p=4,
            core_scale=p4_scale, ws_scale=p4_ws_scale, mp_scale=0.96,
            om_ca_damp=0.65 if w5_has_native_p4 else 1.0,
            om_ws_damp=0.42 if w5_has_native_p4 else 1.0,
        ),
    }
    if p4_final_taper != 1.0:
        by_pass["4"]["g_h_core_att"][:, -1] *= p4_final_taper
        by_pass["4"]["g_h_core_mlp"][:, -1] *= p4_final_taper
    top_state = dict(by_pass["3"])
    top_state["theta_lambda"] = shared_lam
    return {
        "mode": "attnres_2d",
        "loop_num_passes": 4,
        "core_att_only": False,
        "keep_ws": True,
        "fixed_lambda": False,
        "const_lambda": None,
        "theta_lambda": shared_lam,
        "attnres_2d_state": top_state,
        "by_pass": by_pass,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize Unified Any-P Core-SWA Anchored Tangent NVFP4 Checkpoint")
    ap.add_argument("--stock-dir", type=Path, default=Path("/dev/shm/inkling/model_varloop"))
    ap.add_argument("--omni-dir", type=Path, required=True)
    ap.add_argument("--w5-dump", type=Path, required=True, help="Path to w5_core_swa_all.pt or Wave-5 NVFP4 dir")
    ap.add_argument("--w5-extra", type=Path, required=True)
    ap.add_argument("--omni-extra", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--all-swa-layers", action="store_true", help="Blend all 20 SWA layers {0..4, 6..10, 12..16, 18..22} while keeping all 4 Global {5,11,17,23} 100% Stock")
    ap.add_argument("--alpha-attn", type=float, default=0.80, help="Scale vs Stock on SWA self_attn weights")
    ap.add_argument("--alpha-q", type=float, default=0.80, help="Scale vs Stock on SWA AttnRes & message queries")
    ap.add_argument("--alpha-ctrl", type=float, default=0.65, help="Scale vs Stock on Core SWA MessageGate controllers")
    ap.add_argument("--w5-weight", type=float, default=0.80, help="Relative weight on Wave-5 vs Omni inside tangent vector")
    ap.add_argument("--p1-scale", type=float, default=1.00)
    ap.add_argument("--p1-ws-scale", type=float, default=0.90)
    ap.add_argument("--p2-scale", type=float, default=0.85)
    ap.add_argument("--p2-ws-scale", type=float, default=0.78)
    ap.add_argument("--p3-scale", type=float, default=0.92)
    ap.add_argument("--p3-ws-scale", type=float, default=0.92)
    ap.add_argument("--p4-scale", type=float, default=0.48)
    ap.add_argument("--p4-ws-scale", type=float, default=0.45)
    ap.add_argument("--p4-final-taper", type=float, default=0.65)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx_stock_obj = json.loads((args.stock_dir / "model.safetensors.index.json").read_text())
    wmap_stock: dict[str, str] = idx_stock_obj["weight_map"]
    omni_is_dir = args.omni_dir.is_dir()
    wmap_omni: dict[str, str] = (
        json.loads((args.omni_dir / "model.safetensors.index.json").read_text())["weight_map"]
        if omni_is_dir
        else {}
    )
    omni_pt_tensors: dict[str, torch.Tensor] = (
        {} if omni_is_dir else torch.load(args.omni_dir, map_location="cpu", weights_only=True)
    )

    if args.w5_dump.is_dir():
        wmap_w5 = json.loads((args.w5_dump / "model.safetensors.index.json").read_text())["weight_map"]
        w5_tensors: dict[str, torch.Tensor] = {}
        by_sh_w5: dict[str, list[str]] = {}
        for k in wmap_stock:
            if classify_swa_key(k, all_swa=args.all_swa_layers) is not None:
                by_sh_w5.setdefault(wmap_w5[k], []).append(k)
        for sh, ks in by_sh_w5.items():
            with safe_open(str(args.w5_dump / sh), framework="pt", device="cpu") as fw:
                for k in ks:
                    w5_tensors[k] = fw.get_tensor(k)
    else:
        w5_tensors = torch.load(args.w5_dump, map_location="cpu", weights_only=True)

    shards_to_keys: dict[str, list[str]] = {}
    for k, sh in wmap_stock.items():
        shards_to_keys.setdefault(sh, []).append(k)

    blended_counts = {"swa_attn": 0, "swa_ctrl": 0, "swa_q": 0, "mc_q": 0, "stock_exact": 0}
    symlinked_shards = 0
    written_shards = 0

    for sh, ks in sorted(shards_to_keys.items()):
        needs_mod = any(classify_swa_key(k, all_swa=args.all_swa_layers) is not None for k in ks)
        dst_sh = args.out_dir / sh
        if dst_sh.exists() or dst_sh.is_symlink():
            dst_sh.unlink()
        if not needs_mod:
            os.symlink((args.stock_dir / sh).resolve(), dst_sh)
            symlinked_shards += 1
            blended_counts["stock_exact"] += len(ks)
            continue

        out_sd: dict[str, torch.Tensor] = {}
        omni_cache: dict[str, torch.Tensor] = {}
        if omni_is_dir:
            needed_omni_shards: dict[str, list[str]] = {}
            for k in ks:
                if classify_swa_key(k, all_swa=args.all_swa_layers) is not None:
                    needed_omni_shards.setdefault(wmap_omni[k], []).append(k)
            for osh, oks in needed_omni_shards.items():
                with safe_open(str(args.omni_dir / osh), framework="pt", device="cpu") as fo:
                    for k in oks:
                        omni_cache[k] = fo.get_tensor(k)
        else:
            omni_cache = omni_pt_tensors

        with safe_open(str(args.stock_dir / sh), framework="pt", device="cpu") as fs:
            for k in ks:
                ts = fs.get_tensor(k)
                kind = classify_swa_key(k, all_swa=args.all_swa_layers)
                if kind is None:
                    out_sd[k] = ts
                    blended_counts["stock_exact"] += 1
                    continue
                to = omni_cache[k]
                tw = w5_tensors.get(k, to)
                alpha = (
                    args.alpha_attn
                    if kind == "swa_attn"
                    else (args.alpha_ctrl if kind == "swa_ctrl" else args.alpha_q)
                )
                w_w5 = args.w5_weight
                tgt = w_w5 * tw.float() + (1.0 - w_w5) * to.float()
                mixed = (1.0 - alpha) * ts.float() + alpha * tgt
                if kind == "mc_q":
                    # Restore 100% bit-exact Stock on Global Core rows {10, 11, 22, 23}
                    mixed[GLOBAL_MC_ROWS] = ts.float()[GLOBAL_MC_ROWS]
                out_sd[k] = mixed.to(ts.dtype).contiguous()
                blended_counts[kind] += 1

        save_file(out_sd, str(dst_sh))
        written_shards += 1
        del out_sd, omni_cache

    shutil.copy2(args.stock_dir / "model.safetensors.index.json", args.out_dir / "model.safetensors.index.json")
    for entry in sorted(args.stock_dir.iterdir()):
        if entry.name.endswith(".safetensors") or entry.name in (
            "model.safetensors.index.json",
            "attnres_2d_extra.pt",
            "unified_anyp_manifest.json",
        ):
            continue
        dst_e = args.out_dir / entry.name
        if dst_e.exists() or dst_e.is_symlink():
            if dst_e.is_dir() and not dst_e.is_symlink():
                shutil.rmtree(dst_e)
            else:
                dst_e.unlink()
        if entry.is_dir():
            shutil.copytree(entry, dst_e)
        else:
            shutil.copy2(entry, dst_e)

    extra_payload = build_dedup_extra(
        w5_extra_path=args.w5_extra,
        omni_extra_path=args.omni_extra,
        w5_weight=args.w5_weight,
        p1_scale=args.p1_scale,
        p1_ws_scale=args.p1_ws_scale,
        p2_scale=args.p2_scale,
        p2_ws_scale=args.p2_ws_scale,
        p3_scale=args.p3_scale,
        p3_ws_scale=args.p3_ws_scale,
        p4_scale=args.p4_scale,
        p4_ws_scale=args.p4_ws_scale,
        p4_final_taper=args.p4_final_taper,
    )
    extra_out = args.out_dir / "attnres_2d_extra.pt"
    torch.save(extra_payload, extra_out)
    extra_kb = extra_out.stat().st_size / 1024.0

    manifest = {
        "all_swa_layers": args.all_swa_layers,
        "alpha_attn": args.alpha_attn,
        "alpha_q": args.alpha_q,
        "alpha_ctrl": args.alpha_ctrl,
        "w5_weight": args.w5_weight,
        "p1_scale": args.p1_scale,
        "p1_ws_scale": args.p1_ws_scale,
        "p2_scale": args.p2_scale,
        "p2_ws_scale": args.p2_ws_scale,
        "p3_scale": args.p3_scale,
        "p3_ws_scale": args.p3_ws_scale,
        "p4_scale": args.p4_scale,
        "p4_ws_scale": args.p4_ws_scale,
        "p4_final_taper": args.p4_final_taper,
        "blended_counts": blended_counts,
        "written_shards": written_shards,
        "symlinked_shards": symlinked_shards,
        "extra_kb": round(extra_kb, 2),
    }
    (args.out_dir / "unified_anyp_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[build_unified_anyp_soup] Built {args.out_dir} | extra={extra_kb:.2f} KB | {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
