#!/usr/bin/env python3
"""Export zero-shot Core-Only + Fixed-Lambda surgical cartridge or checkpoint from any 2D-AttnRes checkpoint.

Zeroes Prelude gates (g_h_pre_*) and Postlude gates (g_h_post_*, g_h_final), replaces learned
theta_lambda with 0-param fixed init_multiscale_lambda_logits(D, 0.25, 0.95), and optionally
keeps only Core Attention gates (--core-att-only) or strips Pass-0 ws_state (--drop-ws).
Supports both direct .pt cartridge paths (--src / --dst) and full checkpoint directories
(--src-ckpt / --out-ckpt with optional --preset {p1_120s,p2_24s,p3_36s}).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from loop2d.pool import init_multiscale_lambda_logits


def _resolve_extra_pt(p: Path) -> Path:
    return (p / "attnres_2d_extra.pt") if p.is_dir() else p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", "--src-ckpt", dest="src", type=Path, required=True)
    ap.add_argument("--dst", "--out-ckpt", dest="dst", type=Path, required=True)
    ap.add_argument("--preset", type=str, choices=["p1_120s", "p2_24s", "p3_36s", "p3_168s"], default=None)
    ap.add_argument("--core-att-only", action="store_true")
    ap.add_argument("--drop-ws", action="store_true")
    args = ap.parse_args()

    core_att_only = bool(args.core_att_only or args.preset in {"p2_24s", "p3_36s"})
    drop_ws = bool(args.drop_ws or args.preset in {"p2_24s", "p3_36s", "p3_168s"})

    src_pt = _resolve_extra_pt(args.src)
    raw = torch.load(src_pt, map_location="cpu", weights_only=False)
    st_in = raw.get("attnres_2d_state") or raw.get("state_dict") or raw if isinstance(raw, dict) else raw
    st = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in dict(st_in).items()}

    for k in ("g_h_pre_att", "g_h_pre_mlp", "g_h_post_att", "g_h_post_mlp", "g_h_final"):
        if k in st:
            st[k] = torch.zeros_like(st[k])
    if core_att_only:
        for k in ("g_h_core_mlp", "g_h_msg_pool", "g_h_msg0_pool"):
            if k in st:
                st[k] = torch.zeros_like(st[k])
    if drop_ws:
        for k in ("g_h_msg0", "g_h_msg0_pool"):
            st.pop(k, None)

    if "theta_lambda" in st and isinstance(st["theta_lambda"], torch.Tensor):
        tl = st["theta_lambda"]
        dim = int(tl.shape[-1])
        lam_1d = init_multiscale_lambda_logits(dim, 0.25, 0.95)
        st["theta_lambda"] = lam_1d.unsqueeze(0).repeat(tl.shape[0], 1) if tl.ndim == 2 else lam_1d
    else:
        st["theta_lambda"] = init_multiscale_lambda_logits(2304, 0.25, 0.95)

    active_keys = [
        k for k in ("g_h_core_att", "g_h_core_mlp", "g_h_msg_pool", "g_h_msg0", "g_h_msg0_pool")
        if k in st and isinstance(st[k], torch.Tensor) and float(st[k].abs().max().item()) > 0.0
    ]
    kept_nonzero = sum(int(st[k].numel()) for k in active_keys)

    mode = "attnres_2d_grid" if drop_ws else (raw.get("mode", "attnres_2d") if isinstance(raw, dict) else "attnres_2d")
    lp = int(raw.get("loop_num_passes", st["g_h_core_att"].shape[1] if "g_h_core_att" in st else 1)) if isinstance(raw, dict) else 1
    payload = {
        "mode": mode,
        "loop_num_passes": lp,
        "trainable_added_params": kept_nonzero,
        "core_only_jacobi": True,
        "fixed_lambda": True,
        "core_att_only": core_att_only,
        "attnres_2d_state": st,
        "meta": {
            "preset": args.preset,
            "core_only_jacobi": True,
            "fixed_lambda": True,
            "active_keys": active_keys,
            "nonzero_scalars": kept_nonzero,
        },
    }

    if args.src.is_dir() and args.dst.suffix != ".pt":
        args.dst.mkdir(parents=True, exist_ok=True)
        for item in args.src.iterdir():
            if item.name == "attnres_2d_extra.pt":
                continue
            target = args.dst / item.name
            if target.exists() or target.is_symlink():
                target.unlink()
            try:
                os.symlink(item.resolve(), target)
            except OSError:
                if item.is_file():
                    shutil.copy2(item, target)
        dst_pt = args.dst / "attnres_2d_extra.pt"
    else:
        args.dst.parent.mkdir(parents=True, exist_ok=True)
        dst_pt = args.dst

    torch.save(payload, dst_pt)
    print(f"[export_surgical_minimal] wrote {dst_pt} | keys={active_keys} | scalars={kept_nonzero} ({kept_nonzero*4} B)", flush=True)


if __name__ == "__main__":
    main()
