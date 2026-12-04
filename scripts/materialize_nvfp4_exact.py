#!/usr/bin/env python3
"""Losslessly materialize an HF mixed-precision directory on CPU from NVFP4 + sharded BF16 base.

Preserves exact FP32 precision on all FP32 NVFP4 tensors (AttnRes queries, router biases,
L2-clip scales, cross-pass queries) with zero GPU memory usage (~18s on CPU), and optionally
restores Stock FP32 Global-Attention queries (`--restore-global-fp32`).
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-nvfp4", type=Path, required=True)
    ap.add_argument("--base-bf16", type=Path, required=True)
    ap.add_argument("--stock-nvfp4", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--restore-global-fp32", action="store_true")
    args = ap.parse_args()

    if (args.out_dir / "READY").is_file() and (args.out_dir / "model.safetensors.index.json").is_file():
        print(f"[materialize_nvfp4_exact] Already materialized: {args.out_dir}", flush=True)
        return

    t0 = time.time()
    nv_sf = args.src_nvfp4 / "model-00001-of-00001.safetensors"
    stk_dir = args.stock_nvfp4 if args.stock_nvfp4 is not None else args.src_nvfp4
    stk_sf = stk_dir / "model-00001-of-00001.safetensors"

    rev: dict[str, str] = {
        "model.embed_tokens.weight": "model.llm.embed.weight",
        "model.embed_tokens.embed_norm.weight": "model.llm.embed_norm.weight",
        "model.norm.weight": "model.llm.norm.weight",
        "model.final_input.query": "model.llm.attn_res.output_query",
    }
    for i in range(24):
        hp, op = f"model.layers.{i}", f"model.llm.layers.{i}"
        rev.update({
            f"{hp}.self_attn.q_proj.linear.weight": f"{op}.attn.wq_du.weight",
            f"{hp}.self_attn.k_proj.linear.weight": f"{op}.attn.wk_dv.weight",
            f"{hp}.self_attn.v_proj.linear.weight": f"{op}.attn.wv_dv.weight",
            f"{hp}.self_attn.o_proj.linear.weight": f"{op}.attn.wo_ud.weight",
            f"{hp}.self_attn.o_proj.gate_proj.weight": f"{op}.attn.gate_attn.weight",
            f"{hp}.self_attn.q_proj.norm.scale": f"{op}.attn.q_l2_clip.scale",
            f"{hp}.self_attn.relative_position_bias.norm.scale": f"{op}.attn.rel_l2_clip.scale",
            f"{hp}.self_attn.relative_position_bias.linear.weight": f"{op}.attn.wr_du.weight",
            f"{hp}.self_attn.relative_position_bias.proj": f"{op}.attn.rel_logits_proj.proj",
            f"{hp}.self_attn.sink_proj.weight": f"{op}.attn.attn_sink_proj.weight",
            f"{hp}.self_attn.k_proj.sconv.conv1d.weight": f"{op}.attn.k_sconv.weight",
            f"{hp}.self_attn.v_proj.sconv.conv1d.weight": f"{op}.attn.v_sconv.weight",
            f"{hp}.self_attn.k_proj.sconv.static_weight": f"{op}.attn.k_sconv.static_w",
            f"{hp}.self_attn.k_proj.sconv.weight_proj.weight": f"{op}.attn.k_sconv.weight_proj",
            f"{hp}.self_attn.v_proj.sconv.static_weight": f"{op}.attn.v_sconv.static_w",
            f"{hp}.self_attn.v_proj.sconv.weight_proj.weight": f"{op}.attn.v_sconv.weight_proj",
            f"{hp}.post_attention_convolution.conv1d.weight": f"{op}.attn_sconv.weight",
            f"{hp}.post_mlp_convolution.conv1d.weight": f"{op}.mlp_sconv.weight",
            f"{hp}.mlp.gate.weight": f"{op}.mlp.gate.weight",
            f"{hp}.mlp.gate.e_score_correction_bias": f"{op}.mlp.gate.bias",
            f"{hp}.post_attention_layernorm.weight": f"{op}.mlp_norm.weight",
            f"{hp}.input_layernorm.weight": f"{op}.attn_norm.weight",
            f"{hp}.q_input_layernorm.weight": f"{op}.q_input_norm.weight",
            f"{hp}.k_input_layernorm.weight": f"{op}.k_input_norm.weight",
            f"{hp}.v_input_layernorm.weight": f"{op}.v_input_norm.weight",
            f"{hp}.mlp_input.query": f"model.llm.attn_res.mlp_queries.{i}",
        })
        if i > 0:
            rev[f"{hp}.attention_input.query"] = f"model.llm.attn_res.attn_queries.{i - 1}"
        for h_mg, o_mg in [
            ("q_message_gate", "attn"),
            ("k_message_gate", "k"),
            ("v_message_gate", "v"),
            ("mlp_message_gate", "mlp"),
        ]:
            for h_s, o_s in [
                ("down_proj.weight", "down_weight"),
                ("forget_gate_proj.weight", "forget_weight"),
                ("message_gate_proj.weight", "gain_weight"),
            ]:
                rev[f"{hp}.{h_mg}.{h_s}"] = f"{op}.controllers.{o_mg}.{o_s}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx_obj = json.loads((args.base_bf16 / "model.safetensors.index.json").read_text())
    wmap = idx_obj["weight_map"]
    by_sh: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        by_sh.setdefault(sh, []).append(k)

    def _restore_frozen_fp32(t_nv: torch.Tensor, t_stk: torch.Tensor) -> torch.Tensor:
        if not args.restore_global_fp32 or t_stk.dtype != torch.float32 or t_nv.shape != t_stk.shape:
            return t_nv
        nv_f = t_nv.float()
        stk_f = t_stk.float()
        nv_bf = t_nv.to(torch.bfloat16).float()
        unchanged = (nv_f == stk_f) | ((nv_f == nv_bf) & (nv_bf == stk_f.to(torch.bfloat16).float()))
        return torch.where(unchanged, stk_f, nv_f) if bool(unchanged.any()) else t_nv

    replaced = 0
    total_bytes = 0
    with safe_open(str(nv_sf), framework="pt", device="cpu") as fnv, safe_open(str(stk_sf), framework="pt", device="cpu") as fstk:
        nv_keys = set(fnv.keys())
        mq_q = _restore_frozen_fp32(
            fnv.get_tensor("model.llm.middle_cycle_cross_pass_queries"),
            fstk.get_tensor("model.llm.middle_cycle_cross_pass_queries"),
        ).view(12, 2, -1).float().clone()
        mq_kv = _restore_frozen_fp32(
            fnv.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries"),
            fstk.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries"),
        ).view(12, 2, -1).float().clone()
        mq_full = torch.empty((12, 4, mq_q.shape[-1]), dtype=torch.float32)
        mq_full[:, [0, 3], :] = mq_q
        mq_full[:, [1, 2], :] = mq_kv
        unemb = fnv.get_tensor("model.llm.unembed.weight")

        for sh, keys in sorted(by_sh.items()):
            out_sd: dict[str, torch.Tensor] = {}
            with safe_open(str(args.base_bf16 / sh), framework="pt", device="cpu") as fbf:
                for hk in keys:
                    tb = fbf.get_tensor(hk)
                    if hk == "lm_head.weight":
                        out_t = unemb[: tb.shape[0]].to(torch.bfloat16).contiguous()
                        replaced += 1
                    elif hk == "model.message_input.query":
                        out_t = mq_full.contiguous()
                        replaced += 1
                    elif hk in rev and rev[hk] in nv_keys:
                        ok = rev[hk]
                        src_t = _restore_frozen_fp32(fnv.get_tensor(ok), fstk.get_tensor(ok))
                        if tuple(src_t.shape) != tuple(tb.shape):
                            if src_t.ndim == 2 and tuple(src_t.t().shape) == tuple(tb.shape):
                                src_t = src_t.t()
                            elif src_t.ndim == 2 and tuple(src_t.t().unsqueeze(1).shape) == tuple(tb.shape):
                                src_t = src_t.t().unsqueeze(1)
                            elif src_t.ndim == 2 and tuple(src_t.unsqueeze(1).shape) == tuple(tb.shape):
                                src_t = src_t.unsqueeze(1)
                            else:
                                raise AssertionError(f"Shape mismatch {hk} ({tb.shape}) vs {ok} ({src_t.shape})")
                        out_t = src_t.contiguous()
                        replaced += 1
                    else:
                        out_t = tb
                    out_sd[hk] = out_t
                    total_bytes += out_t.numel() * out_t.element_size()
            save_file(out_sd, str(args.out_dir / sh))

    out_idx = {"metadata": {"total_size": total_bytes}, "weight_map": wmap}
    (args.out_dir / "model.safetensors.index.json").write_text(json.dumps(out_idx, indent=2) + "\n")
    for fn in os.listdir(args.base_bf16):
        if fn.endswith(".safetensors") or fn in ("model.safetensors.index.json", "READY"):
            continue
        s, d = args.base_bf16 / fn, args.out_dir / fn
        if d.exists():
            shutil.rmtree(d) if d.is_dir() else d.unlink()
        shutil.copytree(s, d) if s.is_dir() else shutil.copy2(s, d)
    if (args.src_nvfp4 / "attnres_2d_extra.pt").is_file():
        shutil.copy2(args.src_nvfp4 / "attnres_2d_extra.pt", args.out_dir / "attnres_2d_extra.pt")
    (args.out_dir / "READY").write_text("ok\n")
    print(
        f"[materialize_nvfp4_exact] Wrote {args.out_dir} ({replaced} non-expert tensors replaced, {total_bytes/1e9:.2f} GB) in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
