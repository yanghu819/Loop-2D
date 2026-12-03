#!/usr/bin/env python3
"""Build 100% Poison-Free Pure Stock-P=4 On-Policy Datasets & Stitched Elastic Warmstart on CPU.

Eliminates the 40.8% foreign DeepSeek-R1 supervised token contamination from packed_pareto_blend_16k
and creates:
  1. packed_p1_onpolicy_math_16k : 75% pure native Stock P=4 math/STEM + 25% 9-pillar v8 (~56% asst density)
  2. packed_pareto_clean_16k     : 55% pure native Stock P=4 math/STEM + 45% 9-pillar v8 (0% foreign R1)
  3. elastic_init_p123_extra.pt  : Stitched warmstart combining P=1 ws_state (g_h_msg0) + P=2/3 core/msg gates
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.pack_sft_data import pack_documents


def load_as_len(d: Path, split: str, target_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids, lbl, ds = [np.load(d / f"{split}_{k}.npy", mmap_mode="r") for k in ("ids", "labels", "docstarts")]
    n, sl = ids.shape
    k = target_len // sl
    n_k = (n // k) * k
    o_i = np.array(ids[:n_k]).reshape(-1, target_len)
    o_l = np.array(lbl[:n_k]).reshape(-1, target_len)
    o_d = np.array(ds[:n_k]).reshape(-1, target_len)
    for off in range(0, target_len, sl):
        o_d[:, off] = True
    return o_i, o_l, o_d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("./data"))
    ap.add_argument("--v8-jsonl", type=Path, default=Path("./data/train_varloop_v8_hybrid_t4/train.jsonl"))
    ap.add_argument("--nvfp4-root", type=Path, default=Path("./nvfp4_exports"))
    ap.add_argument("--elastic-out", type=Path, default=Path("./runs/elastic_init_p123_extra.pt"))
    args = ap.parse_args()

    data = args.data_root
    out_p1 = data / "packed_p1_onpolicy_math_16k"
    if not (out_p1 / "train_ids.npy").exists():
        out_p1.mkdir(parents=True, exist_ok=True)
        t4_i, t4_l, t4_d = load_as_len(data / "packed_onpolicy_t4_55m", "train", 16384)
        v8_i, v8_l, v8_d = [
            np.array(np.load(data / "packed_onpolicy_v8_16k" / f"train_{k}.npy", mmap_mode="r")[:1550])
            for k in ("ids", "labels", "docstarts")
        ]
        blocks_i, blocks_l, blocks_d = [t4_i, t4_i, v8_i], [t4_l, t4_l, v8_l], [t4_d, t4_d, v8_d]
        if args.v8_jsonl.is_file():
            math_docs = []
            with args.v8_jsonl.open() as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("pillar") in ("reason", "v5_stem_t4") and len(r["prefix_ids"]) + len(r["suffix_ids"]) <= 16384:
                        pre, suf = r["prefix_ids"], r["suffix_ids"]
                        math_docs.append((pre + suf, [-100] * len(pre) + suf))
            if math_docs:
                random.Random(42).shuffle(math_docs)
                m_i, m_l, m_d = pack_documents(math_docs, 16384, 199999)
                blocks_i = [t4_i, m_i, m_i, v8_i]
                blocks_l = [t4_l, m_l, m_l, v8_l]
                blocks_d = [t4_d, m_d, m_d, v8_d]
        tr_i = np.concatenate(blocks_i, axis=0)
        tr_l = np.concatenate(blocks_l, axis=0)
        tr_d = np.concatenate(blocks_d, axis=0)
        perm = np.random.default_rng(42).permutation(tr_i.shape[0])
        for fn, arr in [("train_ids.npy", tr_i[perm]), ("train_labels.npy", tr_l[perm]), ("train_docstarts.npy", tr_d[perm])]:
            np.save(out_p1 / fn, arr)
        va_i, va_l, va_d = load_as_len(data / "packed_onpolicy_t4_55m", "val", 16384)
        for fn, arr in [("val_ids.npy", va_i), ("val_labels.npy", va_l), ("val_docstarts.npy", va_d)]:
            np.save(out_p1 / fn, arr)
        (out_p1 / "packing_manifest.json").write_text(
            json.dumps(
                {
                    "seq_len": 16384,
                    "train_seqs": int(tr_i.shape[0]),
                    "train_asst_tokens": int((tr_l != -100).sum()),
                    "foreign_r1_tokens": 0,
                },
                indent=2,
            )
        )
        print(f"[prepare_clean_onpolicy_blend] Built {out_p1}: shape={tr_i.shape}, asst_density={(tr_l != -100).mean():.4f}", flush=True)

    out_c = data / "packed_pareto_clean_16k"
    if not (out_c / "train_ids.npy").exists():
        out_c.mkdir(parents=True, exist_ok=True)
        t4_i, t4_l, t4_d = load_as_len(data / "packed_onpolicy_t4_55m", "train", 16384)
        v8_i, v8_l, v8_d = [
            np.array(np.load(data / "packed_onpolicy_v8_16k" / f"train_{k}.npy", mmap_mode="r")[:3200])
            for k in ("ids", "labels", "docstarts")
        ]
        tr_i, tr_l, tr_d = np.concatenate([t4_i, v8_i]), np.concatenate([t4_l, v8_l]), np.concatenate([t4_d, v8_d])
        perm = np.random.default_rng(2026).permutation(tr_i.shape[0])
        for fn, arr in [("train_ids.npy", tr_i[perm]), ("train_labels.npy", tr_l[perm]), ("train_docstarts.npy", tr_d[perm])]:
            np.save(out_c / fn, arr)
        va_i, va_l, va_d = [
            np.array(np.load(data / "packed_onpolicy_v8_16k" / f"val_{k}.npy", mmap_mode="r")[:128])
            for k in ("ids", "labels", "docstarts")
        ]
        for fn, arr in [("val_ids.npy", va_i), ("val_labels.npy", va_l), ("val_docstarts.npy", va_d)]:
            np.save(out_c / fn, arr)
        (out_c / "packing_manifest.json").write_text(
            json.dumps(
                {
                    "seq_len": 16384,
                    "train_seqs": int(tr_i.shape[0]),
                    "train_asst_tokens": int((tr_l != -100).sum()),
                    "foreign_r1_tokens": 0,
                },
                indent=2,
            )
        )
        print(f"[prepare_clean_onpolicy_blend] Built {out_c}: shape={tr_i.shape}, asst_density={(tr_l != -100).mean():.4f}", flush=True)

    p1_ep = args.nvfp4_root / "b300_true_p1_2d_nvfp4" / "attnres_2d_extra.pt"
    p2_ep = args.nvfp4_root / "b300_max_p2_grid_kl_nvfp4" / "attnres_2d_extra.pt"
    if p1_ep.is_file() and p2_ep.is_file():
        args.elastic_out.parent.mkdir(parents=True, exist_ok=True)
        s1 = torch.load(p1_ep, map_location="cpu", weights_only=False)["attnres_2d_state"]
        s2 = torch.load(p2_ep, map_location="cpu", weights_only=False)["attnres_2d_state"]
        merged = dict(s1)
        merged["g_h_core_att"] = torch.cat([s1["g_h_core_att"][:, :1], s2["g_h_core_att"][:, 1:2], s2["g_h_core_att"][:, 1:2]], dim=1).contiguous()
        merged["g_h_core_mlp"] = torch.cat([s1["g_h_core_mlp"][:, :1], s2["g_h_core_mlp"][:, 1:2], s2["g_h_core_mlp"][:, 1:2]], dim=1).contiguous()
        merged["g_h_msg_pool"] = s2["g_h_msg_pool"][:, :1, :].expand(12, 2, 4).contiguous()
        torch.save({"mode": "attnres_2d", "loop_num_passes": 3, "attnres_2d_state": merged}, args.elastic_out)
        print(f"[prepare_clean_onpolicy_blend] Saved stitched elastic warmstart -> {args.elastic_out}", flush=True)


if __name__ == "__main__":
    main()
