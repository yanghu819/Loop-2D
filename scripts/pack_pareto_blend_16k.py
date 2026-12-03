#!/usr/bin/env python3
"""Build a deterministically interleaved 16K Multi-Domain + Competition Math dataset.

Blends:
  - 9-Pillar Official/Agentic `packed_onpolicy_v8_16k` (GPQA/STEM, Coding/SWE, Multi-Turn Tool, Long-Context/Graph)
  - Native `Stock P=4` on-policy math `packed_onpolicy_t4_55m` (reshaped 2x8192 -> 16384 with exact doc_starts)
  - Verified Olympiad math `packed_math_sft_55m` (reshaped 2x8192 -> 16384 with exact doc_starts)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def _load_as_16k(data_dir: Path, split: str, max_seqs_16k: int | None = None):
    ids = np.load(data_dir / f"{split}_ids.npy", mmap_mode="r")
    lbl = np.load(data_dir / f"{split}_labels.npy", mmap_mode="r")
    ds = np.load(data_dir / f"{split}_docstarts.npy", mmap_mode="r")
    n, seq_len = ids.shape
    if seq_len == 16384:
        out_ids, out_lbl, out_ds = np.array(ids), np.array(lbl), np.array(ds)
    elif seq_len == 8192:
        n2 = (n // 2) * 2
        out_ids = np.array(ids[:n2]).reshape(n2 // 2, 16384)
        out_lbl = np.array(lbl[:n2]).reshape(n2 // 2, 16384)
        out_ds = np.array(ds[:n2]).reshape(n2 // 2, 16384)
        out_ds[:, 0] = True
        out_ds[:, 8192] = True
    else:
        raise ValueError(f"Unsupported seq_len={seq_len} in {data_dir}")
    if max_seqs_16k is not None and out_ids.shape[0] > max_seqs_16k:
        out_ids = out_ids[:max_seqs_16k]
        out_lbl = out_lbl[:max_seqs_16k]
        out_ds = out_ds[:max_seqs_16k]
    return out_ids, out_lbl, out_ds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8-dir", type=Path, required=True)
    ap.add_argument("--t4-math-dir", type=Path, required=True)
    ap.add_argument("--sft-math-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Train blend: 6,000 v8 9-pillar (16k) + 2,739 on-policy t4 math (16k) + 2,261 sft math (16k) = 11,000 x 16,384 (180.2M tokens)
    v8_tr = _load_as_16k(args.v8_dir, "train", max_seqs_16k=6000)
    t4_tr = _load_as_16k(args.t4_math_dir, "train", max_seqs_16k=2739)
    sft_tr = _load_as_16k(args.sft_math_dir, "train", max_seqs_16k=2261)

    tr_ids = np.concatenate([v8_tr[0], t4_tr[0], sft_tr[0]], axis=0)
    tr_lbl = np.concatenate([v8_tr[1], t4_tr[1], sft_tr[1]], axis=0)
    tr_ds = np.concatenate([v8_tr[2], t4_tr[2], sft_tr[2]], axis=0)
    perm = rng.permutation(tr_ids.shape[0])
    tr_ids, tr_lbl, tr_ds = tr_ids[perm], tr_lbl[perm], tr_ds[perm]

    # Val blend: 90 v8 9-pillar + 55 on-policy t4 math + 55 sft math = 200 x 16,384
    v8_va = _load_as_16k(args.v8_dir, "val", max_seqs_16k=90)
    t4_va = _load_as_16k(args.t4_math_dir, "val", max_seqs_16k=55)
    sft_va = _load_as_16k(args.sft_math_dir, "val", max_seqs_16k=55)
    va_ids = np.concatenate([v8_va[0], t4_va[0], sft_va[0]], axis=0)
    va_lbl = np.concatenate([v8_va[1], t4_va[1], sft_va[1]], axis=0)
    va_ds = np.concatenate([v8_va[2], t4_va[2], sft_va[2]], axis=0)

    np.save(args.out_dir / "train_ids.npy", tr_ids)
    np.save(args.out_dir / "train_labels.npy", tr_lbl)
    np.save(args.out_dir / "train_docstarts.npy", tr_ds)
    np.save(args.out_dir / "val_ids.npy", va_ids)
    np.save(args.out_dir / "val_labels.npy", va_lbl)
    np.save(args.out_dir / "val_docstarts.npy", va_ds)

    manifest = {
        "seq_len": 16384,
        "train_seqs": int(tr_ids.shape[0]),
        "val_seqs": int(va_ids.shape[0]),
        "train_total_tokens": int(tr_ids.size),
        "train_asst_tokens": int((tr_lbl >= 0).sum()),
        "val_asst_tokens": int((va_lbl >= 0).sum()),
        "mix": {
            "v8_9pillar_16k": int(v8_tr[0].shape[0]),
            "onpolicy_t4_math_16k": int(t4_tr[0].shape[0]),
            "sft_math_16k": int(sft_tr[0].shape[0]),
        },
        "seed": args.seed,
    }
    (args.out_dir / "packing_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[pack_pareto_blend_16k] Done -> {args.out_dir}: {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
