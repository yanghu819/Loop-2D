#!/usr/bin/env python3
"""Pack pre-tokenized 9-pillar on-policy `TML-d24-varloop` trajectories (`prefix_ids` + `suffix_ids`).

Packs all 9 authoritative pillars (`reason`, `v5_stem_t4`, `v5_coding_t4`, `tool`, `procedural`,
`ultralong_graph`, `ultralong_recall`, `long`, `v5_longdoc_t4`) at `--seq-len 16384` or `32768`
so long-context, multi-turn tool-use, coding, STEM, and reasoning trajectories remain intact
instead of being dropped at `seq_len = 8192`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from scripts.pack_sft_data import pack_documents


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", type=Path, required=True, help="One or more train.jsonl files with prefix_ids + suffix_ids")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--pad-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    docs: list[tuple[list[int], list[int]]] = []
    seen_ids: set[str] = set()
    kept_pillars: Counter[str] = Counter()
    kept_asst_by_pillar: Counter[str] = Counter()
    dropped_overlen = 0
    scanned = 0

    for fp in args.inputs:
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                scanned += 1
                r = json.loads(line)
                rid = str(r.get("id", f"{fp.name}_{scanned}"))
                if rid in seen_ids:
                    continue
                pre = r.get("prefix_ids")
                suf = r.get("suffix_ids")
                if not isinstance(pre, list) or not isinstance(suf, list) or len(suf) < 8:
                    continue
                tot = len(pre) + len(suf)
                if tot > args.seq_len:
                    # If prefix is ultra-long (> seq_len), keep ONLY if we do NOT corrupt assistant suffix;
                    # strictly drop overlen so prompt integrity is 100% preserved.
                    dropped_overlen += 1
                    continue
                seen_ids.add(rid)
                ids = pre + suf
                lbl = ([-100] * len(pre)) + suf
                pil = str(r.get("pillar", "unknown"))
                kept_pillars[pil] += 1
                kept_asst_by_pillar[pil] += len(suf)
                docs.append((ids, lbl))

    rng = random.Random(args.seed)
    rng.shuffle(docs)
    n_val = max(32, int(len(docs) * args.val_ratio))
    val_docs = docs[:n_val]
    train_docs = docs[n_val:]

    tr_ids, tr_lbl, tr_doc = pack_documents(train_docs, args.seq_len, args.pad_id)
    va_ids, va_lbl, va_doc = pack_documents(val_docs, args.seq_len, args.pad_id)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.out_dir / "train_ids.npy", tr_ids)
    np.save(args.out_dir / "train_labels.npy", tr_lbl)
    np.save(args.out_dir / "train_docstarts.npy", tr_doc)
    np.save(args.out_dir / "val_ids.npy", va_ids)
    np.save(args.out_dir / "val_labels.npy", va_lbl)
    np.save(args.out_dir / "val_docstarts.npy", va_doc)

    manifest = {
        "seq_len": args.seq_len,
        "inputs": [str(x) for x in args.inputs],
        "raw_records_scanned": scanned,
        "kept_documents": len(docs),
        "dropped_overlen": dropped_overlen,
        "pillars_docs": dict(kept_pillars),
        "pillars_assistant_tokens": dict(kept_asst_by_pillar),
        "train_seqs": int(tr_ids.shape[0]),
        "train_total_tokens": int(tr_ids.size),
        "train_assistant_tokens": int((tr_lbl != -100).sum()),
        "val_seqs": int(va_ids.shape[0]),
        "val_total_tokens": int(va_ids.size),
        "val_assistant_tokens": int((va_lbl != -100).sum()),
    }
    (args.out_dir / "packing_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
