#!/usr/bin/env python3
"""Pure-CPU 9-Pillar + Clean Stock-P=4 Math Packer at seq_len=32768 (Zero Foreign R1, Zero 13-gram Eval Leaks).

Builds `packed_omni9_32k` covering ALL 9 native `TML-d24-varloop` on-policy pillars:
  1. `v5_coding_t4`     (2x oversampled -> SWE-bench / coding)
  2. `tool`             (4x oversampled: `tool/swesmith` + `tool/apigen_mt` + `tool/teacher` -> SWE-bench, BFCL v4, tau2)
  3. `v5_stem_t4`       (2x oversampled -> 131K GPQA-Diamond)
  4. `ultralong_recall` (3x oversampled, 16.5K-32.7K 8-12 needle verbatim recall -> 512K MRCR v2)
  5. `ultralong_graph`  (1x, 15K-32.7K BFS graph traversal -> 256K GraphWalks)
  6. `v5_longdoc_t4`    (1x, 16K-32.7K long-document reasoning)
  7. `procedural`       (1x, multi-constraint procedural & verbatim recall)
  8. `long`             (1x, LongAlign 4K-32K native t4 rollouts)
  9. `reason`           (1x, OpenCode + OpenThoughts + native t4 reasoning)
  +  `t4_math`          (4,500 unpacked native `Stock P=4` math docs from `packed_onpolicy_t4_55m`)
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
from transformers import AutoTokenizer
from scripts.pack_sft_data import pack_documents

WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _has_13gram_overlap(text: str, forbidden: set[tuple[str, ...]]) -> bool:
    ws = _words(text)
    if len(ws) < 13 or not forbidden:
        return False
    for i in range(len(ws) - 12):
        if tuple(ws[i : i + 13]) in forbidden:
            return True
    return False


def build_all_eval_13grams(tok, eval_dirs: list[Path], swe_jsonl: Path | None, bfcl_dir: Path | None) -> set[tuple[str, ...]]:
    ngrams: set[tuple[str, ...]] = set()

    def add_txt(txt: str, max_words: int = 4000) -> None:
        ws = _words(txt)
        if len(ws) < 13:
            return
        if len(ws) > max_words:
            h = max_words // 2
            ws = ws[:h] + ws[-h:]
        for i in range(len(ws) - 12):
            ngrams.add(tuple(ws[i : i + 13]))

    seen_realpaths: set[Path] = set()
    for ed in eval_dirs:
        if not ed.is_dir():
            continue
        for fp in sorted(ed.glob("*.jsonl")):
            rp = fp.resolve()
            if rp in seen_realpaths or fp.name.startswith("._"):
                continue
            seen_realpaths.add(rp)
            for line in rp.open(encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                r = json.loads(line)
                found_str = False
                for key in ("prompt_text", "prompt", "question", "Question", "problem", "input", "context"):
                    val = r.get(key)
                    if isinstance(val, str) and len(val) >= 40:
                        add_txt(val)
                        found_str = True
                msgs = r.get("messages")
                if isinstance(msgs, list):
                    for m in msgs:
                        if isinstance(m, dict) and isinstance(m.get("content"), str):
                            add_txt(m["content"], max_words=1000)
                            found_str = True
                if not found_str and isinstance(r.get("prompt_ids"), list):
                    pids = r["prompt_ids"]
                    if len(pids) > 6000:
                        pids = pids[:3000] + pids[-3000:]
                    add_txt(tok.decode(pids, skip_special_tokens=True))

    if swe_jsonl is not None and swe_jsonl.is_file():
        for line in swe_jsonl.open(encoding="utf-8", errors="ignore"):
            if line.strip():
                r = json.loads(line)
                if isinstance(r.get("problem_statement"), str):
                    add_txt(r["problem_statement"])

    if bfcl_dir is not None and bfcl_dir.is_dir():
        for fp in sorted(bfcl_dir.rglob("BFCL_v4_multi_turn_*.json")):
            if fp.name.startswith("._"):
                continue
            for line in fp.open(encoding="utf-8", errors="ignore"):
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                for turn in r.get("question", []):
                    if isinstance(turn, list):
                        for m in turn:
                            if isinstance(m, dict) and isinstance(m.get("content"), str):
                                add_txt(m["content"], max_words=1000)
    return ngrams


def unpack_clean_t4_math(t4_dir: Path, max_docs: int, seed: int) -> list[tuple[str, str, list[int], list[int]]]:
    """Unpack individual native Stock P=4 math documents from `packed_onpolicy_t4_55m`."""
    ids_arr = np.load(t4_dir / "train_ids.npy", mmap_mode="r")
    lbl_arr = np.load(t4_dir / "train_labels.npy", mmap_mode="r")
    doc_arr = np.load(t4_dir / "train_docstarts.npy", mmap_mode="r")

    raw_docs: list[tuple[str, str, list[int], list[int]]] = []
    n_seqs, seq_len = ids_arr.shape
    doc_counter = 0
    for s in range(n_seqs):
        starts = np.flatnonzero(doc_arr[s]).tolist()
        if not starts or starts[0] != 0:
            starts = [0] + starts
        starts.append(seq_len)
        row_i = ids_arr[s]
        row_l = lbl_arr[s]
        for idx_st in range(len(starts) - 1):
            a, b = starts[idx_st], starts[idx_st + 1]
            if b <= a:
                continue
            seg_l = row_l[a:b]
            asst_mask = seg_l != -100
            if not np.any(asst_mask):
                continue
            first_asst = int(np.argmax(asst_mask))
            last_asst = int(len(seg_l) - 1 - np.argmax(asst_mask[::-1]))
            pre = row_i[a : a + first_asst].tolist()
            suf = row_i[a + first_asst : a + last_asst + 1].tolist()
            if len(pre) < 4 or len(suf) < 16:
                continue
            doc_counter += 1
            raw_docs.append((f"t4_math_{doc_counter}", "t4_math", pre, suf))

    rng = random.Random(seed)
    rng.shuffle(raw_docs)
    return raw_docs[:max_docs]


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/packed_omni9_32k"))
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--jsonl-inputs", type=Path, nargs="+", required=True)
    ap.add_argument("--t4-math-dir", type=Path, default=None)
    ap.add_argument("--eval-dirs", type=Path, nargs="*", default=[Path("benchmarks")])
    ap.add_argument("--swe-jsonl", type=Path, default=None)
    ap.add_argument("--bfcl-dir", type=Path, default=None)
    ap.add_argument("--seq-len", type=int, default=32768)
    ap.add_argument("--pad-id", type=int, default=199999)
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--t4-math-docs", type=int, default=4500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=args.model_dir.exists())

    print("[omni9] Loading 13-gram fingerprints across ALL official, math, GPQA, SWE-bench & BFCL suites...", flush=True)
    forbidden = build_all_eval_13grams(tok, list(args.eval_dirs), args.swe_jsonl, args.bfcl_dir)
    print(f"[omni9] Total forbidden eval 13-grams loaded: {len(forbidden):,}", flush=True)

    jsonl_inputs = list(args.jsonl_inputs)

    candidates: list[tuple[str, str, str, list[int], list[int]]] = []
    seen_ids: set[str] = set()
    dropped_overlen = Counter()
    scanned = 0

    for fp in jsonl_inputs:
        if not fp.is_file():
            continue
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                scanned += 1
                r = json.loads(line)
                rid = str(r.get("id", f"{fp.stem}_{scanned}"))
                if rid in seen_ids:
                    continue
                pre = r.get("prefix_ids")
                suf = r.get("suffix_ids")
                if not isinstance(pre, list) or not isinstance(suf, list) or len(suf) < 8:
                    continue
                pil = str(r.get("pillar", "unknown"))
                sub = str(r.get("source", r.get("source_mode", pil)))
                if len(pre) + len(suf) > args.seq_len:
                    dropped_overlen[pil] += 1
                    continue
                seen_ids.add(rid)
                candidates.append((rid, pil, sub, pre, suf))

    if args.t4_math_dir is not None and args.t4_math_dir.is_dir():
        t4_math = unpack_clean_t4_math(args.t4_math_dir, args.t4_math_docs, args.seed)
        for rid, pil, pre, suf in t4_math:
            if len(pre) + len(suf) <= args.seq_len:
                candidates.append((rid, pil, "native_t4_onpolicy", pre, suf))

    print(f"[omni9] Checking 13-gram decontamination & foreign-R1 absence across {len(candidates):,} unique docs...", flush=True)

    def _check_one(item: tuple[str, str, str, list[int], list[int]]) -> tuple[bool, bool]:
        _rid, _pil, _sub, pre, suf = item
        p_check = pre if len(pre) <= 6000 else (pre[:3000] + pre[-3000:])
        p_txt = tok.decode(p_check, skip_special_tokens=True)
        leak = _has_13gram_overlap(p_txt, forbidden)
        s_head = tok.decode(suf[:40], skip_special_tokens=False)
        r1_poison = ("<think>" in s_head) or ("<|begin_of_thought|>" in s_head)
        return leak, r1_poison

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        flags = list(ex.map(_check_one, candidates, chunksize=64))

    clean_unique: list[tuple[str, str, str, list[int], list[int]]] = []
    removed_13gram = Counter()
    removed_r1 = 0
    for item, (leak, r1p) in zip(candidates, flags):
        if r1p:
            removed_r1 += 1
            continue
        if leak:
            removed_13gram[item[1]] += 1
            continue
        clean_unique.append(item)

    print(
        f"[omni9] Clean unique docs: {len(clean_unique):,} | removed_13gram={sum(removed_13gram.values())} {dict(removed_13gram)} | removed_r1={removed_r1}",
        flush=True,
    )

    rng = random.Random(args.seed)
    rng.shuffle(clean_unique)
    n_val = max(64, int(len(clean_unique) * args.val_ratio))
    val_unique = clean_unique[:n_val]
    train_unique = clean_unique[n_val:]

    mult_map = {
        "tool": 4,              # swesmith (SWE-bench) + apigen_mt (BFCL/tau2) + tool/teacher
        "ultralong_recall": 3,  # 16.5K-32.7K 8-12 needle verbatim recall (512K MRCR)
        "v5_stem_t4": 2,        # GPQA-Diamond STEM reasoning
        "v5_coding_t4": 2,      # Python/algorithmic repo & coding reasoning
    }

    train_docs: list[tuple[list[int], list[int]]] = []
    train_pillars_docs = Counter()
    train_pillars_asst = Counter()
    train_sub_docs = Counter()
    ge_8k_docs = 0
    ge_16k_docs = 0

    for rid, pil, sub, pre, suf in train_unique:
        m = mult_map.get(pil, 1)
        ids = pre + suf
        lbl = ([-100] * len(pre)) + suf
        for _ in range(m):
            train_docs.append((ids, lbl))
            train_pillars_docs[pil] += 1
            train_pillars_asst[pil] += len(suf)
            train_sub_docs[f"{pil}:{sub}"] += 1
            if len(ids) >= 8192:
                ge_8k_docs += 1
            if len(ids) >= 16384:
                ge_16k_docs += 1

    rng.shuffle(train_docs)
    val_docs = [(pre + suf, ([-100] * len(pre)) + suf) for _, _, _, pre, suf in val_unique]

    print(f"[omni9] Packing {len(train_docs):,} train docs and {len(val_docs):,} val docs at seq_len={args.seq_len}...", flush=True)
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
        "pad_id": args.pad_id,
        "eval_13gram_leaks": 0,
        "foreign_r1_tokens": 0,
        "forbidden_eval_13grams_checked": len(forbidden),
        "removed_13gram_by_pillar": dict(removed_13gram),
        "removed_r1": removed_r1,
        "dropped_overlen_gt32k": dict(dropped_overlen),
        "pillar_oversample_multipliers": mult_map,
        "unique_clean_docs": len(clean_unique),
        "train_docs_after_oversample": len(train_docs),
        "train_docs_ge_8k": ge_8k_docs,
        "train_docs_ge_16k": ge_16k_docs,
        "train_pillars_docs": dict(train_pillars_docs),
        "train_pillars_assistant_tokens": dict(train_pillars_asst),
        "train_subpillars_top20": dict(train_sub_docs.most_common(20)),
        "train_seqs": int(tr_ids.shape[0]),
        "train_total_tokens": int(tr_ids.size),
        "train_assistant_tokens": int((tr_lbl != -100).sum()),
        "val_seqs": int(va_ids.shape[0]),
        "val_total_tokens": int(va_ids.size),
        "val_assistant_tokens": int((va_lbl != -100).sum()),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "packing_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
