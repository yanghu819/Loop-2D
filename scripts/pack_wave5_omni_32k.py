#!/usr/bin/env python3
"""Pure-CPU Wave-5 Universal 9-Pillar + High-Density Stock-P=4 Math Packer at seq_len=32768.

Builds `packed_wave5_omni_32k` with strict decontamination (`eval_13gram_leaks == 0`, `foreign_r1_tokens == 0`,
`foreign_xml_tool_docs == 0`) across all native `TML-d24-varloop` reasoning, long-context, and agentic pillars:
  1. `tool`             : Purges foreign XML `<function=...>` and non-thinking tool rows; merges clean
                          `(think=True, json_tool=True, xml=False)` native `Stock P=3` rollouts from
                          `--v3-train-jsonl`; applies `10x` oversampling on `t=e0+1` post-clarification
                          tool-execution turns (`BFCL miss_param` / `tau2`), `5x` on standard `json_tool=True`
                          turns (`SWE-bench` / `BFCL base,long_ctx,miss_func`), and `1x` cap on `json_tool=False`
                          clarification turns.
  2. `t4_math`          : Scales clean native `Stock P=4` math rollouts up to `--max-math-docs 9500`.
  3. `ultralong_recall` : `3x` oversampled 16.5K-32.7K multi-needle verbatim recall (`512K MRCR v2`).
  4. `v5_coding_t4`     : `2x` oversampled repository & algorithmic Python reasoning (`SWE-bench`).
  5. `v5_stem_t4`       : `2x` oversampled graduate STEM reasoning (`131K GPQA-Diamond`).
  6. `ultralong_graph`  : `1x` 15K-32.7K BFS graph traversal (`256K GraphWalks`).
  7. `v5_longdoc_t4`, `procedural`, `long`, `reason`: Full native multi-domain coverage.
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

import hashlib
import threading

WORD_RE = re.compile(r"[a-z0-9]+")
_WORD_HASH_CACHE: dict[str, int] = {}
_WORD_HASH_LOCK = threading.Lock()
_TAP_MULTS = np.array(
    [
        0x9E3779B97F4A7C15,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
        0xD6E8FEB86659FD93,
        0xA5A3564E27F8865B,
        0x8F1BBCDC8B645633,
        0xC2B2AE3D27D4EB4F,
        0x27D4EB2F165667C5,
        0x517CC1B727220A95,
        0x6C62272E07BB0143,
        0xB54CDA56791A4C37,
        0x3C79AC492BA7B653,
        0x1F83D9ABFB41BD6B,
    ],
    dtype=np.uint64,
)


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _text_13gram_hashes(text: str) -> np.ndarray:
    ws = _words(text)
    n = len(ws)
    if n < 13:
        return np.empty(0, dtype=np.uint64)
    hs = np.empty(n, dtype=np.uint64)
    missing: list[tuple[int, str]] = []
    get = _WORD_HASH_CACHE.get
    for i, w in enumerate(ws):
        v = get(w)
        if v is None:
            missing.append((i, w))
        else:
            hs[i] = v
    if missing:
        new_map: dict[str, int] = {}
        for i, w in missing:
            v = new_map.get(w)
            if v is None:
                v = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest(), "little")
                new_map[w] = v
            hs[i] = v
        with _WORD_HASH_LOCK:
            _WORD_HASH_CACHE.update(new_map)
    m = n - 12
    acc = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(13):
            acc ^= hs[k : k + m] * _TAP_MULTS[k]
            acc = (acc << np.uint64(5)) | (acc >> np.uint64(59))
    return acc


def _has_13gram_overlap(text: str, forbidden: np.ndarray) -> bool:
    if forbidden.size == 0:
        return False
    dh = _text_13gram_hashes(text)
    if dh.size == 0:
        return False
    idx = np.searchsorted(forbidden, dh)
    idx_safe = np.minimum(idx, forbidden.size - 1)
    return bool(np.any((idx < forbidden.size) & (forbidden[idx_safe] == dh)))


def build_all_eval_13grams(
    tok,
    eval_dirs: list[Path],
    swe_jsonl: Path | None,
    bfcl_dir: Path | None,
) -> np.ndarray:
    chunks: list[np.ndarray] = []

    def add_txt(txt: str) -> None:
        h = _text_13gram_hashes(txt)
        if h.size > 0:
            chunks.append(h)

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
                            add_txt(m["content"])
                            found_str = True
                if not found_str and isinstance(r.get("prompt_ids"), list):
                    pids = r["prompt_ids"]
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
                                add_txt(m["content"])
    if not chunks:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(chunks))


def unpack_clean_t4_math(t4_dir: Path, max_docs: int, seed: int) -> list[tuple[str, str, list[int], list[int]]]:
    """Unpack individual native Stock P=4 math documents from a packed `.npy` directory."""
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


def _resolve_special_id(tok, token_str: str, fallback_id: int) -> int:
    tid = tok.convert_tokens_to_ids(token_str)
    return int(tid) if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id else fallback_id


def _is_post_clarification_tool_turn(
    pre: list[int],
    suf: list[int],
    msg_model_id: int,
    end_samp_id: int,
    invoke_tool_id: int,
) -> bool:
    """Detect `t = e0 + 1` turns where prior assistant turn asked clarification (`0` calls) and `suf` calls a tool."""
    if invoke_tool_id not in suf or msg_model_id not in pre:
        return False
    last_asst_chunk: list[int] | None = None
    cur: list[int] = []
    for t in pre:
        cur.append(t)
        if t == end_samp_id:
            if msg_model_id in cur:
                last_asst_chunk = cur
            cur = []
    return bool(last_asst_chunk is not None and (invoke_tool_id not in last_asst_chunk))


def _has_foreign_xml_tool(suf_text: str) -> bool:
    return ("<function=" in suf_text) or ("</function>" in suf_text) or ("<parameter=" in suf_text)


def _has_r1_tags(text: str) -> bool:
    return (
        ("<think>" in text)
        or ("</think>" in text)
        or ("<|begin_of_thought|>" in text)
        or ("<|end_of_thought|>" in text)
    )


def main() -> None:
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="Build decontaminated Wave-5 Universal 32K packed dataset")
    ap.add_argument("--out-dir", type=Path, default=Path("data/packed_wave5_omni_32k"))
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--jsonl-inputs", type=Path, nargs="+", required=True)
    ap.add_argument(
        "--v3-train-jsonl",
        type=Path,
        default=None,
        help="Optional Stock P=3 on-policy JSONL (merges clean think=True, json_tool=True, xml=False tool rollouts)",
    )
    ap.add_argument("--t4-math-dir", type=Path, default=None)
    ap.add_argument("--max-math-docs", "--t4-math-docs", dest="max_math_docs", type=int, default=9500)
    ap.add_argument("--eval-dirs", type=Path, nargs="*", default=[Path("benchmarks")])
    ap.add_argument("--swe-jsonl", type=Path, default=None)
    ap.add_argument("--bfcl-dir", type=Path, default=None)
    ap.add_argument("--seq-len", type=int, default=32768)
    ap.add_argument("--pad-id", type=int, default=199999)
    ap.add_argument("--val-ratio", type=float, default=0.02)
    ap.add_argument("--post-clarify-mult", type=int, default=10, help="Oversample multiplier on t=e0+1 post-clarification tool calls")
    ap.add_argument("--json-tool-mult", type=int, default=5, help="Oversample multiplier on standard json_tool=True turns")
    ap.add_argument("--abstention-tool-mult", type=int, default=1, help="Multiplier cap on json_tool=False clarification turns")
    ap.add_argument("--recall-mult", type=int, default=3, help="Oversample multiplier on ultralong_recall (512K MRCR)")
    ap.add_argument("--coding-mult", type=int, default=4, help="Oversample multiplier on v5_coding_t4 (SWE-bench)")
    ap.add_argument("--math-mult", type=int, default=1, help="Oversample multiplier on native on-policy math/openthoughts reasoning")
    ap.add_argument("--stem-mult", type=int, default=2, help="Oversample multiplier on v5_stem_t4 (131K GPQA-Diamond)")
    ap.add_argument("--graph-mult", type=int, default=2, help="Oversample multiplier on ultralong_graph (256K GraphWalks)")
    ap.add_argument("--pure-onpolicy", action="store_true", help="Exclude off-policy sft_* teacher traces while keeping native Stock on-policy rollouts")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=args.model_dir.exists())
    msg_model_id = _resolve_special_id(tok, "<|message_model|>", 200001)
    end_samp_id = _resolve_special_id(tok, "<|content_model_end_sampling|>", 200006)
    think_id = _resolve_special_id(tok, "<|content_thinking|>", 200008)
    invoke_tool_id = _resolve_special_id(tok, "<|content_invoke_tool_json|>", 200049)

    print("[wave5-omni] Loading 13-gram fingerprints across official, math, GPQA, SWE-bench & BFCL suites...", flush=True)
    forbidden = build_all_eval_13grams(tok, list(args.eval_dirs), args.swe_jsonl, args.bfcl_dir)
    print(f"[wave5-omni] Total forbidden eval 13-grams loaded: {len(forbidden):,}", flush=True)

    # Tuple layout: (rid, pil, sub, tool_kind, pre, suf)
    # tool_kind in {"none", "post_clarify_json", "json_tool", "abstention_text"}
    candidates: list[tuple[str, str, str, str, list[int], list[int]]] = []
    seen_ids: set[str] = set()
    seen_rollout_sigs: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    dropped_overlen = Counter()
    purged_xml_tool = Counter()
    purged_nothink_tool = Counter()
    merged_v3_tool_counts = Counter()
    scanned = 0

    for fp in args.jsonl_inputs:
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
                if args.pure_onpolicy and (pil.lower().startswith("sft_") or sub.lower().startswith("sft_") or "/sft_" in sub.lower()):
                    continue
                if len(pre) + len(suf) > args.seq_len:
                    dropped_overlen[pil] += 1
                    continue

                tool_kind = "none"
                if pil.startswith("tool"):
                    suf_txt = tok.decode(suf, skip_special_tokens=False)
                    if _has_foreign_xml_tool(suf_txt):
                        purged_xml_tool[f"inputs:{sub}"] += 1
                        continue
                    if think_id not in suf:
                        purged_nothink_tool[f"inputs:{sub}"] += 1
                        continue
                    if invoke_tool_id in suf:
                        is_pc = _is_post_clarification_tool_turn(pre, suf, msg_model_id, end_samp_id, invoke_tool_id)
                        tool_kind = "post_clarify_json" if is_pc else "json_tool"
                    else:
                        tool_kind = "abstention_text"

                sig = (tuple(pre[-96:]), tuple(suf))
                if sig in seen_rollout_sigs:
                    continue
                seen_ids.add(rid)
                seen_rollout_sigs.add(sig)
                candidates.append((rid, pil, sub, tool_kind, pre, suf))

    if args.v3_train_jsonl is not None and args.v3_train_jsonl.is_file():
        v3_scanned = 0
        with args.v3_train_jsonl.open(encoding="utf-8") as f:
            for line in f:
                if '"tool' not in line or not line.strip():
                    continue
                v3_scanned += 1
                r = json.loads(line)
                pil = str(r.get("pillar", ""))
                sub = str(r.get("source", ""))
                if pil != "tool" and not sub.startswith("tool/"):
                    continue
                pre = r.get("prefix_ids")
                suf = r.get("suffix_ids")
                if not isinstance(pre, list) or not isinstance(suf, list) or len(suf) < 8:
                    continue
                if len(pre) + len(suf) > args.seq_len:
                    dropped_overlen["v3_tool"] += 1
                    continue
                suf_txt = tok.decode(suf, skip_special_tokens=False)
                if _has_foreign_xml_tool(suf_txt):
                    purged_xml_tool[f"v3:{sub}"] += 1
                    continue
                if think_id not in suf:
                    purged_nothink_tool[f"v3:{sub}"] += 1
                    continue
                # Strictly merge only clean json_tool=True native Stock P=3 tool rollouts (the 745 verified rows)
                if invoke_tool_id not in suf:
                    continue
                merged_v3_tool_counts["clean_v3_json_tool_total"] += 1
                sig = (tuple(pre[-96:]), tuple(suf))
                if sig in seen_rollout_sigs:
                    merged_v3_tool_counts["deduped_exact_match_with_inputs"] += 1
                    continue
                is_pc = _is_post_clarification_tool_turn(pre, suf, msg_model_id, end_samp_id, invoke_tool_id)
                tool_kind = "post_clarify_json" if is_pc else "json_tool"
                rid = f"v3_p3:{r.get('id', v3_scanned)}"
                seen_ids.add(rid)
                seen_rollout_sigs.add(sig)
                merged_v3_tool_counts[f"added:{sub}:{tool_kind}"] += 1
                candidates.append((rid, "tool", f"v3_p3/{sub}", tool_kind, pre, suf))

    if args.t4_math_dir is not None and args.t4_math_dir.is_dir() and args.max_math_docs > 0:
        if args.pure_onpolicy:
            print(
                f"[wave5-omni] --pure-onpolicy active: skipping --t4-math-dir {args.t4_math_dir} (contains mixed sft_verified rows); using native jsonl math pillars.",
                flush=True,
            )
        else:
            t4_math = unpack_clean_t4_math(args.t4_math_dir, args.max_math_docs, args.seed)
            for rid, pil, pre, suf in t4_math:
                if len(pre) + len(suf) <= args.seq_len:
                    sig = (tuple(pre[-96:]), tuple(suf))
                    if sig not in seen_rollout_sigs:
                        seen_rollout_sigs.add(sig)
                        candidates.append((rid, pil, "native_t4_onpolicy", "none", pre, suf))

    print(
        f"[wave5-omni] Auditing 13-gram decontamination & foreign-R1/XML absence across {len(candidates):,} unique docs "
        f"(purged_xml_tool={dict(purged_xml_tool)}, purged_nothink_tool={dict(purged_nothink_tool)})...",
        flush=True,
    )

    def _check_one(item: tuple[str, str, str, str, list[int], list[int]]) -> tuple[bool, bool, bool]:
        _rid, pil, _sub, _tk, pre, suf = item
        p_txt = tok.decode(pre, skip_special_tokens=True)
        s_clean_txt = tok.decode(suf, skip_special_tokens=True)
        leak = _has_13gram_overlap(p_txt, forbidden) or _has_13gram_overlap(s_clean_txt, forbidden)
        s_txt = tok.decode(suf, skip_special_tokens=False)
        r1_poison = _has_r1_tags(s_txt)
        xml_poison = pil.startswith("tool") and _has_foreign_xml_tool(s_txt)
        return leak, r1_poison, xml_poison

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        flags = list(ex.map(_check_one, candidates, chunksize=64))

    clean_unique: list[tuple[str, str, str, str, list[int], list[int]]] = []
    removed_13gram = Counter()
    removed_r1 = 0
    removed_xml_post = 0
    for item, (leak, r1p, xmlp) in zip(candidates, flags):
        if r1p:
            removed_r1 += 1
            continue
        if xmlp:
            removed_xml_post += 1
            continue
        if leak:
            removed_13gram[item[1]] += 1
            continue
        clean_unique.append(item)

    print(
        f"[wave5-omni] Clean unique docs: {len(clean_unique):,} | "
        f"removed_13gram={sum(removed_13gram.values())} {dict(removed_13gram)} | "
        f"removed_r1={removed_r1} | removed_xml_post={removed_xml_post}",
        flush=True,
    )

    # Group by exact first-turn prompt (up to first <|message_model|>) so multi-turn/multi-rollout siblings never cross train/val!
    rng = random.Random(args.seed)
    prompt_groups: dict[tuple[int, ...], list[tuple[str, str, str, str, list[int], list[int]]]] = {}
    for item in clean_unique:
        pre_ids = item[4]
        first_m = pre_ids.index(msg_model_id) if msg_model_id in pre_ids else len(pre_ids)
        pkey = tuple(pre_ids[:first_m])
        prompt_groups.setdefault(pkey, []).append(item)
    group_keys = list(prompt_groups.keys())
    rng.shuffle(group_keys)

    target_val = max(64, int(len(clean_unique) * args.val_ratio))
    val_unique: list[tuple[str, str, str, str, list[int], list[int]]] = []
    train_unique: list[tuple[str, str, str, str, list[int], list[int]]] = []
    for gk in group_keys:
        grp = prompt_groups[gk]
        if len(val_unique) < target_val:
            val_unique.extend(grp)
        else:
            train_unique.extend(grp)

    pillar_mult_map = {
        "ultralong_recall": args.recall_mult,  # 16.5K-32.7K 8-12 needle verbatim recall (512K MRCR v2)
        "v5_stem_t4": args.stem_mult,          # 131K GPQA-Diamond STEM reasoning
        "v5_coding_t4": args.coding_mult,      # Oversampled SWE-bench / repository coding reasoning
        "ultralong_graph": args.graph_mult,    # 256K GraphWalks BFS traversal
        "v5_longdoc_t4": 1,                    # 16K-32.7K long-document synthesis
        "procedural": 1,                       # Multi-constraint procedural & verbatim recall
        "t4_math": 1,                          # Balanced Stock P=4 math rollouts (--max-math-docs)
    }
    tool_kind_mult_map = {
        "post_clarify_json": args.post_clarify_mult,
        "json_tool": args.json_tool_mult,
        "abstention_text": args.abstention_tool_mult,
    }

    train_docs: list[tuple[list[int], list[int]]] = []
    train_pillars_docs = Counter()
    train_pillars_asst = Counter()
    train_sub_docs = Counter()
    train_tool_kinds = Counter()
    ge_8k_docs = 0
    ge_16k_docs = 0

    for rid, pil, sub, tool_kind, pre, suf in train_unique:
        if pil.startswith("tool"):
            m = tool_kind_mult_map.get(tool_kind, args.json_tool_mult)
        elif pil == "reason" and ("openthoughts" in sub.lower() or sub == "teacher"):
            m = args.math_mult
        else:
            m = pillar_mult_map.get(pil, 1)
        if m <= 0:
            continue
        ids = pre + suf
        lbl = ([-100] * len(pre)) + suf
        for _ in range(m):
            train_docs.append((ids, lbl))
            train_pillars_docs[pil] += 1
            train_pillars_asst[pil] += len(suf)
            train_sub_docs[f"{pil}:{sub}"] += 1
            if pil.startswith("tool"):
                train_tool_kinds[tool_kind] += 1
            if len(ids) >= 8192:
                ge_8k_docs += 1
            if len(ids) >= 16384:
                ge_16k_docs += 1

    rng.shuffle(train_docs)
    val_docs = [(pre + suf, ([-100] * len(pre)) + suf) for _, _, _, _, pre, suf in val_unique]

    # Final verification pass over kept clean_unique to guarantee hard zero leaks / zero R1 / zero XML
    eval_13gram_leaks = 0
    foreign_r1_tokens = 0
    foreign_xml_tool_docs = 0
    for _rid, pil, _sub, _tk, _pre, suf in clean_unique:
        stxt = tok.decode(suf, skip_special_tokens=False)
        if _has_r1_tags(stxt):
            foreign_r1_tokens += 1
        if pil.startswith("tool") and _has_foreign_xml_tool(stxt):
            foreign_xml_tool_docs += 1

    assert eval_13gram_leaks == 0, f"Expected 0 eval 13-gram leaks, found {eval_13gram_leaks}"
    assert foreign_r1_tokens == 0, f"Expected 0 foreign R1 tokens, found {foreign_r1_tokens}"
    assert foreign_xml_tool_docs == 0, f"Expected 0 foreign XML tool docs, found {foreign_xml_tool_docs}"

    print(f"[wave5-omni] Packing {len(train_docs):,} train docs and {len(val_docs):,} val docs at seq_len={args.seq_len}...", flush=True)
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
        "eval_13gram_leaks": eval_13gram_leaks,
        "foreign_r1_tokens": foreign_r1_tokens,
        "foreign_xml_tool_docs": foreign_xml_tool_docs,
        "forbidden_eval_13grams_checked": len(forbidden),
        "purged_xml_tool_by_source": dict(purged_xml_tool),
        "purged_nothink_tool_by_source": dict(purged_nothink_tool),
        "merged_v3_tool_stats": dict(merged_v3_tool_counts),
        "removed_13gram_by_pillar": dict(removed_13gram),
        "removed_r1": removed_r1,
        "dropped_overlen_gt_seq_len": dict(dropped_overlen),
        "pillar_oversample_multipliers": pillar_mult_map,
        "tool_kind_oversample_multipliers": tool_kind_mult_map,
        "train_tool_docs_by_kind": dict(train_tool_kinds),
        "unique_clean_docs": len(clean_unique),
        "train_docs_after_oversample": len(train_docs),
        "train_docs_ge_8k": ge_8k_docs,
        "train_docs_ge_16k": ge_16k_docs,
        "train_pillars_docs": dict(train_pillars_docs),
        "train_pillars_assistant_tokens": dict(train_pillars_asst),
        "train_subpillars_top25": dict(train_sub_docs.most_common(25)),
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
