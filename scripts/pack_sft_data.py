#!/usr/bin/env python3
"""Pack raw SFT trajectories into memory-mapped Loop-2D NumPy arrays with benchmark decontamination.

Produces `{split}_ids.npy` (int32), `{split}_labels.npy` (int32, -100 on prompt/system spans),
and `{split}_docstarts.npy` (bool, True at token 0 of every packed document so cross-token carry
H_{t-1} resets to 0.0 at document boundaries with zero cross-document leakage).

Supported JSONL record formats:
  1. Chat messages: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
  2. Prompt/response pair: `{"prompt": "...", "response": "..."}` (or `"output"` / `"completion"`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_eval_prompts_for_decontam(bench_dir: Path | None, gpqa_path: Path | None) -> list[str]:
    """Collect whitespace-normalized evaluation prompts to block exact or >=48-char substring leaks."""
    prompts: list[str] = []
    if bench_dir is not None and bench_dir.is_dir():
        from scripts.eval_dense_math import load_benchmark
        for b in ("aime24", "aime25", "aime26", "amc23", "math500"):
            try:
                for it in load_benchmark(b, bench_dir):
                    np_txt = _norm_ws(str(it.get("prompt", "")))
                    if np_txt:
                        prompts.append(np_txt)
            except FileNotFoundError:
                continue
    if gpqa_path is not None and gpqa_path.is_file():
        with gpqa_path.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    q = _norm_ws(str(r.get("Question", "")))
                    if q:
                        prompts.append(q)
    return prompts


def is_contaminated(prompt_text: str, eval_prompts: list[str]) -> bool:
    if not eval_prompts:
        return False
    cand = _norm_ws(prompt_text)
    if not cand:
        return False
    for ep in eval_prompts:
        if cand == ep:
            return True
        if len(ep) >= 48 and ep in cand:
            return True
        if len(cand) >= 48 and cand in ep:
            return True
    return False


def encode_record(
    rec: dict,
    tok,
    mock_vocab: int,
    eos_id: int,
) -> tuple[str, list[int], list[int]] | None:
    """Return `(user_prompt_text, token_ids, labels)` with `-100` on non-assistant spans."""
    if "messages" in rec and isinstance(rec["messages"], list):
        msgs = rec["messages"]
        user_txts = [str(m.get("content", "")) for m in msgs if m.get("role") == "user"]
        asst_idx = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=-1)
        if asst_idx <= 0:
            return None
        prompt_text = "\n".join(user_txts)
        if tok is not None:
            pre_str = tok.apply_chat_template(msgs[:asst_idx], tokenize=False, add_generation_prompt=True)
            full_str = tok.apply_chat_template(msgs[: asst_idx + 1], tokenize=False, add_generation_prompt=False)
            p_ids = tok.encode(pre_str, add_special_tokens=False)
            f_ids = tok.encode(full_str, add_special_tokens=False)
            if len(f_ids) <= len(p_ids):
                a_ids = tok.encode(str(msgs[asst_idx].get("content", "")), add_special_tokens=False) + [eos_id]
                f_ids = p_ids + a_ids
        else:
            p_ids = [2 + (b % (mock_vocab - 3)) for b in prompt_text.encode("utf-8")[:256]]
            a_txt = str(msgs[asst_idx].get("content", ""))
            a_ids = [2 + (b % (mock_vocab - 3)) for b in a_txt.encode("utf-8")[:512]] + [eos_id]
            f_ids = p_ids + a_ids
        labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
        return prompt_text, f_ids, labels

    prompt_text = str(rec.get("prompt") or rec.get("instruction") or rec.get("question") or "")
    resp_text = str(rec.get("response") or rec.get("output") or rec.get("completion") or "")
    if not prompt_text or not resp_text:
        return None
    return encode_record(
        {"messages": [{"role": "user", "content": prompt_text}, {"role": "assistant", "content": resp_text}]},
        tok=tok, mock_vocab=mock_vocab, eos_id=eos_id,
    )


def pack_documents(
    docs: list[tuple[list[int], list[int]]],
    seq_len: int,
    pad_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack `(ids, labels)` documents into `(N_seqs, seq_len)` arrays with exact `docstarts` mask."""
    rows_ids: list[np.ndarray] = []
    rows_lbl: list[np.ndarray] = []
    rows_doc: list[np.ndarray] = []

    cur_ids = np.full((seq_len,), pad_id, dtype=np.int32)
    cur_lbl = np.full((seq_len,), -100, dtype=np.int32)
    cur_doc = np.zeros((seq_len,), dtype=np.bool_)
    cur_doc[0] = True
    pos = 0

    def _flush() -> None:
        nonlocal cur_ids, cur_lbl, cur_doc, pos
        if pos > 0:
            if pos < seq_len:
                cur_doc[pos] = True  # isolate trailing pad span cleanly
            rows_ids.append(cur_ids)
            rows_lbl.append(cur_lbl)
            rows_doc.append(cur_doc)
        cur_ids = np.full((seq_len,), pad_id, dtype=np.int32)
        cur_lbl = np.full((seq_len,), -100, dtype=np.int32)
        cur_doc = np.zeros((seq_len,), dtype=np.bool_)
        cur_doc[0] = True
        pos = 0

    for d_ids, d_lbl in docs:
        if len(d_ids) > seq_len:
            d_ids = d_ids[:seq_len]
            d_lbl = d_lbl[:seq_len]
        if sum(1 for y in d_lbl if y != -100) == 0:
            continue
        if pos + len(d_ids) > seq_len:
            _flush()
        cur_doc[pos] = True
        cur_ids[pos : pos + len(d_ids)] = np.asarray(d_ids, dtype=np.int32)
        cur_lbl[pos : pos + len(d_lbl)] = np.asarray(d_lbl, dtype=np.int32)
        pos += len(d_ids)
        if pos == seq_len:
            _flush()
    if pos > 0:
        _flush()

    if not rows_ids:
        raise ValueError("No valid assistant-labeled documents remained after filtering/packing.")
    return np.stack(rows_ids, axis=0), np.stack(rows_lbl, axis=0), np.stack(rows_doc, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack JSONL SFT data into Loop-2D .npy shards with decontamination")
    ap.add_argument("--input-jsonl", type=Path, required=True, help="Input SFT trajectories JSONL")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for {train,val}_{ids,labels,docstarts}.npy")
    ap.add_argument("--tokenizer", type=str, default="", help="HF tokenizer directory (omit only with --mock-vocab)")
    ap.add_argument("--mock-vocab", type=int, default=0, help="Byte-level mock vocab size for offline CPU unit tests")
    ap.add_argument("--seq-len", type=int, default=8192, help="Packed sequence length (default: 8192)")
    ap.add_argument("--val-ratio", type=float, default=0.02, help="Held-out validation document fraction")
    ap.add_argument("--decontaminate-bench-dir", type=Path, default=None, help="Optional benchmark dir to filter prompt overlaps")
    ap.add_argument("--decontaminate-gpqa", type=Path, default=None, help="Optional GPQA-Diamond JSONL to filter overlaps")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mock_vocab > 0:
        tok, eos_id, pad_id = None, 1, 0
    else:
        if not args.tokenizer:
            raise ValueError("Provide --tokenizer /path/to/checkpoint (or --mock-vocab for unit tests).")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 200006
        pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 199999

    eval_prompts = load_eval_prompts_for_decontam(args.decontaminate_bench_dir, args.decontaminate_gpqa)
    docs: list[tuple[list[int], list[int]]] = []
    n_raw = n_contaminated = 0
    with args.input_jsonl.open() as f:
        for line in f:
            if not line.strip():
                continue
            n_raw += 1
            enc = encode_record(json.loads(line), tok=tok, mock_vocab=args.mock_vocab, eos_id=eos_id)
            if enc is None:
                continue
            p_txt, ids, lbl = enc
            if is_contaminated(p_txt, eval_prompts):
                n_contaminated += 1
                continue
            docs.append((ids, lbl))

    rng = random.Random(args.seed)
    rng.shuffle(docs)
    n_val = max(1, int(round(len(docs) * args.val_ratio))) if len(docs) >= 2 else 1
    val_docs = docs[:n_val]
    train_docs = docs[n_val:] if len(docs) > n_val else docs

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "seq_len": args.seq_len,
        "raw_records": n_raw,
        "kept_documents": len(docs),
        "removed_contaminated": n_contaminated,
        "eval_prompts_checked": len(eval_prompts),
    }
    for split, split_docs in (("train", train_docs), ("val", val_docs)):
        ids_arr, lbl_arr, doc_arr = pack_documents(split_docs, seq_len=args.seq_len, pad_id=pad_id)
        np.save(args.out_dir / f"{split}_ids.npy", ids_arr)
        np.save(args.out_dir / f"{split}_labels.npy", lbl_arr)
        np.save(args.out_dir / f"{split}_docstarts.npy", doc_arr)
        manifest[f"{split}_seqs"] = int(ids_arr.shape[0])
        manifest[f"{split}_total_tokens"] = int(ids_arr.size)
        manifest[f"{split}_assistant_tokens"] = int((lbl_arr != -100).sum())

    (args.out_dir / "packing_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[pack_sft_data] wrote packed dataset to {args.out_dir}: {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
