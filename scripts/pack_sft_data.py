#!/usr/bin/env python3
"""Pack raw SFT trajectories into memory-mapped Loop-2D NumPy arrays with benchmark decontamination.

Produces `{split}_ids.npy` (int32), `{split}_labels.npy` (int32, -100 on prompt/system spans),
and `{split}_docstarts.npy` (bool, True at token 0 of every packed document so cross-token carry
H_{t-1} resets to 0.0 at document boundaries with zero cross-document leakage).

Supported input formats (`--input-jsonl` accepts a `.jsonl`/`.parquet` file or directory of shards):
  1. Chat messages: `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "...", "reasoning_content": "..."}]}`
  2. ShareGPT conversations: `{"conversations": [{"from": "user", "value": "..."}, {"from": "assistant", "value": "..."}]}`
  3. Prompt/response pair: `{"prompt": "...", "response": "..."}` (or `"problem"` + `"solution"` / `"generations"`)

Automatically maps `<think>...</think>` and `<|begin_of_thought|>...<|end_of_thought|>` reasoning spans
into `reasoning_content` (`<|content_thinking|>`) for Thinking Machines (`Inkling-2` / `TML-d24`) tokenizers,
or standard `<think>...</think>` for Qwen3/DeepSeek tokenizers.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path
import random
import re
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

_THINK_TAG_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", flags=re.DOTALL)
_OT_TAG_RE = re.compile(
    r"^\s*<\|begin_of_thought\|>\s*(.*?)\s*<\|end_of_thought\|>\s*(?:<\|begin_of_solution\|>\s*(.*?)\s*<\|end_of_solution\|>|(.*))?$",
    flags=re.DOTALL,
)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _split_thought_and_answer(raw_text: str) -> tuple[str | None, str]:
    m1 = _THINK_TAG_RE.match(raw_text)
    if m1:
        return m1.group(1).strip(), m1.group(2).strip()
    m2 = _OT_TAG_RE.match(raw_text)
    if m2:
        sol = (m2.group(2) if m2.group(2) is not None else (m2.group(3) or "")).strip()
        return m2.group(1).strip(), sol
    return None, raw_text.strip()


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


def _uses_inkling_thinking(tok) -> bool:
    if tok is None:
        return False
    tpl = str(getattr(tok, "chat_template", "") or "")
    return "<|content_thinking|>" in tpl and "reasoning_content" in tpl


def encode_record(
    rec: dict,
    tok,
    mock_vocab: int,
    eos_id: int,
    inkling_tpl: bool = False,
    reasoning_effort: str = "high",
) -> tuple[str, list[int], list[int]] | None:
    """Return `(user_prompt_text, token_ids, labels)` with `-100` on non-assistant spans."""
    if "conversations" in rec and isinstance(rec["conversations"], list) and "messages" not in rec:
        conv_msgs = []
        role_map = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
        for c in rec["conversations"]:
            r_raw = str(c.get("from") or c.get("role") or "").lower()
            if r_raw in role_map:
                conv_msgs.append({"role": role_map[r_raw], "content": str(c.get("value") or c.get("content") or "")})
        rec = {"messages": conv_msgs}

    if "messages" in rec and isinstance(rec["messages"], list):
        msgs = [dict(m) for m in rec["messages"]]
        user_txts = [str(m.get("content", "")) for m in msgs if m.get("role") == "user"]
        asst_idx = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=-1)
        if asst_idx <= 0:
            return None
        prompt_text = "\n".join(user_txts)

        asst_msg = dict(msgs[asst_idx])
        raw_content = str(asst_msg.get("content", ""))
        if not asst_msg.get("reasoning_content"):
            thought, answer = _split_thought_and_answer(raw_content)
            if thought is not None:
                if inkling_tpl:
                    asst_msg["reasoning_content"] = thought
                    asst_msg["content"] = answer if answer else thought[-512:]
                else:
                    asst_msg["content"] = f"<think>\n{thought}\n</think>\n\n{answer}".strip()
        msgs[asst_idx] = asst_msg

        if tok is not None:
            tpl_kw = {"reasoning_effort": reasoning_effort} if inkling_tpl else {}
            try:
                pre_str = tok.apply_chat_template(msgs[:asst_idx], tokenize=False, add_generation_prompt=True, **tpl_kw)
                full_str = tok.apply_chat_template(msgs[: asst_idx + 1], tokenize=False, add_generation_prompt=False, **tpl_kw)
            except TypeError:
                pre_str = tok.apply_chat_template(msgs[:asst_idx], tokenize=False, add_generation_prompt=True)
                full_str = tok.apply_chat_template(msgs[: asst_idx + 1], tokenize=False, add_generation_prompt=False)
            p_ids = tok.encode(pre_str, add_special_tokens=False)
            f_ids = tok.encode(full_str, add_special_tokens=False)
            if len(f_ids) <= len(p_ids):
                a_ids = tok.encode(str(asst_msg.get("content", "")), add_special_tokens=False) + [eos_id]
                f_ids = p_ids + a_ids
        else:
            p_ids = [2 + (b % (mock_vocab - 3)) for b in prompt_text.encode("utf-8")[:256]]
            a_txt = str(asst_msg.get("content", ""))
            a_ids = [2 + (b % (mock_vocab - 3)) for b in a_txt.encode("utf-8")[:512]] + [eos_id]
            f_ids = p_ids + a_ids
        labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
        return prompt_text, f_ids, labels

    prompt_text = str(rec.get("prompt") or rec.get("instruction") or rec.get("question") or rec.get("problem") or "")
    resp_text = str(rec.get("response") or rec.get("output") or rec.get("completion") or "")
    if not resp_text and isinstance(rec.get("generations"), list) and rec["generations"]:
        gens = rec["generations"]
        ver = rec.get("correctness_math_verify") or rec.get("correctness_llama")
        if isinstance(ver, list) and len(ver) == len(gens) and any(ver):
            resp_text = str(gens[ver.index(True)])
        else:
            resp_text = str(gens[0])
    if not resp_text and rec.get("solution"):
        resp_text = str(rec["solution"])
    if not prompt_text or not resp_text:
        return None
    if "\\boxed" not in prompt_text and "\\boxed" in resp_text:
        prompt_text = prompt_text.strip() + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
    return encode_record(
        {"messages": [{"role": "user", "content": prompt_text}, {"role": "assistant", "content": resp_text}]},
        tok=tok, mock_vocab=mock_vocab, eos_id=eos_id, inkling_tpl=inkling_tpl, reasoning_effort=reasoning_effort,
    )


def iter_raw_records(input_path: Path) -> Iterator[dict]:
    files: list[Path] = []
    if input_path.is_dir():
        files.extend(sorted(input_path.glob("*.jsonl")))
        files.extend(sorted(input_path.glob("*.parquet")))
    else:
        files.append(input_path)
    for fp in files:
        if fp.suffix == ".parquet":
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(fp)
            for batch in pf.iter_batches(batch_size=1024):
                for row in batch.to_pylist():
                    yield row
        else:
            with fp.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)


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
    ap = argparse.ArgumentParser(description="Pack JSONL/Parquet SFT data into Loop-2D .npy shards with decontamination")
    ap.add_argument("--input-jsonl", type=Path, required=True, help="Input SFT file (.jsonl/.parquet) or directory of shards")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for {train,val}_{ids,labels,docstarts}.npy")
    ap.add_argument("--tokenizer", type=str, default="", help="HF tokenizer directory (omit only with --mock-vocab)")
    ap.add_argument("--mock-vocab", type=int, default=0, help="Byte-level mock vocab size for offline CPU unit tests")
    ap.add_argument("--seq-len", type=int, default=8192, help="Packed sequence length (default: 8192)")
    ap.add_argument("--val-ratio", type=float, default=0.02, help="Held-out validation document fraction")
    ap.add_argument("--max-total-tokens", type=int, default=0, help="Optional cap on total packed tokens (0 = all)")
    ap.add_argument("--only-fitting", action="store_true", help="Drop trajectories exceeding --seq-len instead of truncating")
    ap.add_argument("--decontaminate-bench-dir", type=Path, default=None, help="Optional benchmark dir to filter prompt overlaps")
    ap.add_argument("--decontaminate-gpqa", type=Path, default=None, help="Optional GPQA-Diamond JSONL to filter overlaps")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mock_vocab > 0:
        tok, eos_id, pad_id, inkling_tpl = None, 1, 0, False
    else:
        if not args.tokenizer:
            raise ValueError("Provide --tokenizer /path/to/checkpoint (or --mock-vocab for unit tests).")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else 200006
        pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 199999
        inkling_tpl = _uses_inkling_thinking(tok)

    eval_prompts = load_eval_prompts_for_decontam(args.decontaminate_bench_dir, args.decontaminate_gpqa)
    docs: list[tuple[list[int], list[int]]] = []
    n_raw = n_contaminated = n_overlen = 0
    accum_toks = 0
    # Collect ~1.15x target if max_total_tokens is set so val_ratio + packing still fill budget cleanly
    collect_cap = int(args.max_total_tokens * 1.18) if args.max_total_tokens > 0 else 0

    for rec in iter_raw_records(args.input_jsonl):
        n_raw += 1
        enc = encode_record(rec, tok=tok, mock_vocab=args.mock_vocab, eos_id=eos_id, inkling_tpl=inkling_tpl)
        if enc is None:
            continue
        p_txt, ids, lbl = enc
        if args.only_fitting and len(ids) > args.seq_len:
            n_overlen += 1
            continue
        if is_contaminated(p_txt, eval_prompts):
            n_contaminated += 1
            continue
        eff_len = min(len(ids), args.seq_len)
        docs.append((ids, lbl))
        accum_toks += eff_len
        if collect_cap > 0 and accum_toks >= collect_cap:
            break

    rng = random.Random(args.seed)
    rng.shuffle(docs)
    n_val = max(1, int(round(len(docs) * args.val_ratio))) if len(docs) >= 2 else 1
    val_docs = docs[:n_val]
    train_docs = docs[n_val:] if len(docs) > n_val else docs

    if args.max_total_tokens > 0:
        kept_train: list[tuple[list[int], list[int]]] = []
        t_budget = 0
        for d_ids, d_lbl in train_docs:
            kept_train.append((d_ids, d_lbl))
            t_budget += min(len(d_ids), args.seq_len)
            if t_budget >= args.max_total_tokens:
                break
        train_docs = kept_train

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "seq_len": args.seq_len,
        "inkling_thinking_template": inkling_tpl,
        "raw_records": n_raw,
        "kept_documents": len(docs),
        "removed_contaminated": n_contaminated,
        "removed_overlen": n_overlen,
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
