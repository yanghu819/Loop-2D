"""Exact Autoregressive Math & Science Evaluator for Dense 2D-AttnRes (`AttnRes2DDense`).

Supports:
  - Benchmarks: `aime24`, `aime25`, `aime26`, `amc23`, `math500`, `gsm8k`, `gpqa_diamond`.
  - Exact FlashDecoding (`flash_attn_with_kvcache`) 1-token recurrence with zero extra KV,
    pre-normalized block caching, and active-slot batch compaction.
  - Atomic `rank*.partial.json` per-batch checkpointing for preemption-safe resume.
  - `--carry-cut` causal diagnostic (sets `H_t <- 0` on the exact same trained weights).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from flash_attn import flash_attn_with_kvcache
except ImportError:
    flash_attn_with_kvcache = None  # type: ignore

try:
    from math_verify import parse as mv_parse, verify as mv_verify
except ImportError:
    mv_parse = None  # type: ignore
    mv_verify = None  # type: ignore

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from loop2d.dense_qwen3 import AttnRes2DDense
from loop2d.pool import rmsnorm_unweighted, sample_next_token


def _rotate_half_1tok(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


@torch.compile(mode="default", dynamic=True)
def _rms_norm_fp32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w


@torch.compile(mode="default", dynamic=True)
def _qkv_norm_rope_compiled(
    x_norm: torch.Tensor,
    w_qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    eps: float,
):
    qkv = F.linear(x_norm, w_qkv)
    q, k, v = qkv.split((n_heads * head_dim, n_kv_heads * head_dim, n_kv_heads * head_dim), dim=-1)
    bsz = x_norm.shape[0]
    q = F.rms_norm(q.view(bsz, 1, n_heads, head_dim), (head_dim,), q_norm_w, eps)
    k = F.rms_norm(k.view(bsz, 1, n_kv_heads, head_dim), (head_dim,), k_norm_w, eps)
    v = v.view(bsz, 1, n_kv_heads, head_dim)
    q = (q * cos_t) + (_rotate_half_1tok(q) * sin_t)
    k = (k * cos_t) + (_rotate_half_1tok(k) * sin_t)
    return q, k, v


@torch.compile(mode="default", dynamic=True)
def _mlp_out_compiled(x_norm: torch.Tensor, w_gu: torch.Tensor, w_d: torch.Tensor) -> torch.Tensor:
    gate, up = F.linear(x_norm, w_gu).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, w_d)


def extract_packed_weights(model: AttnRes2DDense) -> dict:
    base = model.base
    cfg = base.config
    dtype = torch.bfloat16
    layers = []
    for blk in base.model.layers:
        att, mlp = blk.self_attn, blk.mlp
        layers.append({
            "norm1": blk.input_layernorm.weight.detach().to(dtype).contiguous(),
            "norm2": blk.post_attention_layernorm.weight.detach().to(dtype).contiguous(),
            "q_norm": att.q_norm.weight.detach().to(dtype).contiguous(),
            "k_norm": att.k_norm.weight.detach().to(dtype).contiguous(),
            "w_qkv": torch.cat([att.q_proj.weight.detach(), att.k_proj.weight.detach(), att.v_proj.weight.detach()], dim=0).to(dtype).contiguous(),
            "w_o": att.o_proj.weight.detach().to(dtype).contiguous(),
            "w_gu": torch.cat([mlp.gate_proj.weight.detach(), mlp.up_proj.weight.detach()], dim=0).to(dtype).contiguous(),
            "w_d": mlp.down_proj.weight.detach().to(dtype).contiguous(),
        })
    return {
        "layers": layers,
        "emb_w": base.model.embed_tokens.weight.detach().to(dtype).contiguous(),
        "final_norm_w": base.model.norm.weight.detach().to(dtype).contiguous(),
        "head_w": base.lm_head.weight.detach().to(dtype).contiguous(),
        "n_layers": int(cfg.num_hidden_layers),
        "dim": int(cfg.hidden_size),
        "n_heads": int(cfg.num_attention_heads),
        "n_kv_heads": int(cfg.num_key_value_heads),
        "head_dim": int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)),
        "eps": float(cfg.rms_norm_eps),
        "vocab_size": int(cfg.vocab_size),
    }


def load_gpqa_diamond_items(path: Path) -> list[dict]:
    """Load official GPQA-Diamond (198 PhD science questions) with deterministic A-D shuffle."""
    rng = random.Random(20261126)
    letters = ["A", "B", "C", "D"]
    items: list[dict] = []
    with path.open() as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            opts = [
                (r["Correct Answer"].strip(), True),
                (r["Incorrect Answer 1"].strip(), False),
                (r["Incorrect Answer 2"].strip(), False),
                (r["Incorrect Answer 3"].strip(), False),
            ]
            rng.shuffle(opts)
            gt = [letters[k] for k, (_, ok) in enumerate(opts) if ok][0]
            opt_str = "\n".join(f"({letters[k]}) {txt}" for k, (txt, _) in enumerate(opts))
            prompt = (
                f"{r['Question'].strip()}\n\n{opt_str}\n\n"
                "Please reason step by step, and put your final choice letter (A, B, C, or D) within \\boxed{}."
            )
            items.append({"id": f"gpqa_diamond_{i}", "bench": "gpqa_diamond", "prompt": prompt, "gt": gt})
    return items


def grade_mcq_choice(text: str, gt: str) -> bool:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    gt = gt.strip().upper()
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        inner = re.sub(r"[^A-Da-d]", "", boxed[-1]).upper()
        if inner:
            return inner[-1] == gt
    m = re.findall(r"(?:FINAL|Answer|answer|Option|option)\s*[:is]*\s*\(?([A-D])\)?", text)
    if m:
        return m[-1].upper() == gt
    m2 = re.findall(r"\b([A-D])\b", text[-120:])
    return bool(m2) and m2[-1].upper() == gt


def load_benchmark(name: str, bench_dir: Path, gpqa_path: Path | None = None) -> list[dict]:
    if name == "gpqa_diamond":
        cand = gpqa_path if gpqa_path is not None else (bench_dir / "gpqa_diamond.jsonl")
        if not cand.exists():
            raise FileNotFoundError(f"GPQA-Diamond file not found: {cand}")
        return load_gpqa_diamond_items(cand)

    items: list[dict] = []
    jsonl_p = bench_dir / f"{name}.jsonl"
    parquet_p = bench_dir / f"{name}.parquet"
    if jsonl_p.exists():
        with jsonl_p.open() as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                q = r.get("problem") or r.get("question") or r.get("completion_input") or ""
                q = re.sub(r"^Question:\s*", "", q).strip()
                q = re.sub(r"\n?Answer:\s*$", "", q).strip()
                if "\\boxed" not in q and "Answer:" not in q:
                    q = q + "\nPlease reason step by step, and put your final answer within \\boxed{}."
                gt = str(r.get("ground_truth") or r.get("answer") or "").strip()
                if name == "gsm8k" and "####" in gt:
                    gt = gt.split("####")[-1].strip()
                items.append({"id": f"{name}_{idx}", "bench": name, "prompt": q, "gt": gt})
    elif parquet_p.exists():
        tbl = pq.read_table(parquet_p)
        for idx, row in enumerate(tbl.to_pylist()):
            pr = row["prompt"]
            q = pr[-1]["content"] if isinstance(pr, list) else str(pr)
            rm = row.get("reward_model") or {}
            gt = str(rm.get("ground_truth") if isinstance(rm, dict) else "").strip()
            items.append({"id": f"{name}_{idx}", "bench": name, "prompt": q.strip(), "gt": gt})
    else:
        raise FileNotFoundError(f"Benchmark file not found in {bench_dir}: expected {name}.jsonl or {name}.parquet")
    return items


def extract_answer_candidate(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth, start = 0, idx + 7
        for j in range(start, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    return text[start:j].strip()
                depth -= 1
    m = re.findall(r"(?i)Answer:\s*\$?([^\n$]+)", text)
    if m:
        return m[-1].strip()
    return text.strip()[-256:]


def grade_answer(pred_text: str, gt_str: str, finished: bool) -> bool:
    if not finished:
        return False
    cand = extract_answer_candidate(pred_text)
    if cand == gt_str:
        return True
    if mv_parse is None or mv_verify is None:
        return cand.replace(" ", "") == gt_str.replace(" ", "")
    try:
        if mv_verify(mv_parse(f"${gt_str}$"), mv_parse(f"${cand}$")):
            return True
    except Exception:
        pass
    try:
        return bool(mv_verify(mv_parse(gt_str), mv_parse(cand)))
    except Exception:
        return False


@torch.no_grad()
def generate_batch_dense_exact(
    model: AttnRes2DDense,
    packed: dict,
    prompt_token_lists: list[list[int]],
    eos_ids: set[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    presence_penalty: float,
    carry_cut: bool,
    device: torch.device,
) -> tuple[list[list[int]], list[bool]]:
    if flash_attn_with_kvcache is None:
        raise ImportError("flash-attn is required for fast FlashDecoding in eval_dense_math.py (`pip install flash-attn`).")
    B = len(prompt_token_lists)
    dtype = torch.bfloat16
    D, n_heads, n_kv_heads, head_dim = packed["dim"], packed["n_heads"], packed["n_kv_heads"], packed["head_dim"]
    eps, layers, vocab_size = packed["eps"], packed["layers"], packed["vocab_size"]

    p_lens = [len(p) for p in prompt_token_lists]
    max_prompt = max(p_lens)
    max_len = max_prompt + max_new_tokens + 8

    kv_cap = min(max_len, max(4096, ((max_prompt + 2047) // 2048) * 2048))
    k_caches = [torch.zeros(B, kv_cap, n_kv_heads, head_dim, dtype=dtype, device=device) for _ in layers]
    v_caches = [torch.zeros(B, kv_cap, n_kv_heads, head_dim, dtype=dtype, device=device) for _ in layers]

    def _ensure_kv_cap(needed_len: int) -> None:
        nonlocal kv_cap
        if needed_len < kv_cap:
            return
        cur_b = k_caches[0].shape[0]
        new_cap = min(max_len, max(needed_len + 16, kv_cap + 4096))
        for idx in range(len(k_caches)):
            nk = torch.zeros(cur_b, new_cap, n_kv_heads, head_dim, dtype=dtype, device=device)
            nv = torch.zeros(cur_b, new_cap, n_kv_heads, head_dim, dtype=dtype, device=device)
            nk[:, :kv_cap].copy_(k_caches[idx])
            nv[:, :kv_cap].copy_(v_caches[idx])
            k_caches[idx], v_caches[idx] = nk, nv
        kv_cap = new_cap

    pos_all = torch.arange(max_len, device=device, dtype=torch.long).unsqueeze(0)
    cos_all, sin_all = model.base.model.rotary_emb(torch.empty(1, max_len, D, dtype=dtype, device=device), pos_all)
    cos_all, sin_all = cos_all[0].to(dtype).contiguous(), sin_all[0].to(dtype).contiguous()

    h_carry = torch.zeros(B, 1, D, dtype=dtype, device=device)
    seqlens = torch.zeros(B, dtype=torch.int32, device=device)

    def decode_one_step(tok_ids: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        cur_b = tok_ids.shape[0]
        e_t = F.embedding(tok_ids.view(cur_b, 1), packed["emb_w"])
        cos_t = cos_all.index_select(0, pos_idx).view(cur_b, 1, 1, head_dim)
        sin_t = sin_all.index_select(0, pos_idx).view(cur_b, 1, 1, head_dim)

        a = e_t
        if not model.is_attnres:
            for ly, kc, vc in zip(layers, k_caches, v_caches):
                x1 = _rms_norm_fp32(a, ly["norm1"], eps)
                q, kn, vn = _qkv_norm_rope_compiled(x1, ly["w_qkv"], ly["q_norm"], ly["k_norm"], cos_t, sin_t, n_heads, n_kv_heads, head_dim, eps)
                ao = flash_attn_with_kvcache(q, kc, vc, k=kn, v=vn, cache_seqlens=seqlens, causal=True)
                a = a + F.linear(ao.reshape(cur_b, 1, -1), ly["w_o"])
                a = a + _mlp_out_compiled(_rms_norm_fp32(a, ly["norm2"], eps), ly["w_gu"], ly["w_d"])
            return F.linear(_rms_norm_fp32(a, packed["final_norm_w"], eps), packed["head_w"])[:, 0, :]

        v_hat_blocks = (
            rmsnorm_unweighted(e_t, eps).unsqueeze(-2)
            if model.use_v_blocks
            else e_t.new_empty(*e_t.shape[:-1], 0, e_t.shape[-1])
        )
        block_start = e_t
        write_slices: list[torch.Tensor] = []
        cur_h = (torch.zeros_like(h_carry) if carry_cut else h_carry) if model.has_carry else None
        h_next = cur_h
        for l_idx, (ly, kc, vc) in enumerate(zip(layers, k_caches, v_caches)):
            u1 = model.read_pool(2 * l_idx, a, v_hat_blocks, cur_h, v_prenormed=True)
            x1 = _rms_norm_fp32(u1, ly["norm1"], eps)
            q, kn, vn = _qkv_norm_rope_compiled(x1, ly["w_qkv"], ly["q_norm"], ly["k_norm"], cos_t, sin_t, n_heads, n_kv_heads, head_dim, eps)
            ao = flash_attn_with_kvcache(q, kc, vc, k=kn, v=vn, cache_seqlens=seqlens, causal=True)
            a = a + F.linear(ao.reshape(cur_b, 1, -1), ly["w_o"])

            u2 = model.read_pool(2 * l_idx + 1, a, v_hat_blocks, cur_h, v_prenormed=True)
            x2 = _rms_norm_fp32(u2, ly["norm2"], eps)
            a = a + _mlp_out_compiled(x2, ly["w_gu"], ly["w_d"])

            if model.has_carry and (l_idx + 1) == model.l_out and (not carry_cut):
                assert cur_h is not None
                h_next = model.update_carry(cur_h, a, e_t, write_slices, block_start, is_step=True)
            if (model.use_v_blocks or model.use_wwrite) and ((l_idx + 1) % model.block_size == 0) and ((l_idx + 1) < len(layers)):
                delta_b = a - block_start
                if model.use_wwrite and ((l_idx + 1) < model.l_out):
                    write_slices.append(delta_b)
                if model.use_v_blocks:
                    v_hat_blocks = torch.cat(
                        [v_hat_blocks, rmsnorm_unweighted(delta_b, eps).unsqueeze(-2)],
                        dim=-2,
                    )
                block_start = a
        a = model.read_pool(2 * len(layers), a, v_hat_blocks, cur_h, v_prenormed=True)
        if model.has_carry and (not carry_cut) and h_next is not None:
            h_carry.copy_(h_next)
        return F.linear(_rms_norm_fp32(a, packed["final_norm_w"], eps), packed["head_w"])[:, 0, :]

    last_logits = torch.zeros(B, vocab_size, dtype=dtype, device=device)
    for t in range(max_prompt):
        tok_t = torch.tensor([prompt_token_lists[i][t] if t < p_lens[i] else 0 for i in range(B)], dtype=torch.long, device=device)
        saved_h = h_carry.clone()
        logits_t = decode_one_step(tok_t, seqlens.long())
        for i in range(B):
            if t < p_lens[i]:
                seqlens[i] += 1
                if t == p_lens[i] - 1:
                    last_logits[i] = logits_t[i]
            else:
                h_carry[i] = saved_h[i]

    seen_mask = torch.zeros(B, vocab_size, dtype=torch.bool, device=device)
    gen_tokens: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B
    active_orig = list(range(B))

    next_tok = sample_next_token(last_logits, seen_mask, temperature, top_k, top_p, presence_penalty)
    for r, orig_i in enumerate(active_orig):
        tid = int(next_tok[r].item())
        gen_tokens[orig_i].append(tid)
        seen_mask[r, tid] = True
        if tid in eos_ids:
            finished[orig_i] = True

    for _ in range(1, max_new_tokens):
        keep_rows = [r for r, orig_i in enumerate(active_orig) if not finished[orig_i]]
        if not keep_rows:
            break
        cur_b = len(active_orig)
        if (cur_b - len(keep_rows)) >= max(1, cur_b // 4):
            keep_t = torch.tensor(keep_rows, dtype=torch.long, device=device)
            for idx in range(len(k_caches)):
                k_caches[idx] = k_caches[idx].index_select(0, keep_t).contiguous()
                v_caches[idx] = v_caches[idx].index_select(0, keep_t).contiguous()
            seqlens = seqlens.index_select(0, keep_t).contiguous()
            h_carry = h_carry.index_select(0, keep_t).contiguous()
            seen_mask = seen_mask.index_select(0, keep_t).contiguous()
            next_tok = next_tok.index_select(0, keep_t).contiguous()
            active_orig = [active_orig[r] for r in keep_rows]

        _ensure_kv_cap(int(seqlens.max().item()) + 2)
        logits_t = decode_one_step(next_tok, seqlens.long())
        seqlens.add_(1)
        next_tok = sample_next_token(logits_t, seen_mask, temperature, top_k, top_p, presence_penalty)
        for r, orig_i in enumerate(active_orig):
            if not finished[orig_i]:
                tid = int(next_tok[r].item())
                gen_tokens[orig_i].append(tid)
                seen_mask[r, tid] = True
                if tid in eos_ids:
                    finished[orig_i] = True

    del k_caches, v_caches
    torch.cuda.empty_cache()
    return gen_tokens, finished


def main() -> None:
    p = argparse.ArgumentParser(description="Exact Math & GPQA Evaluator for Dense 2D-AttnRes")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--bench-dir", type=Path, required=True)
    p.add_argument("--gpqa-path", type=Path, default=None, help="Optional path to gpqa_diamond jsonl")
    p.add_argument("--benchmarks", default="aime24,aime25,aime26,amc23")
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=32000)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=1.5)
    p.add_argument("--carry-cut", action="store_true", help="Zero out horizontal carry H_t <- 0 on the same weights")
    p.add_argument("--rank", type=int, default=int(os.environ.get("RANK", 0)))
    p.add_argument("--world", type=int, default=int(os.environ.get("WORLD_SIZE", 1)))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists() and args.out.stat().st_size > 128:
        print(f"[eval_dense_math] rank={args.rank} SKIP (already complete: {args.out})", flush=True)
        return

    device = torch.device(f"cuda:{args.rank % torch.cuda.device_count()}")
    torch.cuda.set_device(device)
    torch._dynamo.config.cache_size_limit = 256

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos_ids = {tok.eos_token_id}
    for extra_eos in ("<|im_end|>", "<|endoftext|>"):
        eid = tok.convert_tokens_to_ids(extra_eos)
        if isinstance(eid, int) and eid >= 0:
            eos_ids.add(eid)

    base = AutoModelForCausalLM.from_pretrained(str(args.ckpt), torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    extra_p = args.ckpt / "attnres_2d_extra.pt"
    if extra_p.exists():
        blob = torch.load(extra_p, map_location="cpu", weights_only=False)
        det_mode = blob.get("mode", "attnres_2d")
        if det_mode not in AttnRes2DDense.VALID_MODES:
            raise ValueError(f"Unsupported checkpoint mode={det_mode!r}; expected one of {AttnRes2DDense.VALID_MODES}")
        det_l_out = blob.get("l_out", None)
        det_vheads = int(blob.get("vec_heads") or 16)
        model = AttnRes2DDense(base, mode=det_mode, l_out=det_l_out, vec_heads=det_vheads).to(device).eval()
        model.load_extra(args.ckpt, map_location="cpu")
    else:
        model = AttnRes2DDense(base, mode="std").to(device).eval()
    packed = extract_packed_weights(model)

    all_tasks: list[dict] = []
    for bname in [b.strip() for b in args.benchmarks.split(",") if b.strip()]:
        for item in load_benchmark(bname, args.bench_dir, gpqa_path=args.gpqa_path):
            for s_idx in range(args.samples):
                all_tasks.append({**item, "sample_idx": s_idx})
    my_tasks = all_tasks[args.rank :: args.world]

    bos_user = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    mid_asst = tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

    partial_f = args.out.with_suffix(".partial.json")
    args_sig = {
        "ckpt": str(args.ckpt),
        "benchmarks": args.benchmarks,
        "samples": args.samples,
        "batch": args.batch,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "carry_cut": args.carry_cut,
        "rank": args.rank,
        "world": args.world,
    }
    records: list[dict] = []
    start_i = 0
    if partial_f.exists():
        try:
            prev_blob = json.loads(partial_f.read_text())
            prev_recs = prev_blob.get("records", [])
            if prev_blob.get("args_sig") == args_sig and len(prev_recs) > 0 and len(prev_recs) % args.batch == 0:
                records = prev_recs
                start_i = len(records)
                print(f"[eval_dense_math] rank={args.rank} RESUMED {start_i}/{len(my_tasks)} from {partial_f}", flush=True)
        except Exception:
            records, start_i = [], 0

    t0 = time.perf_counter()
    for i in range(start_i, len(my_tasks), args.batch):
        chunk = my_tasks[i : i + args.batch]
        torch.manual_seed(args.seed + args.rank * 100000 + i)
        p_lists = [bos_user + tok.encode(c["prompt"], add_special_tokens=False) + mid_asst for c in chunk]
        gens, fins = generate_batch_dense_exact(
            model, packed, p_lists, eos_ids,
            max_new_tokens=args.max_new_tokens, temperature=args.temperature,
            top_k=args.top_k, top_p=args.top_p, presence_penalty=args.presence_penalty,
            carry_cut=args.carry_cut, device=device,
        )
        for c, g_ids, fin in zip(chunk, gens, fins):
            txt = tok.decode(g_ids, skip_special_tokens=True)
            if c["bench"] == "gpqa_diamond":
                ok = grade_mcq_choice(txt, c["gt"]) if fin else False
            else:
                ok = grade_answer(txt, c["gt"], fin)
            records.append({
                "id": c["id"], "bench": c["bench"], "sample_idx": c["sample_idx"],
                "correct": bool(ok), "finished": bool(fin), "gen_tokens": len(g_ids),
            })
        acc = 100.0 * sum(r["correct"] for r in records) / len(records)
        avg_l = sum(r["gen_tokens"] for r in records) / len(records)
        tmp_p = args.out.with_suffix(".partial.tmp")
        tmp_p.write_text(json.dumps({"args_sig": args_sig, "mode": model.mode, "records": records}))
        tmp_p.replace(partial_f)
        print(f"  [rank {args.rank}] {len(records)}/{len(my_tasks)} | acc={acc:.1f}% | avg_len={avg_l:.0f} tok | {time.perf_counter()-t0:.0f}s", flush=True)

    tmp_out = args.out.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps({"args": vars(args), "mode": model.mode, "records": records}, indent=2, default=str))
    tmp_out.replace(args.out)
    if partial_f.exists():
        partial_f.unlink()
    print(f"[eval_dense_math] SAVED {args.out}", flush=True)


if __name__ == "__main__":
    main()
