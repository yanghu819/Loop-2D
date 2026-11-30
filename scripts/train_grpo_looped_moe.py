"""Exact On-Policy Outcome RL (GRPO) Trainer for 26.4B Looped MoE (`AttnRes2DLoopedMoE`).

Directly compares Stock VarLoop (`--mode std --loop-passes 3`) vs Loop-2D (`--mode attnres_2d_pure`
or `--mode attnres_2d_grid --loop-passes 3`) under identical on-policy group rollout & verified
math outcome rewards on 8-16x H200 GPUs.

Key design:
  - Each 141 GB H200 GPU holds the full bfloat16 model (52.8 GB) + selective DDP optimizer
    over all 24-layer Self-Attention, SConv, BlockAttnRes, MessageAttnRes, MessageGate,
    128-expert MoE routers, RMSNorms, and 2D-AttnRes (~12.6 GB AdamW state), freezing only
    static expert FFN MLPs + embeddings.
  - Zero FSDP weight-gathering overhead during rollout: every rank runs fast CUDAGraph +
    FlashDecoding batched generation (`generate_batch_looped_moe`) on `G` rollouts per prompt.
  - DAPO/Dr.GRPO zero-variance group filtering + deterministic gradient all-reduce across all
    ranks (zero NCCL deadlock even when some ranks solve 8/8 or 0/8).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from safetensors.torch import save_file
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from loop2d.looped_moe import AttnRes2DLoopedMoE, _softcap, generate_batch_looped_moe
from scripts.eval_dense_math import grade_answer, load_benchmark
from scripts.eval_looped_moe import extract_answer_section


def init_dist() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank, torch.device("cuda", local_rank)


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    ans = "".join(out).strip()
    return ans if (depth == 0 and ans) else None


def load_rl_math_prompts(
    data_path: Path,
    tok: AutoTokenizer,
    bench_dir: Path | None,
    reasoning_effort: str = "high",
    max_prompt_tokens: int = 1536,
    max_prompts: int = 1024,
    min_ref_gen_len: int = 1000,
) -> list[dict]:
    """Load deduplicated, benchmark-decontaminated math RL prompts with verified ground truth."""
    banned_prefixes: set[str] = set()
    if bench_dir is not None and bench_dir.exists():
        for b in ("aime24", "aime25", "aime26", "amc23", "math500"):
            try:
                for it in load_benchmark(b, bench_dir):
                    norm = re.sub(r"\s+", " ", it["prompt"].strip().lower())[:120]
                    if norm:
                        banned_prefixes.add(norm)
            except Exception:
                pass

    files = sorted(data_path.glob("*.jsonl")) if data_path.is_dir() else [data_path]
    seen_keys: set[str] = set()
    items: list[dict] = []

    for fp in files:
        with fp.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if "gen_len" in r and int(r.get("gen_len", 0)) < min_ref_gen_len:
                    continue
                gt = r.get("gt") or r.get("answer") or r.get("final_answer") or r.get("target")
                if gt is None and r.get("correct") is True:
                    if "response" in r and isinstance(r["response"], str):
                        gt = _extract_last_boxed(r["response"])
                    elif "gen_ids" in r and isinstance(r["gen_ids"], list):
                        gt = _extract_last_boxed(extract_answer_section(tok.decode(r["gen_ids"], skip_special_tokens=False)))
                if gt is None:
                    continue
                gt_str = str(gt).strip()
                if not gt_str or len(gt_str) > 64:
                    continue

                p_toks: list[int] | None = None
                norm_q = ""
                q_raw = r.get("prompt") or r.get("question") or r.get("problem")
                if isinstance(q_raw, str) and q_raw.strip():
                    q = q_raw.strip()
                    norm_q = re.sub(r"\s+", " ", q.lower())[:120]
                    if norm_q in banned_prefixes:
                        continue
                    if "\\boxed" not in q:
                        q = q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
                    rendered = tok.apply_chat_template(
                        [{"role": "user", "content": q}],
                        tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort,
                    )
                    p_toks = tok.encode(rendered, add_special_tokens=False)
                elif isinstance(r.get("prompt_ids"), list) and r["prompt_ids"]:
                    p_toks = [int(x) for x in r["prompt_ids"]]
                    dec_p = tok.decode(p_toks, skip_special_tokens=True)
                    norm_q = re.sub(r"\s+", " ", dec_p.lower())[:120]
                    if any(bp in norm_q for bp in banned_prefixes if len(bp) > 30):
                        continue

                if not p_toks or len(p_toks) > max_prompt_tokens:
                    continue
                dedup_k = norm_q if norm_q else str(p_toks[:48])
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)
                items.append({"id": str(r.get("id", len(items))), "prompt_toks": p_toks, "gt": gt_str})
                if len(items) >= max_prompts:
                    return items
    return items


def chunked_response_nll(
    h_final: torch.Tensor,
    labels: torch.LongTensor,
    lm_weight: torch.Tensor,
    softcap: float,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, int]:
    """Exact shifted response-token NLL with softcap=30 in O(chunk * V) VRAM."""
    h_flat = h_final[:, :-1, :].reshape(-1, h_final.shape[-1])
    y_flat = labels[:, 1:].reshape(-1)
    valid = y_flat != -100
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return h_flat.sum() * 0.0, 0
    h_v, y_v = h_flat[valid], y_flat[valid]

    def _ce_chunk(hc: torch.Tensor, yc: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(_softcap(F.linear(hc, w).float(), softcap), yc, reduction="sum")

    loss_sum = h_v.new_zeros((), dtype=torch.float32)
    for c0 in range(0, n_valid, chunk_size):
        hc, yc = h_v[c0 : c0 + chunk_size], y_v[c0 : c0 + chunk_size]
        loss_sum = loss_sum + checkpoint(_ce_chunk, hc, yc, lm_weight, use_reentrant=False)
    return loss_sum / float(n_valid), n_valid


def save_grpo_checkpoint(
    out_dir: Path,
    model: AttnRes2DLoopedMoE,
    src_ckpt_dir: Path,
    rank: int,
    step: int,
    tag: str,
) -> None:
    if dist.is_initialized():
        dist.barrier()
    if rank != 0:
        if dist.is_initialized():
            dist.barrier()
        return

    ckpt_dir = out_dir / f"ckpt_{tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fp32_sub = (
        "e_score_correction_bias", "mlp.gate.weight", "post_attention_convolution",
        "post_mlp_convolution", "sconv.conv1d", "attention_input", "mlp_input",
        "final_input", "message_input", "message_gate_proj", "forget_gate_proj",
    )
    extra_state: dict[str, torch.Tensor] = {}
    base_tensors: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if k.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
            extra_state[k] = v.detach().float().cpu().contiguous()
        elif any(s in k for s in fp32_sub):
            base_tensors[k] = v.detach().float().cpu().contiguous()
        else:
            base_tensors[k] = v.detach().to(torch.bfloat16).cpu().contiguous()

    max_bytes = int(4.5 * (1024 ** 3))
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_b, tot_b = 0, 0
    for k in sorted(base_tensors.keys()):
        t = base_tensors[k]
        nb = t.numel() * t.element_size()
        tot_b += nb
        if cur and cur_b + nb > max_bytes:
            shards.append(cur)
            cur, cur_b = {}, 0
        cur[k] = t
        cur_b += nb
    if cur:
        shards.append(cur)

    wmap: dict[str, str] = {}
    for idx, sd in enumerate(shards, start=1):
        fn = f"model-{idx:05d}-of-{len(shards):05d}.safetensors"
        save_file(sd, str(ckpt_dir / fn))
        for k in sd:
            wmap[k] = fn
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": tot_b}, "weight_map": wmap}, indent=2)
    )
    if model.has_carry:
        torch.save(
            {
                "mode": model.mode,
                "loop_num_passes": model.loop_passes,
                "vec_heads": model.vec_heads,
                "step": step,
                "attnres_2d_state": extra_state,
            },
            ckpt_dir / "attnres_2d_extra.pt",
        )
    for fn in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"]:
        src_f, dst_f = src_ckpt_dir / fn, ckpt_dir / fn
        if src_f.exists() and not dst_f.exists():
            shutil.copy2(src_f, dst_f)
    if (src_ckpt_dir / "tiktoken").exists() and not (ckpt_dir / "tiktoken").exists():
        shutil.copytree(src_ckpt_dir / "tiktoken", ckpt_dir / "tiktoken")
    if dist.is_initialized():
        dist.barrier()


def main() -> None:
    p = argparse.ArgumentParser(description="Paired On-Policy Outcome RL (GRPO) for Looped MoE P=3")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--init-extra", type=Path, default=None)
    p.add_argument("--prompt-data", type=Path, required=True)
    p.add_argument("--bench-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--mode", choices=list(AttnRes2DLoopedMoE.VALID_MODES), default="attnres_2d_pure")
    p.add_argument("--loop-passes", type=int, default=3)
    p.add_argument("--passes", type=int, default=4)
    p.add_argument("--backprop-last", type=int, default=2)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-rollout-tokens", type=int, default=6144)
    p.add_argument("--max-train-seq-len", type=int, default=7168)
    p.add_argument("--max-prompts", type=int, default=1024)
    p.add_argument("--min-ref-gen-len", type=int, default=1000)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--lr-base", type=float, default=1e-6)
    p.add_argument("--lr-attnres-q", type=float, default=2e-5)
    p.add_argument("--lr-lambda", type=float, default=1e-3)
    p.add_argument("--lr-scalar", type=float, default=1e-2)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rank, world, local_rank, device = init_dist()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(args.model))
    eos_ids = {200006, 199999}
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))

    prompts = load_rl_math_prompts(
        args.prompt_data, tok, args.bench_dir,
        max_prompts=args.max_prompts, min_ref_gen_len=args.min_ref_gen_len,
    )
    if len(prompts) < world:
        raise RuntimeError(f"Too few RL prompts ({len(prompts)}) loaded from {args.prompt_data}")
    rng = random.Random(args.seed)
    rng.shuffle(prompts)

    t0 = time.perf_counter()
    extra_p = args.init_extra if (args.mode != "std") else None
    model = AttnRes2DLoopedMoE.from_bf16_dir(
        args.model, mode=args.mode, loop_num_passes=args.loop_passes, extra_path=extra_p,
        grad_checkpoint=True, attn_backend="flex", dtype=torch.bfloat16, device=device,
    )

    # Freeze static 128-expert FFNs + embeddings; train all attention, SConv, loop gates, routers & 2D-AttnRes
    frozen_sub = ("embed_tokens.", "lm_head.", ".mlp.experts.")
    trainable_params: list[nn.Parameter] = []
    base_p, attnres_q_p, lambda_p, scalar_p = [], [], [], []
    attnres_q_sub = ("attention_input.query", "mlp_input.query", "final_input.query", "message_input.query")
    for name, param in model.named_parameters():
        if any(fs in name for fs in frozen_sub):
            param.requires_grad_(False)
            continue
        param.requires_grad_(True)
        trainable_params.append(param)
        if name.startswith("g_h_") or name == "w_beta.bias":
            scalar_p.append(param)
        elif name in ("theta_lambda", "w_beta.weight"):
            lambda_p.append(param)
        elif any(s in name for s in attnres_q_sub):
            attnres_q_p.append(param)
        else:
            base_p.append(param)

    groups = []
    if base_p:
        groups.append({"params": base_p, "lr": args.lr_base, "weight_decay": 0.0})
    if attnres_q_p:
        groups.append({"params": attnres_q_p, "lr": args.lr_attnres_q, "weight_decay": 0.0})
    if lambda_p:
        groups.append({"params": lambda_p, "lr": args.lr_lambda, "weight_decay": 0.0})
    if scalar_p:
        groups.append({"params": scalar_p, "lr": args.lr_scalar, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    if rank == 0:
        n_tr = sum(p.numel() for p in trainable_params)
        print(
            f"[GRPO] mode={args.mode} P={args.loop_passes} world={world} G={args.group_size} "
            f"prompts={len(prompts)} trainable={n_tr/1e6:.1f}M added_2d={model.count_added_params():,} "
            f"loaded in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        (args.out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    log_path = args.out_dir / "metrics.jsonl"
    t_run = time.perf_counter()

    for step in range(1, args.steps + 1):
        ts = time.perf_counter()
        item = prompts[((step - 1) * world + rank) % len(prompts)]
        p_toks = item["prompt_toks"]
        gt = item["gt"]

        # 1. Fast CUDAGraph Batched On-Policy Rollout
        model.eval()
        torch.manual_seed(args.seed + step * 10007 + rank)
        gens, fins = generate_batch_looped_moe(
            model, [p_toks] * args.group_size, eos_ids,
            max_new_tokens=args.max_rollout_tokens, temperature=args.temperature,
            top_p=args.top_p, use_cuda_graph=True, device=device,
        )

        rewards: list[float] = []
        for g_ids, fin in zip(gens, fins):
            raw_txt = tok.decode(g_ids, skip_special_tokens=False)
            ans_txt = extract_answer_section(raw_txt)
            ok = grade_answer(ans_txt, gt, fin)
            if (not ok) and (ans_txt != raw_txt):
                ok = grade_answer(raw_txt, gt, fin)
            rewards.append(1.0 if ok else 0.0)

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        is_active = 1.0 if std_r > 1e-6 else 0.0
        advs = [((r - mean_r) / (std_r + 1e-4)) if is_active > 0 else 0.0 for r in rewards]
        t_roll = time.perf_counter() - ts

        # 2. Exact Jacobi Multipass Policy-Gradient Backward
        model.train()
        opt.zero_grad(set_to_none=True)
        pg_loss_val = 0.0
        if is_active > 0:
            for g_ids, adv in zip(gens, advs):
                if abs(adv) < 1e-6 or len(g_ids) == 0:
                    continue
                seq = (p_toks + g_ids)[: args.max_train_seq_len]
                lbl = ([-100] * len(p_toks) + g_ids)[: args.max_train_seq_len]
                if len(seq) <= len(p_toks):
                    continue
                seq_t = torch.tensor([seq], dtype=torch.long, device=device)
                lbl_t = torch.tensor([lbl], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    h = model.forward_multipass(
                        seq_t,
                        passes=(args.passes if model.has_carry else 1),
                        backprop_last=(args.backprop_last if model.has_carry else 1),
                        return_hidden=True,
                    )["hidden"]
                    nll_i, n_val = chunked_response_nll(
                        h, lbl_t, model.lm_head.weight, model.cfg.final_logit_softcapping,
                    )
                if n_val > 0:
                    loss_i = (float(adv) / float(args.group_size)) * nll_i
                    loss_i.backward()
                    pg_loss_val += float(loss_i.item())

        # 3. Deterministic All-Reduce Across All Ranks
        stat_vec = torch.tensor(
            [
                is_active,
                sum(rewards),
                float(len(rewards)),
                sum(len(g) for g in gens),
                sum(1.0 for f in fins if f),
                pg_loss_val,
            ],
            dtype=torch.float64,
            device=device,
        )
        if dist.is_initialized():
            dist.all_reduce(stat_vec, op=dist.ReduceOp.SUM)
        active_groups = float(stat_vec[0].item())
        denom = max(1.0, active_groups)

        for param in trainable_params:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            if dist.is_initialized():
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(denom)

        if active_groups > 0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
            gnorm = 0.0

        dt = time.perf_counter() - ts
        if rank == 0:
            tot_roll = max(1.0, float(stat_vec[2].item()))
            acc = 100.0 * float(stat_vec[1].item()) / tot_roll
            avg_len = float(stat_vec[3].item()) / tot_roll
            fin_rate = 100.0 * float(stat_vec[4].item()) / tot_roll
            mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            tel = model.collect_telemetry()
            rec = {
                "step": step,
                "reward_acc": round(acc, 2),
                "active_groups": int(active_groups),
                "world_groups": world,
                "avg_gen_tokens": round(avg_len, 1),
                "finish_pct": round(fin_rate, 1),
                "gnorm": round(gnorm, 4),
                "rollout_s": round(t_roll, 1),
                "step_s": round(dt, 1),
                "mem_gib": round(mem_gb, 1),
                "telemetry": tel,
            }
            print(
                f"step {step:3d}/{args.steps} | acc={acc:5.1f}% | active={int(active_groups)}/{world} "
                f"| len={avg_len:5.0f} | gn={gnorm:.3f} | roll={t_roll:.1f}s tot={dt:.1f}s | mem={mem_gb:.1f}GiB",
                flush=True,
            )
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

        if step % args.save_every == 0 or step == args.steps:
            tag = "final" if step == args.steps else f"step{step}"
            save_grpo_checkpoint(args.out_dir, model, args.model, rank, step, tag=tag)
            if rank == 0:
                print(f"[GRPO ckpt] saved ckpt_{tag}", flush=True)

    if rank == 0:
        (args.out_dir / "summary.json").write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "loop_passes": args.loop_passes,
                    "steps": args.steps,
                    "wall_s": round(time.perf_counter() - t_run, 1),
                    "telemetry": model.collect_telemetry(),
                },
                indent=2,
            )
        )
        print("=== GRPO COMPLETE ===", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
