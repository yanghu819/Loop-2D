#!/usr/bin/env python3
"""Generate 100% On-Policy Verified Math Reasoning Trajectories with Stock P=4 in vLLM.

Reads decontaminated math problem-answer pairs from `--raw-math-dir` (e.g. OpenR1-Math-220k
parquet/jsonl shards — prompts & ground-truth answers ONLY, discarding foreign DeepSeek-R1 traces),
generates native `TML-d24-varloop` `P=4` (`reasoning_effort="high"`) rollouts across `--world` GPUs,
keeps ONLY complete trajectories whose final `\boxed{}` answer passes symbolic `math_verify`,
and writes clean `{"messages": [...]}` JSONL ready for `scripts/pack_sft_data.py`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.eval_dense_math import grade_answer
from scripts.eval_looped_moe import extract_answer_section
from scripts.pack_sft_data import is_contaminated, iter_raw_records, load_eval_prompts_for_decontam


def collect_clean_math_problems(
    raw_dir: Path,
    bench_dir: Path,
    gpqa_path: Path | None,
    max_problems: int,
    seed: int,
) -> list[dict]:
    eval_prompts = load_eval_prompts_for_decontam(bench_dir, gpqa_path)
    candidates: list[dict] = []
    seen: set[str] = set()
    for rec in iter_raw_records(raw_dir):
        prob = str(rec.get("problem") or rec.get("question") or rec.get("prompt") or "").strip()
        ans = str(rec.get("answer") or rec.get("ground_truth") or "").strip()
        if not prob or not ans or len(ans) > 128:
            continue
        key = " ".join(prob.lower().split())
        if key in seen:
            continue
        if is_contaminated(prob, eval_prompts):
            continue
        seen.add(key)
        candidates.append({"problem": prob, "answer": ans})
        if len(candidates) >= max_problems * 4:
            break
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:max_problems]


def run_worker(args: argparse.Namespace) -> None:
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["LOOP2D_DISABLE"] = "1"
    problems = json.loads((args.out_dir / "SelectedProblems.json").read_text())
    my_probs = problems[args.rank :: args.world]
    out_f = args.out_dir / f"shard_rank{args.rank}.jsonl"
    if out_f.is_file() and out_f.stat().st_size > 256:
        print(f"[gen_onpolicy_math] rank={args.rank} SKIP ({out_f} exists)", flush=True)
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=False, local_files_only=True)
    stop_ids = [200006, 199999]
    if tok.eos_token_id is not None and int(tok.eos_token_id) not in stop_ids:
        stop_ids.append(int(tok.eos_token_id))

    prompts = []
    q_texts = []
    for it in my_probs:
        q = it["problem"].strip()
        if "\\boxed" not in q:
            q = q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort="high",
        )
        prompts.append({"prompt_token_ids": tok.encode(rendered, add_special_tokens=False)})
        q_texts.append(q)

    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=1,
        max_model_len=args.max_new_tokens + 2048,
        max_num_seqs=args.max_num_seqs,
        enable_chunked_prefill=True,
        max_num_batched_tokens=16384,
        enable_prefix_caching=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        hf_overrides={"text_config": {"loop_num_passes": int(args.teacher_passes), "loop_share_cache": False}},
        trust_remote_code=False,
    )
    sp = SamplingParams(
        n=args.samples_per_prob,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        stop_token_ids=stop_ids,
        seed=args.seed + args.rank * 1000,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params=sp, use_tqdm=False)
    dt = time.perf_counter() - t0

    stop_set = set(stop_ids)
    kept = 0
    kept_toks = 0
    tmp_f = out_f.with_suffix(".jsonl.tmp")
    with tmp_f.open("w", encoding="utf-8") as f:
        for it, q_txt, req_out in zip(my_probs, q_texts, outputs):
            for comp in req_out.outputs:
                g_ids = list(comp.token_ids)
                fin = (comp.finish_reason == "stop") or (bool(g_ids) and g_ids[-1] in stop_set)
                if not fin or len(g_ids) < 64:
                    continue
                raw_txt = tok.decode(g_ids, skip_special_tokens=False)
                ans_txt = extract_answer_section(raw_txt)
                if not grade_answer(ans_txt, it["answer"], True):
                    continue
                # Extract thinking & final content cleanly for Inkling chat_template
                think_txt = ""
                if "<|content_thinking|>" in raw_txt and "<|content_text|>" in raw_txt:
                    think_txt = raw_txt.split("<|content_thinking|>", 1)[-1].rsplit("<|content_text|>", 1)[0].strip()
                clean_ans = ans_txt.strip()
                if not think_txt or not clean_ans:
                    continue
                row = {
                    "messages": [
                        {"role": "user", "content": q_txt},
                        {"role": "assistant", "content": clean_ans, "reasoning_content": think_txt},
                    ],
                    "gen_tokens": len(g_ids),
                    "teacher_passes": args.teacher_passes,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                kept_toks += len(g_ids)
    tmp_f.replace(out_f)
    print(
        f"[gen_onpolicy_math] rank={args.rank} DONE in {dt:.1f}s | kept={kept} verified chains | "
        f"assistant_tokens={kept_toks/1e6:.2f}M -> {out_f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--raw-math-dir", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--gpqa-path", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--teacher-passes", type=int, default=4)
    ap.add_argument("--max-problems", type=int, default=3600)
    ap.add_argument("--samples-per-prob", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=8000)
    ap.add_argument("--max-num-seqs", type=int, default=96)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--world", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged_f = args.out_dir / "verified_onpolicy_math_t4.jsonl"
    if args.rank is None and merged_f.is_file() and merged_f.stat().st_size > 1024:
        print(f"[gen_onpolicy_math] SKIP ({merged_f} already complete)", flush=True)
        return

    if args.rank is not None:
        run_worker(args)
        return

    sel_f = args.out_dir / "SelectedProblems.json"
    if not sel_f.is_file():
        probs = collect_clean_math_problems(args.raw_math_dir, args.bench_dir, args.gpqa_path, args.max_problems, args.seed)
        sel_f.write_text(json.dumps(probs, ensure_ascii=False))
        print(f"[gen_onpolicy_math] Selected {len(probs)} decontaminated math problems -> {sel_f}", flush=True)

    procs = []
    base_cmd = [sys.executable, str(Path(__file__).resolve())]
    raw_argv = sys.argv[1:]
    for r in range(args.world):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(r)
        lf = (args.out_dir / f"rank{r}.log").open("a")
        p = subprocess.Popen([*base_cmd, *raw_argv, "--rank", str(r)], env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((r, p, lf))
    failed = []
    for r, p, lf in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            failed.append((r, rc))
    if failed:
        raise RuntimeError(f"Worker ranks failed: {failed}")

    total_rows, total_toks = 0, 0
    with merged_f.open("w", encoding="utf-8") as out:
        for r in range(args.world):
            sf = args.out_dir / f"shard_rank{r}.jsonl"
            with sf.open(encoding="utf-8") as inp:
                for line in inp:
                    if line.strip():
                        row = json.loads(line)
                        total_toks += int(row.get("gen_tokens", 0))
                        total_rows += 1
                        out.write(line)
    print(f"[gen_onpolicy_math] MERGED {total_rows} verified TML-d24 P={args.teacher_passes} chains ({total_toks/1e6:.2f}M assistant tokens) -> {merged_f}", flush=True)


if __name__ == "__main__":
    main()
