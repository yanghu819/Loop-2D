#!/usr/bin/env python3
"""Fast Day-0 vLLM Continuous-Batching 32k Benchmark Evaluator for Loop-2D (`NVFP4 + MXFP8`).

Evaluates 19 GB Day-0 `NVFP4 + MXFP8` Loop-2D checkpoints (or Stock `TML-d24-varloop-research`
with optional `96 B - 28.4 KB` `--extra` cartridges or `--carry-cut` causal ablations) on:
  - Competition Math: `aime24` (30), `aime25` (30), `aime26` (30), `amc23` (40)
  - Broad Math:       `math500` (500)
  - OOD PhD Science:  `gpqa_diamond` (198)

Outputs `rank{r}.json` and `summary.json` 100% compatible with `scripts/score_eval.py`.

Examples:
    # Single-GPU or 8-GPU evaluation of the 144 B P=3 Ultra-Minimal NVFP4 checkpoint:
    python3 scripts/eval_vllm_moe.py \
        --model ./checkpoints/p3_144b_k6_nvfp4 \
        --minimal-plugin --loop-passes 3 --prefill-passes 1 \
        --bench-dir ./benchmarks --out-dir ./runs/vllm_eval_p3_144b \
        --benchmarks aime24,aime25,aime26,amc23 --samples-per-prob 8 --world 8

    # Mount a 96 B surgical cartridge onto untouched Stock NVFP4 weights:
    python3 scripts/eval_vllm_moe.py \
        --model ./TML-d24-varloop-research \
        --extra ./checkpoints/surgical_p2_24s_attnres_2d_extra.pt \
        --minimal-plugin --loop-passes 2 --prefill-passes 1 \
        --bench-dir ./benchmarks --out-dir ./runs/vllm_eval_p2_96b --world 8
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.eval_dense_math import grade_answer, load_benchmark
from scripts.eval_looped_moe import extract_answer_section, grade_mcq, load_gpqa_diamond


def _install_sitecustomize(work_dir: Path, use_minimal_plugin: bool) -> None:
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    mod_name = "loop2d.vllm_plugin_minimal" if use_minimal_plugin else "loop2d.vllm_plugin"
    sc = work_dir / "sitecustomize.py"
    sc.write_text(
        "import os, sys\n"
        "os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')\n"
        f"if {_REPO_ROOT!r} not in sys.path:\n"
        f"    sys.path.insert(0, {_REPO_ROOT!r})\n"
        "if os.environ.get('LOOP2D_DISABLE', '').strip() != '1':\n"
        f"    from {mod_name} import register_vllm_plugin\n"
        "    register_vllm_plugin()\n"
    )
    cur_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur_pp.split(os.pathsep) if p]
    for p in (str(work_dir), _REPO_ROOT):
        if p not in parts:
            parts.insert(0, p)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)


def run_worker(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_f = args.out_dir / f"rank{args.rank}.json"
    if out_f.exists() and out_f.stat().st_size > 128:
        print(f"[eval_vllm_moe] rank={args.rank} SKIP (already complete: {out_f})", flush=True)
        return

    work_dir = Path(tempfile.mkdtemp(prefix=f"l2d_veval_r{args.rank}_"))
    try:
        if (not args.stock) and (not args.carry_cut) and args.prefill_passes < 2 and os.environ.get("LOOP2D_FORCE_PF1", "0") != "1":
            args.prefill_passes = 2
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        os.environ["LOOP2D_PREFILL_PASSES"] = str(args.prefill_passes)
        if args.carry_cut:
            os.environ["LOOP2D_CARRY_CUT"] = "1"
        else:
            os.environ.pop("LOOP2D_CARRY_CUT", None)

        if args.stock:
            os.environ["LOOP2D_DISABLE"] = "1"
            os.environ.pop("LOOP2D_EXTRA_PATH", None)
        else:
            os.environ.pop("LOOP2D_DISABLE", None)
            if args.extra is not None:
                os.environ["LOOP2D_EXTRA_PATH"] = str(args.extra.resolve())
            else:
                os.environ.pop("LOOP2D_EXTRA_PATH", None)
            _install_sitecustomize(work_dir, use_minimal_plugin=args.minimal_plugin)

        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=False, local_files_only=True)
        stop_ids = [200006, 199999]
        if tok.eos_token_id is not None and int(tok.eos_token_id) not in stop_ids:
            stop_ids.append(int(tok.eos_token_id))

        benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
        tasks: list[dict] = []
        for b in benches:
            if b == "gpqa_diamond":
                gpqa_p = args.gpqa_path or (args.bench_dir / "gpqa_diamond.jsonl")
                if not gpqa_p.is_file():
                    raise FileNotFoundError(f"GPQA-Diamond file not found: {gpqa_p}")
                items = load_gpqa_diamond(gpqa_p)
            else:
                items = load_benchmark(b, args.bench_dir)
            for it in items:
                q = it["prompt"].strip()
                if "\\boxed" not in q:
                    q = q + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
                rendered = tok.apply_chat_template(
                    [{"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort=args.reasoning_effort,
                )
                p_toks = tok.encode(rendered, add_special_tokens=False)
                for s_idx in range(args.samples_per_prob):
                    tasks.append(
                        {
                            "global_idx": len(tasks),
                            "id": it["id"],
                            "bench": b,
                            "sample_idx": s_idx,
                            "gt": it["gt"],
                            "prompt_toks": p_toks,
                        }
                    )

        my_tasks = tasks[args.rank :: args.world]
        if not my_tasks:
            out_f.write_text(json.dumps({"records": []}))
            return

        max_prompt = max(len(t["prompt_toks"]) for t in my_tasks)
        max_model_len = max(36864, max_prompt + args.max_new_tokens + 64)
        t_load = time.perf_counter()
        llm = LLM(
            model=str(args.model),
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            max_num_seqs=args.max_num_seqs,
            enable_chunked_prefill=True,
            max_num_batched_tokens=args.max_num_batched_tokens,
            enable_prefix_caching=False,
            gpu_memory_utilization=args.gpu_memory_utilization,
            hf_overrides={"text_config": {"loop_num_passes": int(args.loop_passes), "loop_share_cache": False}},
            trust_remote_code=False,
        )
        print(
            f"[eval_vllm_moe] rank={args.rank}/{args.world} P={args.loop_passes} PF={args.prefill_passes} "
            f"stock={args.stock} min={args.minimal_plugin} cut={args.carry_cut} tasks={len(my_tasks)} "
            f"loaded in {time.perf_counter() - t_load:.1f}s",
            flush=True,
        )

        prompts = [{"prompt_token_ids": t["prompt_toks"]} for t in my_tasks]
        sp_list = [
            SamplingParams(
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k if args.top_k > 0 else -1,
                max_tokens=min(args.max_new_tokens, max_model_len - len(t["prompt_toks"]) - 16),
                stop_token_ids=stop_ids,
                seed=int(args.seed + t["global_idx"]),
            )
            for t in my_tasks
        ]

        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params=sp_list, use_tqdm=False)
        dt = time.perf_counter() - t0

        records: list[dict] = []
        stop_set = set(stop_ids)
        total_gen = 0
        for item, req_out in zip(my_tasks, outputs):
            comp = req_out.outputs[0]
            g_ids = list(comp.token_ids)
            total_gen += len(g_ids)
            fin = (comp.finish_reason == "stop") or (bool(g_ids) and g_ids[-1] in stop_set)
            raw_txt = tok.decode(g_ids, skip_special_tokens=False)
            ans_txt = extract_answer_section(raw_txt)
            if item["bench"] == "gpqa_diamond":
                ok = grade_mcq(ans_txt, item["gt"]) if fin else False
                if (not ok) and fin and (ans_txt != raw_txt):
                    ok = grade_mcq(raw_txt, item["gt"])
            else:
                ok = grade_answer(ans_txt, item["gt"], fin)
                if (not ok) and (ans_txt != raw_txt):
                    ok = grade_answer(raw_txt, item["gt"], fin)
            records.append(
                {
                    "id": item["id"],
                    "bench": item["bench"],
                    "sample_idx": item["sample_idx"],
                    "correct": bool(ok),
                    "finished": bool(fin),
                    "gen_tokens": len(g_ids),
                }
            )

        acc = 100.0 * sum(r["correct"] for r in records) / len(records)
        avg_l = total_gen / len(records)
        tps = total_gen / max(dt, 1e-6)
        tmp_f = args.out_dir / f"rank{args.rank}.json.tmp"
        tmp_f.write_text(json.dumps({"records": records}))
        tmp_f.replace(out_f)
        print(
            f"[eval_vllm_moe] rank={args.rank} DONE | {len(records)} rollouts | acc={acc:.2f}% | "
            f"avg_len={avg_l:.0f} tok | {dt:.1f}s ({tps:.0f} tok/s) -> {out_f}",
            flush=True,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast Day-0 vLLM 32k Benchmark Evaluator for Loop-2D NVFP4")
    ap.add_argument("--model", type=Path, required=True, help="Path to 19 GB NVFP4+MXFP8 model directory")
    ap.add_argument("--extra", type=Path, default=None, help="Optional sidecar attnres_2d_extra.pt cartridge")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bench-dir", type=Path, required=True)
    ap.add_argument("--gpqa-path", type=Path, default=None)
    ap.add_argument("--stock", action="store_true", help="Disable Loop-2D plugin (evaluate pure Stock P-pass)")
    ap.add_argument("--minimal-plugin", action="store_true", help="Use Ultra-Minimal 1-Vector Core-Only vLLM plugin")
    ap.add_argument("--carry-cut", action="store_true", help="Causal wire-cut ablation (H_{t-1} <- 0 on same weights)")
    ap.add_argument("--loop-passes", type=int, default=3)
    ap.add_argument("--prefill-passes", type=int, default=1)
    ap.add_argument("--benchmarks", default="aime24,aime25,aime26,amc23")
    ap.add_argument("--samples-per-prob", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32768)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=None, help="Worker rank (omit to auto-launch --world workers)")
    ap.add_argument("--world", type=int, default=1, help="Number of data-parallel GPUs")
    ap.add_argument("--gpus", type=str, default=None, help="Optional comma-separated GPU IDs (e.g. '0,1,2,3')")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_f = args.out_dir / "summary.json"
    if args.rank is None and summary_f.is_file() and summary_f.stat().st_size > 64:
        print(f"[eval_vllm_moe] SKIP {args.out_dir} (summary.json already complete)", flush=True)
        return

    if args.rank is not None:
        run_worker(args)
        return

    gpu_ids = [x.strip() for x in args.gpus.split(",") if x.strip()] if args.gpus else [str(r) for r in range(args.world)]
    if len(gpu_ids) < args.world:
        raise ValueError(f"--gpus ({gpu_ids}) has fewer entries than --world ({args.world})")

    if args.world == 1 and not args.gpus:
        args.rank = 0
        run_worker(args)
    else:
        base_cmd = [sys.executable, str(Path(__file__).resolve())]
        raw_argv = sys.argv[1:]
        failed: list[tuple[int, int]] = []
        for attempt in range(1, 4):
            pending_ranks = [
                r for r in range(args.world)
                if not ((args.out_dir / f"rank{r}.json").is_file() and (args.out_dir / f"rank{r}.json").stat().st_size > 128)
            ]
            if not pending_ranks:
                failed = []
                break
            if attempt > 1:
                print(f"[eval_vllm_moe] Retry attempt {attempt}/3 for incomplete ranks: {pending_ranks}", flush=True)
                time.sleep(4.0)
            procs: list[tuple[int, subprocess.Popen, object]] = []
            for r in pending_ranks:
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpu_ids[r]
                log_f = (args.out_dir / f"rank{r}.log").open("a")
                p = subprocess.Popen(
                    [*base_cmd, *raw_argv, "--rank", str(r)],
                    env=env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )
                procs.append((r, p, log_f))
                time.sleep(0.8)
            failed = []
            for r, p, log_f in procs:
                rc = p.wait()
                log_f.close()
                if rc != 0:
                    failed.append((r, rc))
            if not failed:
                break
        if failed:
            raise RuntimeError(f"[eval_vllm_moe] Worker ranks failed after 3 attempts: {failed} (check {args.out_dir}/rank*.log)")

    subprocess.run(
        [
            sys.executable,
            str(Path(_REPO_ROOT) / "scripts" / "score_eval.py"),
            "--arms",
            f"target={args.out_dir}",
            "--out",
            str(summary_f),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
