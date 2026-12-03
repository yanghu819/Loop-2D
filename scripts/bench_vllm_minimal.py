#!/usr/bin/env python3
"""Day-0 vLLM Speed, Long-Prompt TTFT, & Parity Benchmark for Ultra-Minimal Loop-2D."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from transformers import AutoTokenizer

MATH_BENCH_PROMPTS = [
    "Find the number of ordered pairs of positive integers $(a, b)$ such that $a + 2b = 100$ and $\\gcd(a, b) = 4$. Solve step by step and put your final answer in \\boxed{}.",
    "Let $P(x) = x^4 + ax^3 + bx^2 + cx + d$ be a polynomial with real coefficients such that $P(1) = 10$, $P(2) = 20$, and $P(3) = 30$. Compute $\\frac{P(12) + P(-8)}{10}$. Put your final answer in \\boxed{}.",
    "Find all positive integers $n$ such that $n^2 + 19n + 88$ is a perfect square, and compute the sum of all such $n$. Put your final answer in \\boxed{}.",
]


def _make_ultramini_extra(out_path: Path, num_passes: int, zero_gates: bool = False, dim: int = 2304) -> Path:
    lams = torch.linspace(0.25, 0.95, dim, dtype=torch.float32)
    val = 0.0 if zero_gates else 0.25
    st = {
        "g_h_pre_att": torch.zeros(5, dtype=torch.float32),
        "g_h_pre_mlp": torch.zeros(6, dtype=torch.float32),
        "g_h_core_att": torch.full((12, num_passes), val, dtype=torch.float32),
        "g_h_core_mlp": torch.zeros(12, num_passes, dtype=torch.float32),
        "g_h_post_att": torch.zeros(6, dtype=torch.float32),
        "g_h_post_mlp": torch.zeros(6, dtype=torch.float32),
        "g_h_final": torch.zeros((), dtype=torch.float32),
        "theta_lambda": torch.log(lams / (1.0 - lams)),
    }
    torch.save(
        {
            "mode": "attnres_2d_minimal",
            "loop_num_passes": num_passes,
            "core_att_only": True,
            "fixed_lambda": True,
            "trainable_added_params": 12 * num_passes,
            "attnres_2d_state": st,
        },
        out_path,
    )
    return out_path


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="loop2d_bench")
    ap.add_argument("--num-passes", "--loop-passes", dest="num_passes", type=int, required=True)
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--minimal-plugin", action="store_true", help="Use <485-line loop2d.vllm_plugin_minimal")
    ap.add_argument("--ultramini-smoke", action="store_true", help="Synthesize 12*P-scalar Core-Only 1xD extra.pt")
    ap.add_argument("--zero-gate-smoke", action="store_true", help="Synthesize 0-gate extra.pt for exact parity check")
    ap.add_argument("--extra-path", "--extra", dest="extra_path", type=Path, default=None)
    ap.add_argument("--prefill-passes", type=int, default=1)
    ap.add_argument("--decode-lens", type=str, default="2048,4096")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out-json", "--out", dest="out_json", type=Path, required=True)
    args = ap.parse_args()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"l2d_vmin_{args.tag}_"))
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["TMPDIR"] = "/tmp"
    os.environ["LOOP2D_PREFILL_PASSES"] = str(args.prefill_passes)

    if args.stock:
        os.environ["LOOP2D_DISABLE"] = "1"
        os.environ.pop("LOOP2D_EXTRA_PATH", None)
    else:
        os.environ.pop("LOOP2D_DISABLE", None)
        if args.zero_gate_smoke:
            ep = _make_ultramini_extra(work_dir / "zero_min.pt", args.num_passes, zero_gates=True)
            os.environ["LOOP2D_EXTRA_PATH"] = str(ep)
        elif args.ultramini_smoke:
            ep = _make_ultramini_extra(work_dir / "ultramini.pt", args.num_passes, zero_gates=False)
            os.environ["LOOP2D_EXTRA_PATH"] = str(ep)
        elif args.extra_path is not None:
            os.environ["LOOP2D_EXTRA_PATH"] = str(args.extra_path.resolve())
        _install_sitecustomize(work_dir, use_minimal_plugin=args.minimal_plugin)

    import vllm
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=False, local_files_only=True)
    prompt_ids_list = []
    for pr in MATH_BENCH_PROMPTS:
        msgs = [{"role": "user", "content": pr}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=0.95)
        except Exception:
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids_list.append(tok.encode(txt, add_special_tokens=False))

    # Build a ~2048-token prompt for clean prefill TTFT measurement
    long_prompt_ids = (prompt_ids_list[0] * ((2048 // len(prompt_ids_list[0])) + 1))[:2048]

    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=1,
        max_model_len=16384,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.85,
        hf_overrides={"text_config": {"loop_num_passes": int(args.num_passes), "loop_share_cache": False}},
        trust_remote_code=False,
    )

    sp_warm = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
    _ = llm.generate([{"prompt_token_ids": prompt_ids_list[0]}], sampling_params=sp_warm, use_tqdm=False)
    _ = llm.generate([{"prompt_token_ids": long_prompt_ids}], sampling_params=SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)

    sp_solve = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=False)
    solve_out = llm.generate([{"prompt_token_ids": prompt_ids_list[2]}], sampling_params=sp_solve, use_tqdm=False)[0]
    solve_ids = list(solve_out.outputs[0].token_ids)

    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    short_ttfts, long_ttfts = [], []
    for i in range(5):
        t0 = time.perf_counter()
        _ = llm.generate([{"prompt_token_ids": prompt_ids_list[i % 3]}], sampling_params=sp_ttft, use_tqdm=False)
        short_ttfts.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        _ = llm.generate([{"prompt_token_ids": long_prompt_ids}], sampling_params=sp_ttft, use_tqdm=False)
        long_ttfts.append(time.perf_counter() - t1)

    med_short_ttft = sorted(short_ttfts)[len(short_ttfts) // 2]
    med_long_ttft = sorted(long_ttfts)[len(long_ttfts) // 2]

    profiles = {}
    for dlen in [int(x) for x in args.decode_lens.split(",") if x.strip()]:
        sp_bench = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=dlen, ignore_eos=True)
        dec_runs, e2e_runs = [], []
        for tr in range(args.trials):
            pids = prompt_ids_list[tr % 3]
            t0 = time.perf_counter()
            res = llm.generate([{"prompt_token_ids": pids}], sampling_params=sp_bench, use_tqdm=False)[0]
            dt = time.perf_counter() - t0
            n_gen = len(res.outputs[0].token_ids)
            e2e_runs.append(round(n_gen / dt, 2))
            dec_runs.append(round(max(1, n_gen - 1) / max(1e-6, dt - med_short_ttft), 2))
        profiles[f"gen_{dlen}"] = {
            "median_decode_tps": sorted(dec_runs)[len(dec_runs) // 2],
            "max_decode_tps": max(dec_runs),
            "median_e2e_tps": sorted(e2e_runs)[len(e2e_runs) // 2],
            "decode_tps_runs": dec_runs,
        }

    out_data = {
        "tag": args.tag,
        "num_passes": args.num_passes,
        "minimal_plugin": bool(args.minimal_plugin),
        "prefill_passes": args.prefill_passes,
        "short_ttft_ms": round(med_short_ttft * 1000.0, 2),
        "prompt2048_ttft_ms": round(med_long_ttft * 1000.0, 2),
        "profiles": profiles,
        "greedy_first64_ids": solve_ids[:64],
    }
    args.out_json.write_text(json.dumps(out_data, indent=2) + "\n")
    print(f"[bench_vllm_minimal] {args.tag}: TTFT_2k={out_data['prompt2048_ttft_ms']}ms | profiles={profiles}", flush=True)


if __name__ == "__main__":
    main()
