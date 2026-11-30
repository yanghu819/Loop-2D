#!/usr/bin/env python3
"""Official Day-0 `vLLM` Single-Stream (`B = 1`) Speed & Parity Benchmark on NVIDIA H200.

Benchmarks `Stock Inkling VarLoop` (`P = 1, 2, 3`) and `Loop-2D: Inkling VarLoop + 2D-AttnRes`
(`P = 1, 2, 3`) side-by-side on the exact same Official Day-0 `vLLM` engine
(`NVFP4 + MXFP8` Humming + FlashAttention + fused Triton `sconv`/`attn_res` + `CUDAGraph`)
at `batch_size = 1` (`B = 1`).

Modes:
  - Default / `--extra-path`: Activate `loop2d.vllm_plugin` (`attnres_2d_extra.pt`).
  - `--stock`: Run untouched Official Day-0 `vLLM` (`LOOP2D_DISABLE=1`).
  - `--zero-gate-smoke`: Verify that `loop2d.vllm_plugin` with zero-initialized gates
    produces identical greedy rollout tokens to untouched `Stock` Day-0 `vLLM`.
  - `--pure-1d-smoke` / `--grid-smoke`: Benchmark active `Pure 1×D` or `2D-Grid` extra states.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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


def _make_zero_extra(out_path: Path, num_passes: int = 2, dim: int = 2304) -> Path:
    lams = torch.linspace(0.25, 0.95, dim, dtype=torch.float32)
    st = {
        "g_h_pre_att": torch.zeros(5, dtype=torch.float32),
        "g_h_pre_mlp": torch.zeros(6, dtype=torch.float32),
        "g_h_core_att": torch.zeros(12, num_passes, dtype=torch.float32),
        "g_h_core_mlp": torch.zeros(12, num_passes, dtype=torch.float32),
        "g_h_post_att": torch.zeros(6, dtype=torch.float32),
        "g_h_post_mlp": torch.zeros(6, dtype=torch.float32),
        "g_h_final": torch.zeros((), dtype=torch.float32),
        "g_h_msg0": torch.zeros(12, 4, dtype=torch.float32),
        "g_h_msg0_pool": torch.full((12, 4), 0.35, dtype=torch.float32),
        "theta_lambda": torch.log(lams / (1.0 - lams)),
    }
    if num_passes > 1:
        st["g_h_msg_pool"] = torch.zeros(12, num_passes - 1, 4, dtype=torch.float32)
    torch.save({"mode": "attnres_2d", "loop_num_passes": num_passes, "attnres_2d_state": st}, out_path)
    return out_path


def _make_pure1d_extra(out_path: Path, num_passes: int = 1, dim: int = 2304, gate_val: float = 0.25) -> Path:
    """Create an active (non-zero gate) Pure 1xD `attnres_2d_pure` checkpoint (`has_ws=False`, 1xD H_{t-1} only)."""
    lams = torch.linspace(0.25, 0.95, dim, dtype=torch.float32)
    st = {
        "g_h_pre_att": torch.full((5,), gate_val * 0.2, dtype=torch.float32),
        "g_h_pre_mlp": torch.full((6,), gate_val * 0.2, dtype=torch.float32),
        "g_h_core_att": torch.full((12, num_passes), gate_val, dtype=torch.float32),
        "g_h_core_mlp": torch.full((12, num_passes), gate_val * 0.5, dtype=torch.float32),
        "g_h_post_att": torch.full((6,), 0.01, dtype=torch.float32),
        "g_h_post_mlp": torch.full((6,), 0.01, dtype=torch.float32),
        "g_h_final": torch.tensor(0.01, dtype=torch.float32),
        "theta_lambda": torch.log(lams / (1.0 - lams)),
    }
    if num_passes > 1:
        st["g_h_msg_pool"] = torch.full((12, num_passes - 1, 4), gate_val * 0.4, dtype=torch.float32)
    torch.save({"mode": "attnres_2d_pure", "loop_num_passes": num_passes, "attnres_2d_state": st}, out_path)
    return out_path


def _make_grid_extra(out_path: Path, num_passes: int = 3, dim: int = 2304, gate_val: float = 0.25) -> Path:
    """Create an active multi-track `attnres_2d_grid` checkpoint (`P` pass-aligned tracks, `has_ws=False`)."""
    lams = torch.linspace(0.25, 0.95, dim, dtype=torch.float32)
    lam_logits = torch.log(lams / (1.0 - lams)).unsqueeze(0).repeat(num_passes, 1)
    st = {
        "g_h_pre_att": torch.full((5,), gate_val * 0.2, dtype=torch.float32),
        "g_h_pre_mlp": torch.full((6,), gate_val * 0.2, dtype=torch.float32),
        "g_h_core_att": torch.full((12, num_passes), gate_val, dtype=torch.float32),
        "g_h_core_mlp": torch.full((12, num_passes), gate_val * 0.5, dtype=torch.float32),
        "g_h_post_att": torch.full((6,), 0.01, dtype=torch.float32),
        "g_h_post_mlp": torch.full((6,), 0.01, dtype=torch.float32),
        "g_h_final": torch.tensor(0.01, dtype=torch.float32),
        "theta_lambda": lam_logits,
    }
    if num_passes > 1:
        st["g_h_msg_pool"] = torch.full((12, num_passes - 1, 4), gate_val * 0.4, dtype=torch.float32)
    torch.save({"mode": "attnres_2d_grid", "loop_num_passes": num_passes, "attnres_2d_state": st}, out_path)
    return out_path


def _install_worker_sitecustomize(work_dir: Path) -> None:
    """Ensure spawned vLLM V1 EngineCore subprocesses auto-register `loop2d.vllm_plugin`."""
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    sc = work_dir / "sitecustomize.py"
    sc.write_text(
        "import os, sys\n"
        "os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')\n"
        f"if {_REPO_ROOT!r} not in sys.path:\n"
        f"    sys.path.insert(0, {_REPO_ROOT!r})\n"
        "if os.environ.get('LOOP2D_DISABLE', '').strip() != '1':\n"
        "    from loop2d.vllm_plugin import register_vllm_plugin\n"
        "    register_vllm_plugin()\n"
    )
    cur_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur_pp.split(os.pathsep) if p]
    for p in (str(work_dir), _REPO_ROOT):
        if p not in parts:
            parts.insert(0, p)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Official Day-0 vLLM B=1 TPS on NVIDIA H200")
    ap.add_argument("--model", type=Path, required=True, help="Official NVFP4 checkpoint directory")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--num-passes", type=int, required=True, help="VarLoop core passes P (1, 2, 3)")
    ap.add_argument("--stock", action="store_true", help="Disable 2D-AttnRes plugin (pure Stock vLLM)")
    ap.add_argument("--extra-path", type=Path, default=None, help="Explicit attnres_2d_extra.pt path")
    ap.add_argument("--zero-gate-smoke", action="store_true", help="Create & load zero-gate attnres_2d_extra.pt for parity check")
    ap.add_argument("--pure-1d-smoke", action="store_true", help="Benchmark active Pure 1xD 2D-AttnRes (has_ws=False, 1xD H_{t-1} only)")
    ap.add_argument("--grid-smoke", action="store_true", help="Benchmark active P-track 2D-Grid (attnres_2d_grid, has_ws=False)")
    ap.add_argument("--skip-ws", action="store_true", help="Set LOOP2D_SKIP_WS=1 to drop Pass-0 ws_state on an existing checkpoint")
    ap.add_argument("--spec-dspark", action="store_true", help="Enable DSpark MTP speculative decoding")
    ap.add_argument("--num-spec-tokens", type=int, default=5)
    ap.add_argument("--decode-lens", type=str, default="512,2048,4096")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f"l2d_vllm_{args.tag}_"))

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["TMPDIR"] = "/tmp"
    if args.stock:
        os.environ["LOOP2D_DISABLE"] = "1"
        os.environ.pop("LOOP2D_EXTRA_PATH", None)
        os.environ.pop("LOOP2D_SKIP_WS", None)
    else:
        os.environ.pop("LOOP2D_DISABLE", None)
        if args.skip_ws:
            os.environ["LOOP2D_SKIP_WS"] = "1"
        else:
            os.environ.pop("LOOP2D_SKIP_WS", None)
        if args.zero_gate_smoke:
            zp = _make_zero_extra(work_dir / "zero_extra.pt", num_passes=args.num_passes)
            os.environ["LOOP2D_EXTRA_PATH"] = str(zp)
        elif args.pure_1d_smoke:
            pp = _make_pure1d_extra(work_dir / "pure1d_extra.pt", num_passes=args.num_passes)
            os.environ["LOOP2D_EXTRA_PATH"] = str(pp)
        elif args.grid_smoke:
            gp = _make_grid_extra(work_dir / "grid_extra.pt", num_passes=args.num_passes)
            os.environ["LOOP2D_EXTRA_PATH"] = str(gp)
        elif args.extra_path is not None:
            os.environ["LOOP2D_EXTRA_PATH"] = str(args.extra_path.resolve())
        _install_worker_sitecustomize(work_dir)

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

    hf_overrides = {
        "text_config": {
            "loop_num_passes": int(args.num_passes),
            "loop_share_cache": False,
        }
    }
    spec_cfg = None
    if args.spec_dspark:
        spec_cfg = {"method": "dspark", "num_speculative_tokens": int(args.num_spec_tokens)}

    t_init0 = time.perf_counter()
    llm_kwargs = dict(
        model=str(args.model),
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_mem_util,
        hf_overrides=hf_overrides,
        trust_remote_code=False,
    )
    if spec_cfg is not None:
        llm_kwargs["speculative_config"] = spec_cfg
    llm = LLM(**llm_kwargs)
    init_s = time.perf_counter() - t_init0

    import subprocess
    try:
        dev_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).splitlines()[0].strip()
    except Exception:
        dev_name = "NVIDIA GPU"
    print(f"[bench_vllm] tag={args.tag} gpu={dev_name!r} vllm={vllm.__version__} init={init_s:.1f}s", flush=True)

    # 1. Warmup (triggers Triton JIT + CUDAGraph warm path) + Greedy deterministic rollout sample
    sp_warm = SamplingParams(temperature=0.0, max_tokens=256, ignore_eos=True)
    _ = llm.generate([{"prompt_token_ids": prompt_ids_list[0]}], sampling_params=sp_warm, use_tqdm=False)
    _ = llm.generate([{"prompt_token_ids": prompt_ids_list[1]}], sampling_params=sp_warm, use_tqdm=False)

    sp_solve = SamplingParams(temperature=0.0, max_tokens=1536, ignore_eos=False)
    t_s0 = time.perf_counter()
    solve_out = llm.generate([{"prompt_token_ids": prompt_ids_list[2]}], sampling_params=sp_solve, use_tqdm=False)[0]
    solve_dt = time.perf_counter() - t_s0
    solve_ids = list(solve_out.outputs[0].token_ids)
    solve_txt = tok.decode(solve_ids, skip_special_tokens=False)

    # 2. Pure B = 1 (`batch_size = 1`) decode TPS across target decode lengths
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    ttft_list = []
    for i in range(3):
        pids = prompt_ids_list[i % len(prompt_ids_list)]
        t0 = time.perf_counter()
        _ = llm.generate([{"prompt_token_ids": pids}], sampling_params=sp_ttft, use_tqdm=False)
        ttft_list.append(time.perf_counter() - t0)
    median_ttft_s = sorted(ttft_list)[len(ttft_list) // 2]

    profiles = {}
    for dlen in [int(x) for x in args.decode_lens.split(",") if x.strip()]:
        sp_bench = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=dlen, ignore_eos=True)
        e2e_tps_runs = []
        decode_tps_runs = []
        lat_runs = []
        for tr in range(args.trials):
            pids = prompt_ids_list[tr % len(prompt_ids_list)]
            t0 = time.perf_counter()
            res = llm.generate([{"prompt_token_ids": pids}], sampling_params=sp_bench, use_tqdm=False)[0]
            dt = time.perf_counter() - t0
            n_gen = len(res.outputs[0].token_ids)
            e2e_tps = n_gen / dt
            dec_dt = max(1e-6, dt - median_ttft_s)
            dec_tps = max(1, n_gen - 1) / dec_dt
            e2e_tps_runs.append(round(e2e_tps, 2))
            decode_tps_runs.append(round(dec_tps, 2))
            lat_runs.append(round(dt, 4))
        med_e2e = sorted(e2e_tps_runs)[len(e2e_tps_runs) // 2]
        med_dec = sorted(decode_tps_runs)[len(decode_tps_runs) // 2]
        profiles[f"gen_{dlen}"] = {
            "gen_tokens": dlen,
            "median_e2e_tps": med_e2e,
            "median_decode_tps": med_dec,
            "max_e2e_tps": max(e2e_tps_runs),
            "max_decode_tps": max(decode_tps_runs),
            "e2e_tps_runs": e2e_tps_runs,
            "decode_tps_runs": decode_tps_runs,
            "latency_s_runs": lat_runs,
        }
        print(
            f"[bench_vllm] {args.tag} P={args.num_passes} B=1 gen={dlen}: "
            f"decode_tps={med_dec:.1f} tok/s (e2e={med_e2e:.1f} tok/s) runs={decode_tps_runs}",
            flush=True,
        )

    out_data = {
        "tag": args.tag,
        "gpu": dev_name,
        "vllm_version": vllm.__version__,
        "batch_size": 1,
        "num_passes": args.num_passes,
        "stock": bool(args.stock),
        "zero_gate_smoke": bool(args.zero_gate_smoke),
        "spec_dspark": bool(args.spec_dspark),
        "median_ttft_ms": round(median_ttft_s * 1000.0, 2),
        "profiles": profiles,
        "greedy_sample_first64_ids": solve_ids[:64],
        "greedy_sample_len": len(solve_ids),
        "greedy_sample_tps": round(len(solve_ids) / max(1e-6, solve_dt), 2),
        "greedy_sample_tail": solve_txt[-400:],
    }
    args.out_json.write_text(json.dumps(out_data, indent=2) + "\n")
    print(f"[bench_vllm] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
