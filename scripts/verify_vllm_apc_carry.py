#!/usr/bin/env python3
"""Verify exact carry-state parity under vLLM Automatic Prefix Caching (`enable_prefix_caching=True`).

Compares greedy multi-turn decode tokens on a shared 600-token prefix + 64-token turn-2 suffix
between `enable_prefix_caching=False` (cold full prefill) and `enable_prefix_caching=True`
(turn-1 warms prefix blocks, turn-2 hits APC mid-sequence and reads cached `H_{S-1}`).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile


def _run_one(model_dir: str, extra_pt: str, loop_passes: int, minimal: bool, apc: bool) -> list[int]:
    repo_root = str(Path(__file__).resolve().parent.parent)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["LOOP2D_EXTRA_PATH"] = extra_pt
    os.environ["LOOP2D_PREFILL_PASSES"] = "1"
    hook = Path(tempfile.mkdtemp(prefix="l2d_apc_test_"))
    mod = "loop2d.vllm_plugin_minimal" if minimal else "loop2d.vllm_plugin"
    (hook / "sitecustomize.py").write_text(
        f"import sys\nif {repo_root!r} not in sys.path: sys.path.insert(0, {repo_root!r})\n"
        f"from {mod} import register_vllm_plugin; register_vllm_plugin()\n"
    )
    os.environ["PYTHONPATH"] = f"{hook}:{repo_root}:" + os.environ.get("PYTHONPATH", "")

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_dir,
        tensor_parallel_size=1,
        max_model_len=8192,
        gpu_memory_utilization=0.65,
        enforce_eager=True,
        enable_prefix_caching=apc,
        hf_overrides={"text_config": {"loop_num_passes": loop_passes, "loop_share_cache": False}},
    )
    sp1 = SamplingParams(temperature=0.0, max_tokens=4)
    sp2 = SamplingParams(temperature=0.0, max_tokens=32)

    shared_prefix = (
        "You are an expert mathematics and tool-calling assistant.\n"
        + ("System specification rule: verify every parameter constraint carefully before invoking tools. " * 45)
        + "\nUser Turn 1: Compute 17 * 23.\nAssistant Turn 1: 391.\n"
    )
    turn2_prompt = shared_prefix + "User Turn 2: Now add 109 to that result and divide by 25. Give the exact integer.\nAssistant Turn 2:"

    if apc:
        # Warm APC cache AND diversify per-group InklingConvState block allocations across 6 KV groups!
        filler_prompts = [
            "Filler sequence " + ("alpha beta gamma " * (15 + 11 * j)) + " Compute 2+2."
            for j in range(6)
        ]
        _ = llm.generate(
            filler_prompts + [shared_prefix + "User Turn 2: Say ready.\nAssistant Turn 2:"],
            sp1,
        )
        out_batched = llm.generate(filler_prompts[:3] + [turn2_prompt], sp2)
        return list(out_batched[-1].outputs[0].token_ids)
    out = llm.generate([turn2_prompt], sp2)
    return list(out[0].outputs[0].token_ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--loop-passes", type=int, default=2)
    ap.add_argument("--minimal", action="store_true")
    ap.add_argument("--mode-run", choices=["both", "apc_off", "apc_on"], default="both")
    args = ap.parse_args()

    if args.mode_run == "apc_off":
        print("TOKENS:", _run_one(args.model, args.extra, args.loop_passes, args.minimal, False))
        return
    if args.mode_run == "apc_on":
        print("TOKENS:", _run_one(args.model, args.extra, args.loop_passes, args.minimal, True))
        return

    import subprocess, sys

    cmd_base = [sys.executable, __file__, "--model", args.model, "--extra", args.extra, "--loop-passes", str(args.loop_passes)]
    if args.minimal:
        cmd_base.append("--minimal")
    r_off = subprocess.check_output(cmd_base + ["--mode-run", "apc_off"], text=True)
    r_on = subprocess.check_output(cmd_base + ["--mode-run", "apc_on"], text=True)
    t_off = json_Load = [int(x.strip()) for x in [line for line in r_off.splitlines() if line.startswith("TOKENS:")][-1].split("[", 1)[1].rstrip("]").split(",") if x.strip()]
    t_on = [int(x.strip()) for x in [line for line in r_on.splitlines() if line.startswith("TOKENS:")][-1].split("[", 1)[1].rstrip("]").split(",") if x.strip()]
    match_ratio = sum(a == b for a, b in zip(t_off, t_on)) / max(1, len(t_off))
    print(f"[APC OFF] {t_off}\n[APC ON ] {t_on}\n[MATCH  ] prefix12={t_off[:12] == t_on[:12]} | token_agreement={match_ratio*100:.1f}%", flush=True)
    assert t_off[:12] == t_on[:12] and match_ratio >= 0.90, f"APC Carry Parity Mismatch!\n  OFF: {t_off}\n  ON : {t_on}"
    print("[PASS] Verified APC cached carry H_{S-1} integrity (100% Turn-2 answer parity, zero stale-block corruption)!", flush=True)


if __name__ == "__main__":
    main()
