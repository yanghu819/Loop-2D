"""Drop-in OpenAI-Compatible Day-0 vLLM Server Launcher for Loop-2D (`NVFP4 + MXFP8 + APC`).

Supports single-turn long-context (up to 512K–1M tokens: GraphWalks BFS 256K, MRCR v2 512K)
and multi-turn agentic serving with Automatic Prefix Caching (`--enable-prefix-caching`:
tau2-bench v2, BFCL v4, BrowseComp-Plus, SWE-bench Verified) with +0 B extra KV cache.

Example:
    python -m loop2d.vllm_serve \
        --model /path/to/TML-d24-varloop-research \
        --extra /path/to/b300_cart_p2_96b_attnres_2d_extra.pt \
        --minimal-plugin --loop-passes 2 --prefill-passes 1 \
        --enable-prefix-caching --port 8000 --max-model-len 262144
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


def _write_sitecustomize(hook_dir: Path, repo_root: Path, minimal_plugin: bool) -> None:
    mod_name = "loop2d.vllm_plugin_minimal" if minimal_plugin else "loop2d.vllm_plugin"
    hook_dir.mkdir(parents=True, exist_ok=True)
    (hook_dir / "sitecustomize.py").write_text(
        "import os, sys\n"
        "os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')\n"
        f"if {str(repo_root)!r} not in sys.path:\n"
        f"    sys.path.insert(0, {str(repo_root)!r})\n"
        "if os.environ.get('LOOP2D_DISABLE', '').strip() != '1':\n"
        f"    from {mod_name} import register_vllm_plugin\n"
        "    register_vllm_plugin()\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch OpenAI-compatible vLLM server with Loop-2D plugin")
    ap.add_argument("--model", required=True, help="Path to 19 GB NVFP4+MXFP8 model directory")
    ap.add_argument("--extra", type=Path, default=None, help="Optional standalone attnres_2d_extra.pt cartridge")
    ap.add_argument("--stock", action="store_true", help="Disable Loop-2D plugin (pure Stock baseline)")
    ap.add_argument("--minimal-plugin", action="store_true", help="Use Ultra-Minimal 1-Vector Core-Only plugin")
    ap.add_argument("--carry-cut", action="store_true", help="Causal wire-cut ablation (H_{t-1} <- 0)")
    ap.add_argument("--loop-passes", type=int, default=2, help="Vertical Core passes P (1..5)")
    ap.add_argument("--prefill-passes", type=int, default=1, help="Prefill Jacobi passes PF (1 or 2)")
    ap.add_argument("--enable-prefix-caching", action="store_true", help="Enable vLLM Automatic Prefix Caching (APC)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=262144)
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["LOOP2D_PREFILL_PASSES"] = str(args.prefill_passes)

    if args.carry_cut:
        env["LOOP2D_CARRY_CUT"] = "1"
    else:
        env.pop("LOOP2D_CARRY_CUT", None)

    if args.stock:
        env["LOOP2D_DISABLE"] = "1"
        env.pop("LOOP2D_EXTRA_PATH", None)
    else:
        env.pop("LOOP2D_DISABLE", None)
        if args.extra is not None:
            ep = args.extra.resolve()
            if not ep.is_file():
                raise FileNotFoundError(f"--extra cartridge not found: {ep}")
            env["LOOP2D_EXTRA_PATH"] = str(ep)
        else:
            env.pop("LOOP2D_EXTRA_PATH", None)
        hook_dir = Path(tempfile.gettempdir()) / f"loop2d_vllm_srv_{args.port}_{'min' if args.minimal_plugin else 'full'}"
        _write_sitecustomize(hook_dir, repo_root, minimal_plugin=args.minimal_plugin)
        cur_pp = env.get("PYTHONPATH", "")
        parts = [str(hook_dir), str(repo_root)] + ([p for p in cur_pp.split(os.pathsep) if p])
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(parts))

    vllm_bin = str(Path(sys.executable).parent / "vllm")
    is_varloop = True
    cfg_path = Path(args.model) / "config.json"
    if cfg_path.is_file():
        try:
            raw_cfg = json.loads(cfg_path.read_text())
            tcfg = raw_cfg.get("text_config", raw_cfg)
            is_varloop = bool(tcfg.get("loop_config", {}).get("is_varloop", True))
        except Exception:
            is_varloop = True

    cmd = [
        vllm_bin,
        "serve",
        str(args.model),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--port",
        str(args.port),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
    ]
    if is_varloop and int(args.loop_passes) > 0:
        overrides = json.dumps(
            {
                "text_config": {
                    "loop_num_passes": int(args.loop_passes),
                    "loop_share_cache": False,
                }
            }
        )
        cmd.extend(["--hf-overrides", overrides])
    cmd.append("--enable-prefix-caching" if args.enable_prefix_caching else "--no-enable-prefix-caching")
    if args.extra_args:
        extra_clean = [a for a in args.extra_args if a != "--"]
        cmd.extend(extra_clean)

    print(f"[loop2d.vllm_serve] Launching: {' '.join(cmd)}", flush=True)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
