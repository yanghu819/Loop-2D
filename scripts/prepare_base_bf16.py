#!/usr/bin/env python3
"""Materialize a standalone sharded HF BF16 directory from Official 19 GB NVFP4+MXFP8 Inkling/VarLoop.

Official Thinking Machines repositories (`thinkingmachines/TML-d24-varloop-research` and
`thinkingmachines/Inkling-2-Mini`) ship in 19 GB single-safetensors `NVFP4 + MXFP8` format.
This script dequantizes 100% of the text backbone weights (`693` tensors, `52.8 GB` BF16)
on GPU/CPU into standard sharded HuggingFace `model-0000X-of-00011.safetensors` +
`model.safetensors.index.json` + tokenizer/config files expected by `train_looped_moe.py`
and `eval_looped_moe.py`.

Usage:
    python3 scripts/prepare_base_bf16.py \
        --src-nvfp4 /path/to/TML-d24-varloop-research \
        --out-bf16 /path/to/TML-d24-varloop-bf16
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from safetensors.torch import save_file
import torch


def materialize_bf16(src_dir: Path, out_dir: Path, max_shard_bytes: int = 5_000_000_000, device: str = "cuda:0") -> None:
    if (out_dir / "READY").is_file() and (out_dir / "model.safetensors.index.json").is_file():
        print(f"[prepare_base_bf16] Already materialized: {out_dir}", flush=True)
        return

    from transformers import Inkling2LoopForCausalLM
    from loop2d.looped_moe import AttnRes2DLoopedMoE, Inkling2Config

    t0 = time.time()
    use_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    print(f"[prepare_base_bf16] Loading & dequantizing {src_dir} on {use_dev}...", flush=True)
    hf_m = Inkling2LoopForCausalLM.from_pretrained(
        str(src_dir),
        dtype=torch.bfloat16,
        device_map={"": use_dev},
        local_files_only=src_dir.exists(),
    )
    sd = hf_m.state_dict()

    cfg = Inkling2Config.from_json(src_dir / "config.json", loop_num_passes=1)
    with torch.device("meta"):
        ref = AttnRes2DLoopedMoE(cfg, mode="std")
    exp_keys = {k for k in ref.state_dict().keys() if not k.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES)}
    missing = sorted(exp_keys - set(sd.keys()))
    extra = sorted(set(sd.keys()) - exp_keys)
    if missing or extra:
        raise RuntimeError(f"Key mismatch! missing={missing[:10]} extra={extra[:10]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, torch.Tensor]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0

    for k in sorted(sd.keys()):
        tgt_dt = torch.float32 if sd[k].dtype == torch.float32 else torch.bfloat16
        t_cpu = sd[k].detach().to(dtype=tgt_dt, device="cpu").contiguous()
        nbytes = t_cpu.numel() * t_cpu.element_size()
        if cur_shard and (cur_bytes + nbytes > max_shard_bytes):
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[k] = t_cpu
        cur_bytes += nbytes
        total_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)

    del hf_m, sd
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_shards = len(shards)
    weight_map: dict[str, str] = {}
    for idx, sh in enumerate(shards, start=1):
        sf_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        save_file(sh, str(out_dir / sf_name))
        for k in sh:
            weight_map[k] = sf_name
        sh.clear()

    index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n")

    for fn in os.listdir(src_dir):
        if fn.startswith(".") or fn.endswith(".safetensors") or fn in ("model.safetensors.index.json", "hf_quant_config.json", "READY"):
            continue
        s = src_dir / fn
        d = out_dir / fn
        if d.exists() or d.is_symlink():
            if d.is_dir() and not d.is_symlink():
                shutil.rmtree(d)
            else:
                d.unlink()
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)

    # Strip quantization_config if present in config.json so downstream HF tools see clean BF16
    cfg_path = out_dir / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text())
        raw_cfg.pop("quantization_config", None)
        if isinstance(raw_cfg.get("text_config"), dict):
            raw_cfg["text_config"].pop("quantization_config", None)
        cfg_path.write_text(json.dumps(raw_cfg, indent=2) + "\n")

    (out_dir / "READY").write_text("ok\n")
    print(
        f"[prepare_base_bf16] Wrote {len(weight_map)} BF16 tensors ({total_bytes / 1e9:.2f} GB across {n_shards} shards) "
        f"to {out_dir} in {time.time() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Official 19 GB NVFP4 Inkling/VarLoop to sharded HF BF16")
    ap.add_argument("--src-nvfp4", type=Path, required=True, help="Source NVFP4 directory or HF repo ID")
    ap.add_argument("--out-bf16", type=Path, required=True, help="Target sharded BF16 directory")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    materialize_bf16(args.src_nvfp4, args.out_bf16, device=args.device)


if __name__ == "__main__":
    main()
