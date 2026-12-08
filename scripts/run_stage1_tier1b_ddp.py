#!/usr/bin/env python3
"""Stage-1 Phase-3 (8x B300 DDP on `a2`): `tier_1b` (`683.6M` params) Monotonic Loop-2D Scaling Law & Triton Wavefront Audit."""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from loop2d.native_loop2d import TierConfigs
from scripts.run_stage1_a2_monotonic_scaling_ddp import RemappedSeqDataset, run_tier_variant


def main() -> None:
    out_dir = Path("/dev/shm/loop2d/runs/stage1_monotonic_scaling")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world = dist.get_world_size()

    data_root = Path("/dev/shm/loop2d/data")
    cand_dirs = sorted(Path(p).parent for p in glob.glob(str(data_root / "*/train_ids.npy")) if "grpo" not in p)
    train_ids_p = [d / "train_ids.npy" for d in cand_dirs[:4]]
    train_doc_p = [d / "train_docstarts.npy" for d in cand_dirs[:4]]
    val_dirs = [d for d in cand_dirs if (d / "val_ids.npy").is_file()]
    val_ids_p = [val_dirs[0] / "val_ids.npy"]
    val_doc_p = [val_dirs[0] / "val_docstarts.npy"]

    lut_file = Path("/dev/shm/loop2d/runs/stage0_corpus_125m/vocab32k_lut.npy")
    lut = np.load(lut_file)
    train_ds = RemappedSeqDataset(train_ids_p, train_doc_p, lut, seq_len=2048)
    val_ds = RemappedSeqDataset(val_ids_p, val_doc_p, lut, seq_len=2048)

    summary_path = out_dir / "stage1_all_summary.json"
    all_res: dict[str, Any] = json.loads(summary_path.read_text()) if (rank == 0 and summary_path.is_file()) else {}

    for var in ("loop_2d", "1d_loop", "1d_isoparam"):
        ds_on = var in ("loop_2d", "1d_loop")
        cfg = TierConfigs.tier_1b(vocab_size=32768, variant=var, swa_window=512, deep_supervision=ds_on, adj_kl_weight=0.15 if ds_on else 0.0)
        r = run_tier_variant("tier1b", cfg, train_ds, val_ds, out_dir, steps=700, micro_bs=6, lr=4.5e-4, rank=rank, world=world, device=device)
        if rank == 0 and r is not None:
            all_res[f"tier1b_{var}"] = r
            summary_path.write_text(json.dumps(all_res, indent=2))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
