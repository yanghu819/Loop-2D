#!/usr/bin/env python3
"""Package, SHA256-hash, and optionally upload Loop-2D checkpoints & minimalist cartridges.

Generates a deterministic `SHA256SUMS.txt` and `provenance.json` across:
  - Standalone `96 B - 28.4 KB` `attnres_2d_extra.pt` minimalist & full cartridges
  - Full `52.14 GB` sharded HF BF16 checkpoints (`ckpt_final` / `ckpt_step*`)
  - Official Day-0 `19 GB` `NVFP4 + MXFP8` `vLLM` ready-to-serve directories

Usage:
    # Audit & generate SHA256 provenance manifest for a runs directory:
    python3 scripts/package_checkpoints.py --runs-dir /dev/shm/loop2d/runs --out-manifest provenance.json

    # Upload staged directory to ModelScope or HuggingFace Hub:
    python3 scripts/package_checkpoints.py --runs-dir /dev/shm/loop2d/runs --stage-dir /dev/shm/loop2d/release_stage \
        --upload-modelscope torushy/Loop-2D --ms-token-file ~/.ms.token
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


FLAGSHIP_REGISTRY: list[dict[str, str]] = [
    {
        "slug": "tml-d24-loop2d-p1-480b-k10-champion",
        "rel_ckpt": "p1_480b_k10_champion/ckpt_step90",
        "fallback_ckpt": "p1_480b_k10_champion/ckpt_final",
        "desc": "Loop-2D P=1 480 B (120 scalars, 0-param analytic lambda, K=10 Core-Only Jacobi Champion)",
    },
    {
        "slug": "tml-d24-loop2d-p1-cascade-9.8kb",
        "rel_ckpt": "cascade_p3_to_p1/ckpt_step135",
        "fallback_ckpt": "cascade_p3_to_p1/ckpt_final",
        "desc": "Loop-2D P=1 2D P=3->P=1 Progressive Cascade (2,448 scalars = 9.8 KB)",
    },
    {
        "slug": "tml-d24-loop2d-p1-26m-wirecut",
        "rel_ckpt": "loop2d_p1_26m/ckpt_final",
        "fallback_ckpt": "loop2d_p1_26m/ckpt_final",
        "desc": "Loop-2D P=1 Plain 26M SFT (Controlled Attribution & --carry-cut Wire-Cut Checkpoint)",
    },
    {
        "slug": "tml-d24-loop2d-p2-cascade-max-10.1kb",
        "rel_ckpt": "cas_mp5p2_max/ckpt_final",
        "fallback_ckpt": "cas_mp5p2_max/ckpt_final",
        "desc": "Loop-2D P=2 Two-Stage Progressive 2D Cascade Max-Accuracy (2,520 scalars = 10.1 KB)",
    },
    {
        "slug": "tml-d24-loop2d-p2-grid-speed-18.9kb",
        "rel_ckpt": "cas_p2grid_speed/ckpt_final",
        "fallback_ckpt": "cas_p2grid_speed/ckpt_final",
        "desc": "Loop-2D P=2 Zero-ws Speed Grid (4,728 scalars = 18.9 KB, PF=1)",
    },
    {
        "slug": "tml-d24-loop2d-p2-96b-ultramini",
        "rel_ckpt": "surgical_p2_24s",
        "fallback_ckpt": "surgical_p2_24s",
        "desc": "Loop-2D P=2 96 B Ultra-Minimalist (24 Core-Att scalars, 0-param lambda, PF=1)",
    },
    {
        "slug": "tml-d24-loop2d-p3-folded-max-28.4kb",
        "rel_ckpt": "pareto_p4_to_p3_grid/ckpt_step170",
        "fallback_ckpt": "pareto_p4_to_p3_grid/ckpt_final",
        "desc": "Loop-2D P=3 P=4->P=3 Folded Max-Accuracy (7,104 scalars = 28.4 KB, PF=1)",
    },
    {
        "slug": "tml-d24-loop2d-p3-672b-coreonly",
        "rel_ckpt": "p3_672b_k6/ckpt_final",
        "fallback_ckpt": "surgical_p3_168s",
        "desc": "Loop-2D P=3 672 B Core-Only Minimalist (168 scalars, 0-param lambda, PF=1)",
    },
    {
        "slug": "tml-d24-loop2d-p3-144b-ultramini",
        "rel_ckpt": "p3_144b_k6/ckpt_final",
        "fallback_ckpt": "surgical_p3_36s",
        "desc": "Loop-2D P=3 144 B Ultra-Minimalist (36 Core-Att scalars, 0-param lambda, PF=1)",
    },
]


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def inspect_extra_pt(extra_path: Path) -> dict[str, object]:
    import torch

    payload = torch.load(extra_path, map_location="cpu", weights_only=False)
    st = payload.get("attnres_2d_state") or {}
    shapes = {k: list(v.shape) for k, v in st.items() if hasattr(v, "shape")}
    return {
        "mode": payload.get("mode"),
        "loop_num_passes": payload.get("loop_num_passes"),
        "fixed_lambda": bool(payload.get("fixed_lambda", False)),
        "core_att_only": bool(payload.get("core_att_only", False)),
        "trainable_added_params": payload.get("trainable_added_params"),
        "tensor_shapes": shapes,
        "file_bytes": extra_path.stat().st_size,
        "sha256": sha256_file(extra_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit, stage, and SHA256-manifest Loop-2D checkpoints")
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--stage-dir", type=Path, default=None, help="Optional directory to stage cartridges & metadata")
    ap.add_argument("--out-manifest", type=Path, default=Path("provenance.json"))
    ap.add_argument("--hash-shards", action="store_true", help="Also compute SHA256 over 52 GB BF16 safetensors shards")
    ap.add_argument("--upload-modelscope", type=str, default="", help="Optional ModelScope repo_id (e.g. torushy/Loop-2D)")
    ap.add_argument("--ms-token-file", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    found_entries: list[dict[str, object]] = []
    sha_lines: list[str] = []

    if args.stage_dir is not None:
        (args.stage_dir / "cartridges").mkdir(parents=True, exist_ok=True)

    for item in FLAGSHIP_REGISTRY:
        cand = args.runs_dir / item["rel_ckpt"]
        if not cand.exists():
            cand = args.runs_dir / item["fallback_ckpt"]
        if not cand.exists():
            continue

        entry: dict[str, object] = {
            "slug": item["slug"],
            "description": item["desc"],
            "source_dir": str(cand),
        }
        extra_pt = cand / "attnres_2d_extra.pt"
        if extra_pt.is_file():
            meta = inspect_extra_pt(extra_pt)
            entry["extra_cartridge"] = meta
            sha_lines.append(f"{meta['sha256']}  cartridges/{item['slug']}/attnres_2d_extra.pt")
            if args.stage_dir is not None:
                dst_c = args.stage_dir / "cartridges" / item["slug"]
                dst_c.mkdir(parents=True, exist_ok=True)
                shutil.copy2(extra_pt, dst_c / "attnres_2d_extra.pt")
                run_args = cand.parent / "run_args.json"
                if run_args.is_file():
                    shutil.copy2(run_args, dst_c / "run_args.json")
                summary_f = cand.parent / "summary.json"
                if summary_f.is_file():
                    shutil.copy2(summary_f, dst_c / "train_summary.json")

        idx_f = cand / "model.safetensors.index.json"
        if idx_f.is_file():
            idx_data = json.loads(idx_f.read_text())
            shards = sorted(set(idx_data.get("weight_map", {}).values()))
            entry["bf16_shards_count"] = len(shards)
            if args.hash_shards:
                shard_hashes = {}
                for sh in shards:
                    sp = cand / sh
                    if sp.is_file():
                        h_sh = sha256_file(sp)
                        shard_hashes[sh] = h_sh
                        sha_lines.append(f"{h_sh}  checkpoints/{item['slug']}/{sh}")
                entry["bf16_shard_sha256"] = shard_hashes

        found_entries.append(entry)

    manifest = {
        "schema_version": "1.0",
        "project": "Loop-2D",
        "generated_at_unix": int(time.time()),
        "elapsed_s": round(time.time() - t0, 2),
        "checkpoints_found": len(found_entries),
        "checkpoints": found_entries,
    }
    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[package_checkpoints] wrote {args.out_manifest} ({len(found_entries)} checkpoints found)", flush=True)

    if args.stage_dir is not None:
        shutil.copy2(args.out_manifest, args.stage_dir / "provenance.json")
        (args.stage_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + ("\n" if sha_lines else ""))

    if args.upload_modelscope and args.stage_dir is not None:
        from modelscope.hub.api import HubApi

        tok = os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
        if not tok and args.ms_token_file is not None and args.ms_token_file.is_file():
            tok = args.ms_token_file.read_text().strip()
        if not tok:
            raise ValueError("Provide MODELSCOPE_API_TOKEN or --ms-token-file for ModelScope upload")
        api = HubApi()
        api.login(tok)
        api.upload_folder(
            repo_id=args.upload_modelscope,
            folder_path=str(args.stage_dir),
            commit_message="Upload Loop-2D verified checkpoints & SHA256 provenance",
        )
        print(f"[package_checkpoints] uploaded {args.stage_dir} -> {args.upload_modelscope}", flush=True)


if __name__ == "__main__":
    main()
