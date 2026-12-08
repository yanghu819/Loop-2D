#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from loop2d.native_loop2d import NativeLoop2DConfig, NativeLoop2DForCausalLM, TierConfigs
from loop2d.wavefront_2d import AntiDiagonal2DWavefrontEngine


def build_compact_vocab_lookup(shard_paths: list[Path], top_k: int = 32760) -> np.ndarray:
    counts = np.zeros(262144, dtype=np.int64)
    for sp in shard_paths:
        arr = np.load(sp, mmap_mode="r")
        sample = arr[: min(256, arr.shape[0])].reshape(-1)
        valid = sample[(sample >= 0) & (sample < 262144)]
        counts += np.bincount(valid, minlength=262144)
    top_ids = np.argsort(-counts)[:top_k]
    lut = np.zeros(262144, dtype=np.int32)
    for new_id, old_id in enumerate(top_ids, start=1):
        lut[int(old_id)] = new_id
    return lut


class RemappedSeqDataset:
    def __init__(self, ids_paths: list[Path], doc_paths: list[Path], lut: np.ndarray, seq_len: int = 2048):
        chunks_ids = []
        chunks_doc = []
        for ip, dp in zip(ids_paths, doc_paths):
            if not ip.is_file():
                continue
            raw = np.load(ip, mmap_mode="r")
            n_s, full_l = raw.shape
            n_sub = full_l // seq_len
            if n_sub == 0:
                continue
            take_s = min(2048, n_s)
            chunks_ids.append(raw[:take_s, : n_sub * seq_len].reshape(-1, seq_len))
            if dp.is_file():
                d_raw = np.load(dp, mmap_mode="r")[:take_s, : n_sub * seq_len].reshape(-1, seq_len).copy()
                d_raw[:, 0] = 1
                chunks_doc.append(d_raw)
            else:
                d_z = np.zeros((take_s * n_sub, seq_len), dtype=np.uint8)
                d_z[:, 0] = 1
                chunks_doc.append(d_z)
        self.lut = lut
        self.ids = lut[np.clip(np.concatenate(chunks_ids, axis=0), 0, len(lut) - 1)]
        self.docs = np.concatenate(chunks_doc, axis=0)
        self.n_seqs = self.ids.shape[0]

    def sample_batch(self, batch_size: int, rng: np.random.Generator, device: torch.device) -> tuple[torch.LongTensor, torch.Tensor]:
        idxs = rng.integers(0, self.n_seqs, size=batch_size)
        x = torch.from_numpy(self.ids[idxs].astype(np.int64)).to(device, non_blocking=True)
        d = torch.from_numpy(self.docs[idxs].astype(np.bool_)).to(device, non_blocking=True)
        return x, d


@torch.no_grad()
def evaluate_val_nll(
    raw_model: NativeLoop2DForCausalLM,
    val_ds: RemappedSeqDataset,
    loop_passes: int,
    wire_cut: bool,
    device: torch.device,
    max_batches: int = 24,
    batch_size: int = 8,
) -> float:
    raw_model.eval()
    tot_loss = 0.0
    n_b = 0
    for b_i in range(max_batches):
        s0 = (b_i * batch_size) % max(1, val_ds.n_seqs - batch_size)
        x = torch.from_numpy(val_ds.ids[s0 : s0 + batch_size].astype(np.int64)).to(device)
        d = torch.from_numpy(val_ds.docs[s0 : s0 + batch_size].astype(np.bool_)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = raw_model(x, loop_passes=loop_passes, wire_cut=wire_cut, doc_start_mask=d)["logits"]
            loss = raw_model._ce_loss(logits, x)
        tot_loss += float(loss.item())
        n_b += 1
    return round(tot_loss / max(1, n_b), 4)


def run_tier_variant(
    tier_name: str,
    cfg: NativeLoop2DConfig,
    train_ds: RemappedSeqDataset,
    val_ds: RemappedSeqDataset,
    out_dir: Path,
    steps: int,
    micro_bs: int,
    lr: float,
    rank: int,
    world: int,
    device: torch.device,
) -> dict[str, Any] | None:
    variant = cfg.variant
    torch.manual_seed(2031)
    raw_m = NativeLoop2DForCausalLM(cfg).to(device=device)
    n_params = raw_m.num_parameters()
    if rank == 0:
        print(f"\n=== [Stage-1 {tier_name} DDP 8x B300] Training {variant} ({n_params/1e6:.2f}M params) for {steps} steps ===", flush=True)

    ddp_m = DDP(raw_m, device_ids=[rank], find_unused_parameters=False)
    opt = torch.optim.AdamW(ddp_m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    rng = np.random.default_rng(203100 + rank * 131 + (sum(ord(c) for c in variant) * 17))
    step_rng = np.random.default_rng(991177)

    t0 = time.perf_counter()
    toks_per_step = micro_bs * world * 2048

    for step in range(1, steps + 1):
        if step <= 90:
            cur_lr = lr * (step / 90.0)
        else:
            prog = (step - 90) / max(1, steps - 90)
            cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if raw_m.is_looped_arch and variant != "1d_isoparam" and step > 200 and step_rng.random() < 0.15:
            p_cur = int(step_rng.choice([5, 6]))
        else:
            p_cur = 4

        ddp_m.train()
        opt.zero_grad(set_to_none=True)
        x, d = train_ds.sample_batch(micro_bs, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = ddp_m(x, labels=x, loop_passes=p_cur, doc_start_mask=d)["loss"]
        assert isinstance(loss, torch.Tensor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ddp_m.parameters(), 1.0)
        opt.step()

        if rank == 0 and (step % 150 == 0 or step == steps):
            el = time.perf_counter() - t0
            m_toks = (step * toks_per_step) / 1e6
            print(f"[{tier_name}:{variant} step {step}/{steps}] {m_toks:.1f}M toks | {step*toks_per_step/el/1e6:.2f}M tok/s | loss={loss.item():.4f}", flush=True)

    dist.barrier()
    res: dict[str, Any] | None = None
    if rank == 0:
        train_s = round(time.perf_counter() - t0, 1)
        res = {
            "tier": tier_name,
            "variant": variant,
            "params": n_params,
            "trained_tokens": steps * toks_per_step,
            "train_seconds": train_s,
            "val_nll_by_p": {},
            "wire_cut_val_nll": {},
            "wavefront_triton_b300_bench": {},
        }
        if raw_m.is_looped_arch and variant != "1d_isoparam":
            for p_ev in (1, 2, 3, 4, 6, 8):
                res["val_nll_by_p"][f"P{p_ev}"] = evaluate_val_nll(raw_m, val_ds, p_ev, False, device)
            for p_wc in (2, 4):
                res["wire_cut_val_nll"][f"P{p_wc}_wirecut"] = evaluate_val_nll(raw_m, val_ds, p_wc, True, device)

            m_bf16 = raw_m.to(dtype=torch.bfloat16).eval()
            prompts = [val_ds.ids[i, :64].astype(int).tolist() for i in range(12)]
            for p_wf in (4, 8):
                eng_sh = AntiDiagonal2DWavefrontEngine(
                    m_bf16, loop_passes=p_wf, max_seq_len=512, enable_shadow_branch=True, use_cuda_graph=True, device=device, dtype=torch.bfloat16
                )
                _ = eng_sh.decode_sequential_p(prompts[0], max_new_tokens=32, temperature=0.0)
                _ = eng_sh.decode_anti_diagonal_wavefront(prompts[0], max_new_tokens=32, temperature=0.0)

                seq_toks, seq_s = 0, 0.0
                wf_toks, wf_s, wf_ticks, wf_ap, wf_as, wf_rj = 0, 0.0, 0, 0, 0, 0
                exact_matches = 0
                for pr in prompts:
                    s_out = eng_sh.decode_sequential_p(pr, max_new_tokens=96, temperature=0.0)
                    w_out = eng_sh.decode_anti_diagonal_wavefront(pr, max_new_tokens=96, temperature=0.0)
                    if s_out.tokens == w_out.tokens:
                        exact_matches += 1
                    seq_toks += s_out.num_generated
                    seq_s += s_out.wall_time_s
                    wf_toks += w_out.num_generated
                    wf_s += w_out.wall_time_s
                    wf_ticks += w_out.total_core_ticks
                    wf_ap += w_out.accepted_primary
                    wf_as += w_out.accepted_shadow
                    wf_rj += w_out.rejected_full
                tot_v = max(1, wf_ap + wf_as + wf_rj)
                seq_tps = seq_toks / max(1e-9, seq_s)
                wf_tps = wf_toks / max(1e-9, wf_s)
                res["wavefront_triton_b300_bench"][f"P{p_wf}"] = {
                    "sequential_tps": round(seq_tps, 2),
                    "wavefront_shadow_tps": round(wf_tps, 2),
                    "speedup_x": round(wf_tps / max(1e-9, seq_tps), 3),
                    "primary_accept_pct": round(100.0 * wf_ap / tot_v, 2),
                    "combined_accept_pct": round(100.0 * (wf_ap + wf_as) / tot_v, 2),
                    "ticks_per_token": round(wf_ticks / max(1, wf_toks), 3),
                    "greedy_seq_match_12of12": f"{exact_matches}/{len(prompts)}",
                }
        else:
            res["val_nll_by_p"]["P1"] = evaluate_val_nll(raw_m, val_ds, 1, False, device)

        torch.save(raw_m.state_dict(), out_dir / f"{tier_name}_{variant}.pt")
        (out_dir / f"{tier_name}_{variant}_summary.json").write_text(json.dumps(res, indent=2))
        print(f"[Stage-1] SEALED {tier_name}:{variant} -> {json.dumps(res, indent=2)}", flush=True)

    del ddp_m, raw_m, opt
    torch.cuda.empty_cache()
    dist.barrier()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/dev/shm/loop2d/runs/stage1_monotonic_scaling"))
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world = dist.get_world_size()

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    data_root = Path("/dev/shm/loop2d/data")
    cand_dirs = sorted(Path(p).parent for p in glob.glob(str(data_root / "*/train_ids.npy")) if "grpo" not in p)
    train_ids_p = [d / "train_ids.npy" for d in cand_dirs[:4]]
    train_doc_p = [d / "train_docstarts.npy" for d in cand_dirs[:4]]
    val_dirs = [d for d in cand_dirs if (d / "val_ids.npy").is_file()]
    val_ids_p = [val_dirs[0] / "val_ids.npy"]
    val_doc_p = [val_dirs[0] / "val_docstarts.npy"]

    lut_file = Path("/dev/shm/loop2d/runs/stage0_corpus_125m/vocab32k_lut.npy")
    if not lut_file.is_file():
        lut_file = args.out_dir / "vocab32k_lut.npy"
        if rank == 0:
            np.save(lut_file, build_compact_vocab_lookup(train_ids_p))
        dist.barrier()
    lut = np.load(lut_file)

    train_ds = RemappedSeqDataset(train_ids_p, train_doc_p, lut, seq_len=2048)
    val_ds = RemappedSeqDataset(val_ids_p, val_doc_p, lut, seq_len=2048)

    all_res: dict[str, Any] = {}

    for var in ("loop_2d", "1d_loop"):
        cfg = TierConfigs.tier_125m(vocab_size=32768, variant=var, swa_window=512, deep_supervision=True, adj_kl_weight=0.15)
        r = run_tier_variant("tier125m_v2", cfg, train_ds, val_ds, args.out_dir, steps=1050, micro_bs=12, lr=8e-4, rank=rank, world=world, device=device)
        if rank == 0 and r is not None:
            all_res[f"tier125m_v2_{var}"] = r
            (args.out_dir / "stage1_all_summary.json").write_text(json.dumps(all_res, indent=2))

    for var in ("loop_2d", "1d_loop", "1d_isoparam", "1d_isoflop_deltanet"):
        ds_on = var in ("loop_2d", "1d_loop")
        cfg = TierConfigs.tier_350m(vocab_size=32768, variant=var, swa_window=512, deep_supervision=ds_on, adj_kl_weight=0.15 if ds_on else 0.0)
        m_bs = 6 if var == "1d_isoflop_deltanet" else 10
        st_cnt = 900
        r = run_tier_variant("tier350m", cfg, train_ds, val_ds, args.out_dir, steps=st_cnt, micro_bs=m_bs, lr=6e-4, rank=rank, world=world, device=device)
        if rank == 0 and r is not None:
            all_res[f"tier350m_{var}"] = r
            (args.out_dir / "stage1_all_summary.json").write_text(json.dumps(all_res, indent=2))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
