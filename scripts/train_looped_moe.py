"""Single-Root FSDP2 Trainer for 26.4B Looped MoE (`TML-d24-varloop`) + Unified 2D-AttnRes.

Architecture highlights:
  - Only 2,448 added scalars at P=1 (9.8 KB fp32), 2,520 at P=2 (10.1 KB), 7,104 at P=3 (28.4 KB), +0 B KV cache.
  - 100% standard AdamW optimization (zero custom optimizers, zero extra matrices).
  - Zero-CPU-RAM meta-init -> checkpoint_wrapper inside fully_shard -> single-root FSDP2.
  - Checkpointed ChunkedSoftcapLMHead computes 200k-vocab softcap=30 CE in ~0.8 GB VRAM.
  - Exact sub-readout K-pass Jacobi (K=4, backprop_last=2): passes 1..K-1 stop at layer 18
    (3L/4), skipping Postlude 18..23 and LM head with zero approximation error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from safetensors.torch import load_file, save_file
import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, set_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from loop2d.looped_moe import AttnRes2DLoopedMoE, Inkling2Config, _softcap, get_rba_counters
from loop2d.pool import init_multiscale_lambda_logits
from scripts.train_dense import PackedSFTDataset


def init_dist() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local_rank = 0, 1, 0
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank, torch.device("cuda", local_rank)


def is_main(rank: int) -> bool:
    return rank == 0


def clean_to_wrapped_key(k: str) -> str:
    return f"m.{k}"


def wrapped_to_clean_key(k: str) -> str:
    if k.startswith("m."):
        k = k[2:]
    return k.replace("._checkpoint_wrapped_module.", ".")


class ChunkedSoftcapLMHead(nn.Module):
    """Exact shifted CE with softcap=30.0 in O(chunk_size * V) memory, FSDP2-safe."""

    def __init__(self, lm_head: nn.Linear, softcap: float, chunk_size: int = 1024):
        super().__init__()
        self.weight = lm_head.weight
        self.softcap = softcap
        self.chunk_size = chunk_size

    def forward(
        self,
        h_final: torch.Tensor,
        labels: torch.LongTensor,
        h_teacher: torch.Tensor | None = None,
        kl_alpha: float = 0.0,
        kl_temp: float = 1.5,
        teacher_lm_head: nn.Module | None = None,
    ) -> tuple[torch.Tensor, int]:
        h_flat = h_final[:, :-1, :].reshape(-1, h_final.shape[-1])
        y_flat = labels[:, 1:].reshape(-1)
        valid = y_flat != -100
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return h_flat.sum() * 0.0, 0
        w, sc = self.weight, self.softcap

        if h_teacher is not None and kl_alpha > 0.0:
            ht_flat = h_teacher[:, :-1, :].reshape(-1, h_teacher.shape[-1])
            hs_v, ht_v, y_v = h_flat[valid], ht_flat[valid].detach(), y_flat[valid]
            inv_t = 1.0 / float(kl_temp)
            t_sq = float(kl_temp) * float(kl_temp)
            d_chunk = max(256, self.chunk_size // 2)

            def _ce_kl_chunk(hcs: torch.Tensor, hct: torch.Tensor, yc: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
                with torch.no_grad():
                    raw_lt = teacher_lm_head(hct) if teacher_lm_head is not None else F.linear(hct, weight)
                    lt = _softcap(raw_lt.float(), sc)
                    pt = F.softmax(lt * inv_t, dim=-1)
                ls = _softcap(F.linear(hcs, weight).float(), sc)
                ce = F.cross_entropy(ls, yc, reduction="sum")
                log_ps = F.log_softmax(ls * inv_t, dim=-1)
                kl = F.kl_div(log_ps, pt, reduction="sum") * t_sq
                return (1.0 - kl_alpha) * ce + kl_alpha * kl

            loss_sum = hs_v.new_zeros((), dtype=torch.float32)
            use_ckpt = torch.is_grad_enabled()
            for c0 in range(0, n_valid, d_chunk):
                hcs = hs_v[c0 : c0 + d_chunk]
                hct = ht_v[c0 : c0 + d_chunk]
                yc = y_v[c0 : c0 + d_chunk]
                if use_ckpt:
                    loss_sum = loss_sum + checkpoint(_ce_kl_chunk, hcs, hct, yc, w, use_reentrant=False)
                else:
                    loss_sum = loss_sum + _ce_kl_chunk(hcs, hct, yc, w)
            return loss_sum / float(n_valid), n_valid

        h_v, y_v = h_flat[valid], y_flat[valid]

        def _ce_chunk(hc: torch.Tensor, yc: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            return F.cross_entropy(_softcap(F.linear(hc, weight).float(), sc), yc, reduction="sum")

        loss_sum = h_v.new_zeros((), dtype=torch.float32)
        use_ckpt = torch.is_grad_enabled()
        for c0 in range(0, n_valid, self.chunk_size):
            hc, yc = h_v[c0 : c0 + self.chunk_size], y_v[c0 : c0 + self.chunk_size]
            if use_ckpt:
                loss_sum = loss_sum + checkpoint(_ce_chunk, hc, yc, w, use_reentrant=False)
            else:
                loss_sum = loss_sum + _ce_chunk(hc, yc, w)
        return loss_sum / float(n_valid), n_valid


class TeacherFSDPWrapper(nn.Module):
    def __init__(self, m: AttnRes2DLoopedMoE, jacobi_passes: int = 1):
        super().__init__()
        self.m = m
        self.jacobi_passes = max(1, int(jacobi_passes))

    def forward(
        self,
        input_ids: torch.LongTensor,
        doc_start_mask: torch.Tensor | None,
        active_loop_passes: int,
        return_core_delta: bool,
    ) -> dict[str, torch.Tensor]:
        is_std = self.m.mode == "std"
        return self.m.forward_multipass(
            input_ids,
            passes=1 if is_std else self.jacobi_passes,
            backprop_last=0 if is_std else 1,
            doc_start_mask=doc_start_mask,
            return_hidden=True,
            active_loop_passes=active_loop_passes,
            return_core_delta=return_core_delta,
            force_no_carry=is_std,
        )


class LoopedMoEFSDPWrapper(nn.Module):
    def __init__(self, m: AttnRes2DLoopedMoE, chunk_size: int = 1024):
        super().__init__()
        self.m = m
        self.m.lm_head = ChunkedSoftcapLMHead(m.lm_head, m.cfg.final_logit_softcapping, chunk_size=chunk_size)

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor,
        doc_start_mask: torch.Tensor | None,
        passes: int = 4,
        backprop_last: int = 2,
        active_loop_passes: int | None = None,
        distill_teacher_passes: int = 0,
        distill_kl_alpha: float = 0.5,
        distill_kl_temp: float = 1.5,
        distill_hid_beta: float = 0.5,
        teacher_model: TeacherFSDPWrapper | None = None,
    ) -> tuple[torch.Tensor, int]:
        if distill_teacher_passes > 0 and torch.is_grad_enabled():
            t_lm_head = teacher_model.m.lm_head if teacher_model is not None else None
            need_cd = distill_hid_beta > 0.0
            with torch.no_grad():
                if teacher_model is not None:
                    t_out = teacher_model(input_ids, doc_start_mask, distill_teacher_passes, need_cd)
                else:
                    t_out = self.m.forward_multipass(
                        input_ids,
                        passes=1,
                        backprop_last=0,
                        doc_start_mask=doc_start_mask,
                        return_hidden=True,
                        active_loop_passes=distill_teacher_passes,
                        return_core_delta=need_cd,
                        force_no_carry=True,
                    )
                h_teach = t_out["hidden"].detach()
                u_teach = t_out["core_delta"].detach() if need_cd else None

            s_out = self.m.forward_multipass(
                input_ids,
                passes=passes,
                backprop_last=backprop_last,
                doc_start_mask=doc_start_mask,
                return_hidden=True,
                active_loop_passes=active_loop_passes,
                return_core_delta=need_cd,
            )
            tok_loss, n_valid = self.m.lm_head(
                s_out["hidden"],
                labels,
                h_teacher=h_teach,
                kl_alpha=distill_kl_alpha,
                kl_temp=distill_kl_temp,
                teacher_lm_head=t_lm_head,
            )
            if need_cd and n_valid > 0 and u_teach is not None and "core_delta" in s_out:
                valid = (labels[:, 1:] != -100).reshape(-1)
                d = h_teach.shape[-1]
                us_v = F.normalize(s_out["core_delta"][:, :-1, :].reshape(-1, d)[valid].float(), p=2, dim=-1, eps=1e-6)
                ut_v = F.normalize(u_teach[:, :-1, :].reshape(-1, d)[valid].float(), p=2, dim=-1, eps=1e-6)
                hid_loss = (1.0 - (us_v * ut_v).sum(dim=-1)).mean()
                tok_loss = tok_loss + float(distill_hid_beta) * hid_loss
            return tok_loss, n_valid

        h = self.m.forward_multipass(
            input_ids, passes=passes, backprop_last=backprop_last,
            doc_start_mask=doc_start_mask, return_hidden=True,
            active_loop_passes=active_loop_passes,
        )["hidden"]
        return self.m.lm_head(h, labels)


@torch.no_grad()
def evaluate_multipass_fsdp(
    wrap: LoopedMoEFSDPWrapper,
    val_ds: PackedSFTDataset,
    k_list: list[int],
    n_seqs: int,
    rank: int,
    world: int,
    device: torch.device,
    active_loop_passes: int | None = None,
) -> dict[str, float]:
    wrap.eval()
    ks = [1] if not wrap.m.has_carry else k_list
    n_eval = max(world, (min(n_seqs, val_ds.n_seqs) // world) * world)
    per_rank = n_eval // world

    nll_sums = {k: 0.0 for k in ks}
    tok_count = 0
    for j in range(per_rank):
        idx = (rank * per_rank + j) % val_ds.n_seqs
        ids, lbl, doc = val_ds.get_batch([idx], device)
        for k in ks:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_k, n_tok = wrap(ids, lbl, doc, passes=k, backprop_last=1, active_loop_passes=active_loop_passes)
            nll_sums[k] += float(loss_k.item()) * n_tok
            if k == ks[0]:
                tok_count += n_tok

    vec = torch.tensor([nll_sums[k] for k in ks] + [float(tok_count)], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    tot_tok = max(1.0, float(vec[-1].item()))
    res = {f"nll@K{k}": float(vec[i].item() / tot_tok) for i, k in enumerate(ks)}
    res["val_asst_tokens"] = int(tot_tok)
    if wrap.m.has_carry and 4 in ks and 8 in ks:
        res["flatness_K8_minus_K4"] = res["nll@K8"] - res["nll@K4"]
    wrap.train()
    return res


def save_fsdp_bf16_checkpoint(
    out_dir: Path,
    wrap: LoopedMoEFSDPWrapper,
    src_ckpt_dir: Path,
    rank: int,
    step: int,
    tag: str,
    extra_only: bool = False,
    by_pass_states: dict[str, dict[str, torch.Tensor]] | None = None,
) -> None:
    if extra_only:
        if dist.is_initialized():
            dist.barrier()
        if not is_main(rank):
            return
        ckpt_dir = out_dir / f"ckpt_{tag}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        raw_extra = {
            wrapped_to_clean_key(raw_k): p.detach().float().cpu().contiguous()
            for raw_k, p in wrap.named_parameters()
            if wrapped_to_clean_key(raw_k).startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES)
        }
        extra_state = wrap.m.export_extra_state_dict(raw_extra)
        payload_out: dict[str, Any] = {
            "mode": wrap.m.mode,
            "loop_num_passes": wrap.m.loop_passes,
            "core_att_only": wrap.m.core_att_only,
            "keep_ws": wrap.m.keep_ws,
            "fixed_lambda": wrap.m.fixed_lambda,
            "const_lambda": wrap.m.const_lambda,
            "trainable_added_params": wrap.m.count_added_params(),
            "step": step,
            "backbone_frozen": True,
            "attnres_2d_state": extra_state,
        }
        if by_pass_states is not None:
            top_lam = extra_state.get("theta_lambda")
            dedup_bp: dict[str, dict[str, torch.Tensor]] = {}
            for bp_k, bp_d in by_pass_states.items():
                d_copy = dict(bp_d)
                if "theta_lambda" in d_copy:
                    if top_lam is not None and d_copy["theta_lambda"].shape == top_lam.shape and torch.allclose(d_copy["theta_lambda"].float(), top_lam.float(), atol=1e-6):
                        d_copy.pop("theta_lambda")
                    else:
                        d_copy["theta_lambda"] = d_copy["theta_lambda"].to(torch.bfloat16).contiguous()
                dedup_bp[bp_k] = d_copy
            payload_out["by_pass"] = dedup_bp
        torch.save(payload_out, ckpt_dir / "attnres_2d_extra.pt")
        idx_src = src_ckpt_dir / "model.safetensors.index.json"
        if idx_src.exists():
            shutil.copy2(idx_src, ckpt_dir / "model.safetensors.index.json")
            idx_obj = json.loads(idx_src.read_text())
            for sf in sorted(set(idx_obj["weight_map"].values())):
                dst_sf = ckpt_dir / sf
                if not dst_sf.exists():
                    os.symlink((src_ckpt_dir / sf).resolve(), dst_sf)
        for fn in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"]:
            src_f, dst_f = src_ckpt_dir / fn, ckpt_dir / fn
            if src_f.exists() and not dst_f.exists():
                shutil.copy2(src_f, dst_f)
        if (src_ckpt_dir / "tiktoken").exists() and not (ckpt_dir / "tiktoken").exists():
            shutil.copytree(src_ckpt_dir / "tiktoken", ckpt_dir / "tiktoken")
        return

    torch.cuda.empty_cache()
    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    full_sd = get_model_state_dict(wrap, options=opts)
    if is_main(rank):
        ckpt_dir = out_dir / f"ckpt_{tag}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        extra_state: dict[str, torch.Tensor] = {}
        fp32_sub = (
            "e_score_correction_bias", "mlp.gate.weight", "post_attention_convolution",
            "post_mlp_convolution", "sconv.conv1d", "attention_input", "mlp_input",
            "final_input", "message_input", "message_gate_proj", "forget_gate_proj",
        )
        key_pairs = sorted((wrapped_to_clean_key(rk), rk) for rk in list(full_sd.keys()))
        max_bytes = int(4.5 * (1024 ** 3))
        shard_plans: list[list[tuple[str, str]]] = []
        cur_plan: list[tuple[str, str]] = []
        cur_b, tot_b = 0, 0
        for k, rk in key_pairs:
            v = full_sd[rk]
            if k.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                extra_state[k] = full_sd.pop(rk).detach().float().cpu().contiguous()
                continue
            dt_bytes = 4 if any(s in k for s in fp32_sub) else 2
            nb = v.numel() * dt_bytes
            tot_b += nb
            if cur_plan and cur_b + nb > max_bytes:
                shard_plans.append(cur_plan)
                cur_plan, cur_b = [], 0
            cur_plan.append((k, rk))
            cur_b += nb
        if cur_plan:
            shard_plans.append(cur_plan)

        wmap: dict[str, str] = {}
        n_shards = len(shard_plans)
        for idx, plan in enumerate(shard_plans, start=1):
            fn = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            sd: dict[str, torch.Tensor] = {}
            for k, rk in plan:
                v = full_sd.pop(rk)
                sd[k] = (v.detach().float() if any(s in k for s in fp32_sub) else v.detach().to(torch.bfloat16)).cpu().contiguous()
                wmap[k] = fn
            save_file(sd, str(ckpt_dir / fn))
            del sd
        del full_sd
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": tot_b}, "weight_map": wmap}, indent=2)
        )
        top_extra_exported = wrap.m.export_extra_state_dict(extra_state)
        payload_out_full: dict[str, Any] = {
            "mode": wrap.m.mode,
            "loop_num_passes": wrap.m.loop_passes,
            "core_att_only": wrap.m.core_att_only,
            "keep_ws": wrap.m.keep_ws,
            "fixed_lambda": wrap.m.fixed_lambda,
            "const_lambda": wrap.m.const_lambda,
            "trainable_added_params": wrap.m.count_added_params(),
            "step": step,
            "attnres_2d_state": top_extra_exported,
        }
        if by_pass_states is not None:
            top_lam_f = top_extra_exported.get("theta_lambda")
            dedup_bp_f: dict[str, dict[str, torch.Tensor]] = {}
            for bp_k, bp_d in by_pass_states.items():
                d_copy = dict(bp_d)
                if "theta_lambda" in d_copy:
                    if top_lam_f is not None and d_copy["theta_lambda"].shape == top_lam_f.shape and torch.allclose(d_copy["theta_lambda"].float(), top_lam_f.float(), atol=1e-6):
                        d_copy.pop("theta_lambda")
                    else:
                        d_copy["theta_lambda"] = d_copy["theta_lambda"].to(torch.bfloat16).contiguous()
                dedup_bp_f[bp_k] = d_copy
            payload_out_full["by_pass"] = dedup_bp_f
        torch.save(payload_out_full, ckpt_dir / "attnres_2d_extra.pt")
        for fn in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "generation_config.json"]:
            src_f, dst_f = src_ckpt_dir / fn, ckpt_dir / fn
            if src_f.exists() and not dst_f.exists():
                shutil.copy2(src_f, dst_f)
        if (src_ckpt_dir / "tiktoken").exists() and not (ckpt_dir / "tiktoken").exists():
            shutil.copytree(src_ckpt_dir / "tiktoken", ckpt_dir / "tiktoken")
    else:
        del full_sd
    if dist.is_initialized():
        dist.barrier()


def main() -> None:
    p = argparse.ArgumentParser(description="Train 26.4B Looped MoE with 2D-AttnRes via FSDP2")
    p.add_argument("--model", type=Path, required=True, help="BF16 TML-d24-varloop checkpoint dir")
    p.add_argument("--init-extra", type=Path, default=None, help="Optional attnres_2d_extra.pt to warmstart 2D-AttnRes gates")
    p.add_argument("--data-dir", type=Path, required=True, help="Packed SFT dataset dir")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p.add_argument("--mode", choices=list(AttnRes2DLoopedMoE.VALID_MODES), default="attnres_2d")
    p.add_argument("--loop-passes", type=int, default=1, help="Vertical loop passes P (1..5)")
    p.add_argument("--freeze-backbone", action="store_true", help="Freeze 100% of 26.4B stock backbone to train a standalone 2D-AttnRes cartridge")
    p.add_argument("--passes", type=int, default=4, help="Jacobi passes K")
    p.add_argument("--backprop-last", type=int, default=2)
    p.add_argument("--lr-base", type=float, default=5e-6)
    p.add_argument("--lr-attnres-q", type=float, default=0.0)
    p.add_argument("--lr-lambda", type=float, default=3e-4)
    p.add_argument("--lr-scalar", type=float, default=1e-2)
    p.add_argument("--msg0-pool-init", type=float, default=0.35)
    p.add_argument("--freeze-base-steps", type=int, default=10)
    p.add_argument("--total-tokens", type=int, default=26_000_000)
    p.add_argument("--global-seqs-per-step", type=int, default=16)
    p.add_argument("--micro-seqs", type=int, default=1, help="Sequences per microbatch per GPU (use 2 on >=240 GiB B300)")
    p.add_argument("--eval-every", type=int, default=30)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--val-seqs", type=int, default=64)
    p.add_argument("--val-hard-split", type=str, default="")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--teacher-model", type=Path, default=None, help="Optional frozen BF16 teacher checkpoint dir for stationary deep-loop distillation")
    p.add_argument("--teacher-mode", choices=list(AttnRes2DLoopedMoE.VALID_MODES), default="std", help="Teacher architecture mode ('std' or 2D-AttnRes mode for progressive cascade)")
    p.add_argument("--teacher-jacobi-passes", type=int, default=4, help="Jacobi passes K when teacher-mode != 'std'")
    p.add_argument("--distill-teacher-passes", type=int, default=0, help="Online deep-loop teacher passes (e.g. 3 or 4) for loop-to-temporal self-distillation")
    p.add_argument("--distill-kl-alpha", type=float, default=0.5, help="Weight on exact 200k-vocab KL loss vs ground-truth CE")
    p.add_argument("--distill-kl-temp", type=float, default=1.5, help="Temperature for teacher-student KL distillation")
    p.add_argument("--distill-hid-beta", type=float, default=0.0, help="Weight on Core-exit (3L/4) cosine hidden alignment (0.0 = pure token KL+CE)")
    p.add_argument("--lock-postlude-gates", action="store_true", help="Keep Postlude readout gates (g_h_post_*, g_h_final) locked at 0")
    p.add_argument("--lock-prelude-gates", action="store_true", help="Keep Prelude carry gates (g_h_pre_*) locked at 0 and enable Core-Only Jacobi")
    p.add_argument("--core-only-jacobi", action="store_true", help="Run Prelude [0, L/4) ONCE outside K-pass Jacobi loop")
    p.add_argument("--fixed-lambda", action="store_true", help="Use zero-parameter fixed multi-timescale buffer lambda instead of learned theta_lambda")
    p.add_argument("--const-lambda", type=float, default=None, help="Optional constant forgetting rate lambda (e.g. 0.60)")
    p.add_argument("--core-att-only", action="store_true", help="Keep ONLY g_h_core_att in attnres_2d_minimal (12 scalars at P=1, 24 at P=2, 36 at P=3)")
    p.add_argument("--keep-ws", action="store_true", help="Keep Pass-0 g_h_msg0 (48 scalars) in attnres_2d_minimal at P=1 to wake dormant Core MessageGates")
    p.add_argument("--freeze-moe-experts", action="store_true", help="Freeze sparse MoE expert matrices while training all exact-BF16 Attention/Router/MessageGate/Norm/Query/2D-AttnRes weights")
    p.add_argument("--freeze-moe-routers", action="store_true", help="Freeze MoE TopK router weights/biases (.mlp.gate.) and embed/lm_head to prevent coding/tool/STEM expert routing drift")
    p.add_argument("--freeze-global-attn", action="store_true", help="Freeze Global Full-Attention layers' self_attn, {q,k,v}_input_layernorm, and attention_input to preserve 256K-512K multi-needle QK sharpness")
    p.add_argument("--freeze-attnres-global", action="store_true", help="Also freeze mlp_input/final_input AttnRes queries on Global Full-Attention layers")
    p.add_argument("--lock-global-carry", action="store_true", help="Keep Core Global-Attention carry gates (g_h_core_att, g_h_msg_pool[...,:3], g_h_msg0[:,:3]) locked at 0")
    p.add_argument("--lr-gate-router", type=float, default=0.0, help="Optional dedicated LR for Core MessageGates (28.3M) + MoE TopKRouter gates (7.1M)")
    p.add_argument("--elastic-passes", type=str, default="", help="Comma-separated elastic loop depths per step, e.g. '1,2,3' or '1,1,2,3'")
    p.add_argument(
        "--elastic-teacher-passes",
        type=str,
        default="",
        help="Optional comma-separated teacher loop depths per step matching --elastic-passes, e.g. '3,3,3,4,3'",
    )
    p.add_argument("--per-pass-scalars", action="store_true", help="Maintain dedicated <15 KB 2D scalar banks per loop budget P in attnres_2d_extra.pt['by_pass']")
    p.add_argument("--clean-deep-passes", action="store_true", help="For P >= 3 in --per-pass-scalars, lock g_h_msg0=0 and Global {5,11} carry=0")
    p.add_argument("--freeze-prelude-postlude", action="store_true", help="Freeze Prelude [0, loop_start) and Postlude [loop_end, L) self_attn plus all sconv & layernorms while keeping SWA AttnRes queries trainable")
    p.add_argument("--deep-pass-pure-kl", action="store_true", help="Override distill_kl_alpha and zero distill_hid_beta on step_lp >= 3 steps to eliminate deep-loop SFT forgetting")
    p.add_argument("--deep-pass-kl-alpha", type=float, default=0.65, help="Teacher KL weight on step_lp >= 3 when --deep-pass-pure-kl is set")
    p.add_argument("--deep-ws-clamp", type=str, default="0.40,0.22", help="Comma-separated max abs g_h_msg0 clamp for P=3,P=4 under --clean-deep-passes (set '0,0' to hard-zero)")
    p.add_argument("--ws-p1-only", action="store_true", help="Lock g_h_msg0=0 and g_h_msg0_pool=0 for all P >= 2 in --per-pass-scalars so ws_bank activates ONLY at P=1")
    args = p.parse_args()

    rank, world, local_rank, device = init_dist()
    torch.manual_seed(args.seed + rank)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PackedSFTDataset(args.data_dir, "train")
    val_ds = PackedSFTDataset(args.data_dir, "val")
    val_hard_ds = PackedSFTDataset(args.data_dir, args.val_hard_split) if args.val_hard_split else None
    toks_per_step = args.global_seqs_per_step * train_ds.seq_len
    total_steps = max(1, round(args.total_tokens / toks_per_step))
    micro_seqs = max(1, int(args.micro_seqs))
    assert args.global_seqs_per_step % (world * micro_seqs) == 0, (
        f"global_seqs_per_step ({args.global_seqs_per_step}) must be divisible by world*micro_seqs ({world}*{micro_seqs})"
    )
    grad_accum = args.global_seqs_per_step // (world * micro_seqs)

    elastic_list = [int(x) for x in args.elastic_passes.split(",") if x.strip()] if args.elastic_passes.strip() else []
    elastic_teach_list = (
        [int(x) for x in args.elastic_teacher_passes.split(",") if x.strip()]
        if args.elastic_teacher_passes.strip()
        else []
    )
    if elastic_teach_list and elastic_list and len(elastic_teach_list) != len(elastic_list):
        raise ValueError(
            f"--elastic-teacher-passes length ({len(elastic_teach_list)}) must match --elastic-passes length ({len(elastic_list)})"
        )
    max_loop_passes = max(elastic_list) if elastic_list else args.loop_passes
    max_teacher_passes = max(elastic_teach_list) if elastic_teach_list else args.distill_teacher_passes
    if args.freeze_backbone:
        args.lr_base = 0.0
        args.lr_attnres_q = 0.0
    use_core_only = bool(args.core_only_jacobi or args.lock_prelude_gates or args.mode == "attnres_2d_minimal")
    use_fixed_lam = bool(args.fixed_lambda or args.mode == "attnres_2d_minimal")

    if is_main(rank):
        print(
            f"[train_looped_moe] mode={args.mode} P={max_loop_passes} "
            f"core_only={use_core_only} fixed_lam={use_fixed_lam} core_att_only={args.core_att_only} keep_ws={args.keep_ws} "
            f"freeze_backbone={args.freeze_backbone} K={args.passes}(last {args.backprop_last}) "
            f"world={world} grad_accum={grad_accum} total_steps={total_steps}",
            flush=True,
        )
        (args.out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    t_load = time.perf_counter()
    cfg = Inkling2Config.from_json(args.model / "config.json", loop_num_passes=max_loop_passes)
    with torch.device("meta"):
        raw_model = AttnRes2DLoopedMoE(
            cfg, mode=args.mode, msg0_pool_init=args.msg0_pool_init,
            grad_checkpoint=False, attn_backend="flex",
            core_only_jacobi=use_core_only, fixed_lambda=use_fixed_lam,
            const_lambda=args.const_lambda, core_att_only=args.core_att_only, keep_ws=args.keep_ws,
        )
        wrap = LoopedMoEFSDPWrapper(raw_model, chunk_size=1024)

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    extra_params = {
        param for name, param in wrap.named_parameters()
        if wrapped_to_clean_key(name).startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES)
        or (args.freeze_attnres_global and wrapped_to_clean_key(name) == "model.message_input.query")
    }

    rba_fsdp_hold = os.environ.get("RBA_FSDP_HOLD", "1").strip() != "0"
    gpu_mem_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    hold_core_full_step = bool(
        rba_fsdp_hold and ((world >= 16 and gpu_mem_gib >= 130.0) or (world >= 8 and gpu_mem_gib >= 220.0))
    )

    for i in range(len(wrap.m.model.layers)):
        wrap.m.model.layers[i] = checkpoint_wrapper(wrap.m.model.layers[i])
        is_core = wrap.m.loop_start <= i < wrap.m.loop_end
        perm_hold = bool(hold_core_full_step and is_core)
        fully_shard(wrap.m.model.layers[i], mp_policy=mp, reshard_after_forward=(not perm_hold))
        if perm_hold:
            setattr(wrap.m.model.layers[i], "_rba_perm_hold", True)
    fully_shard(wrap.m.model.embed_tokens, mp_policy=mp, reshard_after_forward=True)
    fully_shard(wrap.m.lm_head, mp_policy=mp, reshard_after_forward=True)
    fully_shard(wrap, mp_policy=mp, reshard_after_forward=True, ignored_params=extra_params)
    wrap.to_empty(device=device)

    full_sd: dict[str, torch.Tensor] = {}
    if is_main(rank):
        idx = json.loads((args.model / "model.safetensors.index.json").read_text())
        for sf in sorted(set(idx["weight_map"].values())):
            shard = load_file(str(args.model / sf), device="cpu")
            for ck, t in shard.items():
                full_sd[clean_to_wrapped_key(ck)] = t
        if wrap.m.has_carry:
            init_extra: dict[str, torch.Tensor] = {
                "g_h_pre_att": torch.zeros(wrap.m.loop_start - 1, dtype=torch.float32),
                "g_h_pre_mlp": torch.zeros(wrap.m.loop_start, dtype=torch.float32),
                "g_h_core_att": torch.zeros(wrap.m.core_len, wrap.m.loop_passes, dtype=torch.float32),
                "g_h_core_mlp": torch.zeros(wrap.m.core_len, wrap.m.loop_passes, dtype=torch.float32),
                "g_h_post_att": torch.zeros(wrap.m.post_len, dtype=torch.float32),
                "g_h_post_mlp": torch.zeros(wrap.m.post_len, dtype=torch.float32),
                "g_h_final": torch.zeros((), dtype=torch.float32),
            }
            if wrap.m.has_ws:
                init_extra["g_h_msg0"] = torch.zeros(wrap.m.core_len, 4, dtype=torch.float32)
                init_extra["g_h_msg0_pool"] = torch.full((wrap.m.core_len, 4), float(args.msg0_pool_init), dtype=torch.float32)
            lam_1d = (
                torch.full((cfg.hidden_size,), math.log(args.const_lambda / (1.0 - args.const_lambda)), dtype=torch.float32)
                if args.const_lambda is not None
                else init_multiscale_lambda_logits(cfg.hidden_size, 0.25, 0.95)
            )
            init_extra["theta_lambda"] = lam_1d.unsqueeze(0).repeat(wrap.m.loop_passes, 1) if wrap.m.is_grid else lam_1d
            if wrap.m.loop_passes > 1:
                init_extra["g_h_msg_pool"] = torch.zeros(wrap.m.core_len, wrap.m.loop_passes - 1, 4, dtype=torch.float32)

            if args.init_extra is not None:
                ep = args.init_extra
                if not ep.exists():
                    raise FileNotFoundError(f"--init-extra file not found: {ep}")
            elif (args.model / "attnres_2d_extra.pt").exists():
                ep = args.model / "attnres_2d_extra.pt"
            else:
                ep = None
            if ep is not None:
                extra = torch.load(ep, map_location="cpu", weights_only=False)
                raw_st = extra.get("attnres_2d_state") or {}
                adapted = AttnRes2DLoopedMoE._adapt_extra_state(raw_st, wrap.m)
                init_extra.update(adapted)
                print(f"[train_looped_moe] warmstarted {len(adapted)} extra tensors from {ep}", flush=True)
            else:
                print(f"[train_looped_moe] initializing fresh extra tensors on stock backbone {args.model}", flush=True)

            for ck, t in init_extra.items():
                if getattr(wrap.m, ck, None) is not None:
                    full_sd[clean_to_wrapped_key(ck)] = t

    set_model_state_dict(
        wrap,
        model_state_dict=full_sd,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=True),
    )
    del full_sd
    if args.lock_postlude_gates:
        for raw_name, param in wrap.named_parameters():
            cname = wrapped_to_clean_key(raw_name)
            if cname in ("g_h_post_att", "g_h_post_mlp", "g_h_final"):
                param.data.zero_()
                param.requires_grad_(False)
    if args.lock_prelude_gates:
        for raw_name, param in wrap.named_parameters():
            cname = wrapped_to_clean_key(raw_name)
            if cname in ("g_h_pre_att", "g_h_pre_mlp"):
                param.data.zero_()
                param.requires_grad_(False)
    if args.lock_global_carry and wrap.m.has_carry:
        c_globs = [
            i - wrap.m.loop_start
            for i in range(wrap.m.loop_start, wrap.m.loop_end)
            if not cfg.is_sliding_layer(i)
        ]
        if c_globs:
            for raw_name, param in wrap.named_parameters():
                cname = wrapped_to_clean_key(raw_name)
                if cname == "g_h_core_att":
                    param.data[c_globs] = 0.0
                    param.register_hook(
                        lambda g, idx=c_globs: g.index_fill(0, torch.tensor(idx, device=g.device), 0.0)
                    )
                elif cname == "g_h_msg_pool":
                    param.data[c_globs, :, :3] = 0.0
                    def _mp_hook(g: torch.Tensor, idx: list[int] = c_globs) -> torch.Tensor:
                        out_g = g.clone()
                        out_g[idx, :, :3] = 0.0
                        return out_g
                    param.register_hook(_mp_hook)
                elif cname in ("g_h_msg0", "g_h_msg0_pool"):
                    param.data[c_globs, :3] = 0.0
                    def _m0_hook(g: torch.Tensor, idx: list[int] = c_globs) -> torch.Tensor:
                        out_g = g.clone()
                        out_g[idx, :3] = 0.0
                        return out_g
                    param.register_hook(_m0_hook)
    if dist.is_initialized():
        dist.barrier()
    if is_main(rank):
        print(f"[FSDP2] broadcast 26.4B model across {world} GPUs in {time.perf_counter()-t_load:.1f}s | added_params={wrap.m.count_added_params():,}", flush=True)

    t_wrap: TeacherFSDPWrapper | None = None
    if args.teacher_model is not None and max_teacher_passes > 0:
        t_load_teach = time.perf_counter()
        t_cfg = Inkling2Config.from_json(args.teacher_model / "config.json", loop_num_passes=max_teacher_passes)
        t_fp32_sub = (
            "e_score_correction_bias", "mlp.gate.weight", "post_attention_convolution",
            "post_mlp_convolution", "sconv.conv1d", "attention_input", "mlp_input",
            "final_input", "message_input", "message_gate_proj", "forget_gate_proj",
        )
        with torch.device("meta"):
            t_raw = AttnRes2DLoopedMoE(t_cfg, mode=args.teacher_mode, grad_checkpoint=False, attn_backend="flex")
            t_wrap = TeacherFSDPWrapper(t_raw, jacobi_passes=args.teacher_jacobi_passes)
        t_extra_params = {
            t_p for t_nm, t_p in t_wrap.named_parameters()
            if wrapped_to_clean_key(t_nm).startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES)
        }
        for t_nm, t_p in t_wrap.m.named_parameters():
            is_fp32 = any(s in t_nm for s in t_fp32_sub) or t_nm.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES)
            t_p.data = t_p.data.to(torch.float32 if is_fp32 else torch.bfloat16)
            t_p.requires_grad_(False)
        for t_i in range(len(t_wrap.m.model.layers)):
            fully_shard(t_wrap.m.model.layers[t_i], mp_policy=mp, reshard_after_forward=True)
        fully_shard(t_wrap.m.model.embed_tokens, mp_policy=mp, reshard_after_forward=True)
        # Keep teacher lm_head and tiny 2D-AttnRes extra params unsharded across ranks.
        fully_shard(t_wrap, mp_policy=mp, reshard_after_forward=True, ignored_params={t_wrap.m.lm_head.weight} | t_extra_params)
        t_wrap.to_empty(device=device)
        t_sd: dict[str, torch.Tensor] = {}
        if is_main(rank):
            t_idx = json.loads((args.teacher_model / "model.safetensors.index.json").read_text())
            for t_sf in sorted(set(t_idx["weight_map"].values())):
                t_shard = load_file(str(args.teacher_model / t_sf), device="cpu")
                for t_ck, t_ten in t_shard.items():
                    t_sd[clean_to_wrapped_key(t_ck)] = t_ten if any(s in t_ck for s in t_fp32_sub) else t_ten.to(torch.bfloat16)
            if t_wrap.m.has_carry:
                t_ep = args.teacher_model / "attnres_2d_extra.pt"
                if not t_ep.exists():
                    raise FileNotFoundError(f"2D teacher requires {t_ep}")
                t_init_extra: dict[str, torch.Tensor] = {
                    "g_h_pre_att": torch.zeros(t_wrap.m.loop_start - 1, dtype=torch.float32),
                    "g_h_pre_mlp": torch.zeros(t_wrap.m.loop_start, dtype=torch.float32),
                    "g_h_core_att": torch.zeros(t_wrap.m.core_len, t_wrap.m.loop_passes, dtype=torch.float32),
                    "g_h_core_mlp": torch.zeros(t_wrap.m.core_len, t_wrap.m.loop_passes, dtype=torch.float32),
                    "g_h_post_att": torch.zeros(t_wrap.m.post_len, dtype=torch.float32),
                    "g_h_post_mlp": torch.zeros(t_wrap.m.post_len, dtype=torch.float32),
                    "g_h_final": torch.zeros((), dtype=torch.float32),
                }
                if t_wrap.m.has_ws:
                    t_init_extra["g_h_msg0"] = torch.zeros(t_wrap.m.core_len, 4, dtype=torch.float32)
                    t_init_extra["g_h_msg0_pool"] = torch.full((t_wrap.m.core_len, 4), float(args.msg0_pool_init), dtype=torch.float32)
                t_lam = init_multiscale_lambda_logits(t_cfg.hidden_size, 0.25, 0.95)
                t_init_extra["theta_lambda"] = t_lam.unsqueeze(0).repeat(t_wrap.m.loop_passes, 1) if t_wrap.m.is_grid else t_lam
                if t_wrap.m.loop_passes > 1:
                    t_init_extra["g_h_msg_pool"] = torch.zeros(t_wrap.m.core_len, t_wrap.m.loop_passes - 1, 4, dtype=torch.float32)
                t_ex = torch.load(t_ep, map_location="cpu", weights_only=False)
                t_raw_st = t_ex.get("attnres_2d_state") or {}
                t_init_extra.update(AttnRes2DLoopedMoE._adapt_extra_state(t_raw_st, t_wrap.m))
                for t_ck, t_ten in t_init_extra.items():
                    t_sd[clean_to_wrapped_key(t_ck)] = t_ten.to(torch.float32)
        set_model_state_dict(
            t_wrap,
            model_state_dict=t_sd,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=True),
        )
        del t_sd
        t_wrap.eval()
        if dist.is_initialized():
            dist.barrier()
        if is_main(rank):
            teach_p_desc = f"{args.elastic_teacher_passes}(max={max_teacher_passes})" if elastic_teach_list else str(max_teacher_passes)
            print(
                f"[FSDP2] broadcast frozen 26.4B teacher ({args.teacher_model.name}, mode={args.teacher_mode}, "
                f"P={teach_p_desc}, K={1 if args.teacher_mode == 'std' else args.teacher_jacobi_passes}) "
                f"in {time.perf_counter()-t_load_teach:.1f}s",
                flush=True,
            )

    if args.freeze_backbone:
        for raw_name, param in wrap.named_parameters():
            if not wrapped_to_clean_key(raw_name).startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                param.requires_grad_(False)
    elif args.freeze_moe_experts or args.freeze_moe_routers or args.freeze_global_attn:
        global_lids = {i for i in range(cfg.num_hidden_layers) if not cfg.is_sliding_layer(i)}
        global_attn_subs = [
            ".self_attn.",
            ".attn_sconv.",
            ".post_attention_convolution.",
            ".q_input_layernorm.",
            ".k_input_layernorm.",
            ".v_input_layernorm.",
            ".attention_input.",
        ]
        if max_loop_passes >= 2:
            global_attn_subs.extend([".q_message_gate.", ".k_message_gate.", ".v_message_gate."])
        for raw_name, param in wrap.named_parameters():
            cname = wrapped_to_clean_key(raw_name)
            if args.freeze_moe_experts and ".mlp.experts." in cname:
                param.requires_grad_(False)
            elif args.freeze_moe_routers and (".mlp.gate." in cname or cname.startswith(("model.embed_tokens.", "lm_head."))):
                param.requires_grad_(False)
            elif (args.freeze_attnres_global or args.freeze_prelude_postlude) and cname.startswith(("model.final_input.", "model.norm.")):
                param.requires_grad_(False)
            elif args.freeze_attnres_global and cname == "model.message_input.query":
                c_globs_q = [
                    i - wrap.m.loop_start
                    for i in range(wrap.m.loop_start, wrap.m.loop_end)
                    if not cfg.is_sliding_layer(i)
                ]
                if c_globs_q:
                    param.register_hook(
                        lambda g, idx=c_globs_q: g.index_fill(0, torch.tensor(idx, device=g.device), 0.0)
                    )
            elif args.freeze_prelude_postlude and cname.startswith("model.layers."):
                lid_pp = int(cname.split(".")[2])
                if lid_pp in global_lids:
                    param.requires_grad_(False)
                elif (lid_pp < wrap.m.loop_start or lid_pp >= wrap.m.loop_end) and not any(
                    q_sub in cname for q_sub in (".attention_input.query", ".mlp_input.query")
                ):
                    param.requires_grad_(False)
                elif any(s in cname for s in ("layernorm", "convolution", "sconv", "rel_logits_proj")):
                    param.requires_grad_(False)
            elif args.freeze_global_attn and cname.startswith("model.layers."):
                lid = int(cname.split(".")[2])
                if lid in global_lids and any(s in cname for s in global_attn_subs):
                    param.requires_grad_(False)
                elif args.freeze_attnres_global and lid in global_lids and any(
                    s in cname for s in (".mlp_input.", ".mlp_message_gate.", ".post_attention_layernorm.", ".post_mlp_convolution.", ".message_input.")
                ):
                    param.requires_grad_(False)

    from torch.distributed.tensor import DTensor

    replicated_params: list[nn.Parameter] = []
    base_decay, base_nodecay, gate_router_p, attnres_q_p, base_rep_decay, base_rep_nodecay, attnres_q_rep_p, lambda_p, scalar_p = (
        [], [], [], [], [], [], [], [], []
    )
    attnres_q_sub = ("attention_input.query", "mlp_input.query", "final_input.query", "message_input.query")
    for raw_name, param in wrap.named_parameters():
        if not param.requires_grad:
            continue
        name = wrapped_to_clean_key(raw_name)
        is_rep = not isinstance(param, DTensor)
        if is_rep:
            replicated_params.append(param)
        if name.startswith("g_h_"):
            scalar_p.append(param)
        elif name == "theta_lambda":
            lambda_p.append(param)
        elif args.lr_attnres_q > 0.0 and any(s in name for s in attnres_q_sub):
            if is_rep:
                attnres_q_rep_p.append(param)
            else:
                attnres_q_p.append(param)
        elif args.lr_gate_router > 0.0 and ("_message_gate." in name or ".mlp.gate.weight" in name):
            if is_rep:
                base_rep_decay.append(param)
            else:
                gate_router_p.append(param)
        elif param.ndim >= 2 and "norm" not in name and "embed" not in name:
            if is_rep:
                base_rep_decay.append(param)
            else:
                base_decay.append(param)
        else:
            if is_rep:
                base_rep_nodecay.append(param)
            else:
                base_nodecay.append(param)

    adam_base_groups = []
    if base_decay:
        adam_base_groups.append({"params": base_decay, "lr": args.lr_base, "weight_decay": 0.01, "kind": "base"})
    if base_nodecay:
        adam_base_groups.append({"params": base_nodecay, "lr": args.lr_base, "weight_decay": 0.0, "kind": "base"})
    if gate_router_p:
        adam_base_groups.append({"params": gate_router_p, "lr": args.lr_gate_router, "weight_decay": 0.01, "kind": "gate_router"})
    if attnres_q_p:
        adam_base_groups.append({"params": attnres_q_p, "lr": args.lr_attnres_q, "weight_decay": 0.0, "kind": "attnres_q"})
    adam_base_rep_groups = []
    if base_rep_decay:
        adam_base_rep_groups.append({"params": base_rep_decay, "lr": args.lr_base, "weight_decay": 0.01, "kind": "base"})
    if base_rep_nodecay:
        adam_base_rep_groups.append({"params": base_rep_nodecay, "lr": args.lr_base, "weight_decay": 0.0, "kind": "base"})
    if attnres_q_rep_p:
        adam_base_rep_groups.append({"params": attnres_q_rep_p, "lr": args.lr_attnres_q, "weight_decay": 0.0, "kind": "attnres_q"})
    adam_extra_groups = []
    if lambda_p:
        adam_extra_groups.append({"params": lambda_p, "lr": args.lr_lambda, "weight_decay": 0.0, "kind": "lambda"})
    if scalar_p:
        adam_extra_groups.append({"params": scalar_p, "lr": args.lr_scalar, "weight_decay": 0.0, "kind": "scalar"})

    use_fused_adam = bool(os.environ.get("RBA_FUSED_ADAMW", "1").strip() != "0")
    opt_base = torch.optim.AdamW(adam_base_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused_adam) if adam_base_groups else None
    opt_base_rep = torch.optim.AdamW(adam_base_rep_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused_adam) if adam_base_rep_groups else None
    opt_extra = torch.optim.AdamW(adam_extra_groups, betas=(0.9, 0.95), eps=1e-8, fused=use_fused_adam) if (adam_extra_groups and not args.per_pass_scalars) else None

    rep_named: dict[str, nn.Parameter] = {
        wrapped_to_clean_key(rn): prm
        for rn, prm in wrap.named_parameters()
        if wrapped_to_clean_key(rn).startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES)
    }
    pass_banks: dict[int, dict[str, nn.Parameter]] = {}
    opt_extra_by_p: dict[int, torch.optim.AdamW] = {}

    ws_clamps = [float(x) for x in args.deep_ws_clamp.split(",") if x.strip()] if args.deep_ws_clamp.strip() else [0.0, 0.0]

    def _mask_deep_bank_(bank: dict[str, nn.Parameter], lp_val: int) -> None:
        with torch.no_grad():
            if args.lock_global_carry or args.clean_deep_passes:
                for gk in ("g_h_core_att", "g_h_core_mlp", "g_h_msg_pool", "g_h_msg0", "g_h_msg0_pool"):
                    if gk in bank and bank[gk].shape[0] >= 12:
                        bank[gk][[5, 11]] = 0.0
            if args.ws_p1_only and lp_val >= 2:
                for mk in ("g_h_msg0", "g_h_msg0_pool"):
                    if mk in bank:
                        bank[mk].zero_()
            elif args.clean_deep_passes and lp_val >= 3:
                c_lim = ws_clamps[min(lp_val - 3, len(ws_clamps) - 1)] if ws_clamps else 0.0
                if c_lim <= 0.0:
                    for mk in ("g_h_msg0", "g_h_msg0_pool"):
                        if mk in bank:
                            bank[mk].zero_()
                elif "g_h_msg0" in bank:
                    bank["g_h_msg0"].clamp_(-c_lim, c_lim)

    def _load_bank_into_model_(lp_val: int) -> None:
        if lp_val not in pass_banks:
            return
        with torch.no_grad():
            for bk, bp in pass_banks[lp_val].items():
                rep_named[bk].copy_(bp)

    if args.per_pass_scalars and elastic_list and rep_named:
        for lp_val in sorted(set(elastic_list)):
            b_dict: dict[str, nn.Parameter] = {}
            lam_g, sc_g = [], []
            for bk, src_p in rep_named.items():
                cp = nn.Parameter(src_p.detach().clone(), requires_grad=src_p.requires_grad)
                b_dict[bk] = cp
                if cp.requires_grad:
                    if bk == "theta_lambda":
                        lam_g.append(cp)
                    elif bk.startswith("g_h_"):
                        sc_g.append(cp)
            _mask_deep_bank_(b_dict, lp_val)
            pass_banks[lp_val] = b_dict
            grps_p = []
            if lam_g:
                grps_p.append({"params": lam_g, "lr": args.lr_lambda, "weight_decay": 0.0, "kind": "lambda"})
            if sc_g:
                grps_p.append({"params": sc_g, "lr": args.lr_scalar, "weight_decay": 0.0, "kind": "scalar"})
            if grps_p:
                opt_extra_by_p[lp_val] = torch.optim.AdamW(grps_p, betas=(0.9, 0.95), eps=1e-8, fused=use_fused_adam)

    eval_ks = [1, 2, 3, 4, 8]
    ev0 = evaluate_multipass_fsdp(wrap, val_ds, eval_ks, args.val_seqs, rank, world, device)
    ev0_hard = evaluate_multipass_fsdp(wrap, val_hard_ds, eval_ks, val_hard_ds.n_seqs, rank, world, device) if val_hard_ds is not None else None
    log_path = args.out_dir / "metrics.jsonl"
    if is_main(rank):
        ev0["step"], ev0["tokens"] = 0, 0
        if ev0_hard is not None:
            ev0["val_hard"] = ev0_hard
        print(f"[eval step 0] {json.dumps(ev0)}", flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps({"eval": ev0, "telemetry": wrap.m.collect_telemetry()}) + "\n")

    warmup = max(10, int(0.05 * total_steps))
    decay_start = int(0.80 * total_steps)

    def lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if step < decay_start:
            return 1.0
        prog = (step - decay_start) / max(1, total_steps - decay_start)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    t_run = time.perf_counter()
    wrap.train()
    ev = ev0

    for step in range(total_steps):
        t0 = time.perf_counter()
        step_1 = step + 1
        mult = lr_mult(step)
        freeze_base = args.freeze_backbone or (wrap.m.has_carry and (step < args.freeze_base_steps))
        step_lp = elastic_list[step % len(elastic_list)] if elastic_list else max_loop_passes
        step_tp = elastic_teach_list[step % len(elastic_teach_list)] if elastic_teach_list else args.distill_teacher_passes
        if wrap.m.has_carry:
            if elastic_list:
                if train_ds.seq_len >= 24576:
                    if args.ws_p1_only and step_lp >= 2:
                        eff_k, eff_bp = 3, 1
                    else:
                        eff_k = 5 if step_lp == 1 else (3 if step_lp >= 3 else 4)
                        eff_bp = min(args.backprop_last, 2) if step_lp <= 2 else 1
                else:
                    eff_k = max(args.passes, 6) if step_lp == 1 else (max(2, args.passes - 1) if step_lp >= 3 else args.passes)
                    eff_bp = min(eff_k, max(args.backprop_last, 3) if step_lp == 1 else args.backprop_last)
            else:
                eff_k = args.passes
                eff_bp = (min(args.backprop_last, 2) if step_lp <= 2 else 1) if train_ds.seq_len >= 24576 else args.backprop_last
                eff_bp = min(eff_k, eff_bp)
        else:
            eff_k, eff_bp = 1, 1

        if opt_base is not None:
            for g in opt_base.param_groups:
                blr = (
                    args.lr_attnres_q
                    if g["kind"] == "attnres_q"
                    else (args.lr_gate_router if g["kind"] == "gate_router" else args.lr_base)
                )
                g["lr"] = 0.0 if freeze_base else (blr * mult)
        if opt_base_rep is not None:
            for g in opt_base_rep.param_groups:
                blr_r = args.lr_attnres_q if g["kind"] == "attnres_q" else args.lr_base
                g["lr"] = 0.0 if freeze_base else (blr_r * mult)
        active_opt_extra = opt_extra_by_p.get(step_lp) if pass_banks else opt_extra
        if pass_banks:
            _load_bank_into_model_(step_lp)
        if active_opt_extra is not None:
            for g in active_opt_extra.param_groups:
                blr = args.lr_lambda if g["kind"] == "lambda" else args.lr_scalar
                g["lr"] = blr * mult

        if opt_base is not None:
            opt_base.zero_grad(set_to_none=True)
        if opt_base_rep is not None:
            opt_base_rep.zero_grad(set_to_none=True)
        if active_opt_extra is not None:
            active_opt_extra.zero_grad(set_to_none=True)
        for rp in replicated_params:
            rp.grad = None

        if elastic_list and step > 0:
            torch.cuda.empty_cache()
        local_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        local_valid_sum = 0
        for ga in range(grad_accum):
            base_off = step * args.global_seqs_per_step + ga * (world * micro_seqs) + rank * micro_seqs
            s_indices = [(base_off + m_i) % train_ds.n_seqs for m_i in range(micro_seqs)]
            ids_b, lbl_b, doc_b = train_ds.get_batch(s_indices, device)
            local_valid_sum += int((lbl_b[:, 1:] != -100).sum().item())
            local_batches.append((ids_b, lbl_b, doc_b))

        tok_vec = torch.tensor([local_valid_sum], dtype=torch.int64, device=device)
        if dist.is_initialized():
            dist.all_reduce(tok_vec, op=dist.ReduceOp.SUM)
        global_n_valid = max(1, int(tok_vec.item()))

        step_loss_sum = 0.0
        step_kl_alpha = args.deep_pass_kl_alpha if (args.deep_pass_pure_kl and step_lp >= 3 and t_wrap is not None) else args.distill_kl_alpha
        step_hid_beta = 0.0 if (args.deep_pass_pure_kl and step_lp >= 3 and t_wrap is not None) else args.distill_hid_beta
        for ids, lbl, doc in local_batches:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                loss, n_valid = wrap(
                    ids, lbl, doc,
                    passes=eff_k,
                    backprop_last=eff_bp,
                    active_loop_passes=step_lp,
                    distill_teacher_passes=step_tp,
                    distill_kl_alpha=step_kl_alpha,
                    distill_kl_temp=args.distill_kl_temp,
                    distill_hid_beta=step_hid_beta,
                    teacher_model=t_wrap,
                )
            # Global token-count loss normalization across all ranks & grad_accum microbatches
            # (compensates for FSDP2's 1/world grad average so sparse-assistant 32K long-context
            # sequences and dense-assistant math/coding sequences receive identical per-token weight).
            scale = (float(n_valid) * float(world)) / float(global_n_valid) if n_valid > 0 else 0.0
            (loss * scale).backward()
            step_loss_sum += float(loss.item()) * float(n_valid)

        step_loss = (step_loss_sum * float(world)) / float(global_n_valid)

        if dist.is_initialized():
            for rp in replicated_params:
                if rp.grad is None:
                    rp.grad = torch.zeros_like(rp)
                dist.all_reduce(rp.grad, op=dist.ReduceOp.AVG)

        if pass_banks and step_lp in pass_banks and active_opt_extra is not None:
            cur_bank = pass_banks[step_lp]
            for bk, bp in cur_bank.items():
                if bp.requires_grad and rep_named[bk].grad is not None:
                    bp.grad = rep_named[bk].grad.detach().clone()
            if args.lock_global_carry or args.clean_deep_passes:
                for gk in ("g_h_core_att", "g_h_core_mlp", "g_h_msg_pool", "g_h_msg0", "g_h_msg0_pool"):
                    if gk in cur_bank and cur_bank[gk].grad is not None and cur_bank[gk].grad.shape[0] >= 12:
                        cur_bank[gk].grad[[5, 11]] = 0.0
            if args.ws_p1_only and step_lp >= 2:
                for mk in ("g_h_msg0", "g_h_msg0_pool"):
                    if mk in cur_bank and cur_bank[mk].grad is not None:
                        cur_bank[mk].grad.zero_()
            elif args.clean_deep_passes and step_lp >= 3:
                c_lim_g = ws_clamps[min(step_lp - 3, len(ws_clamps) - 1)] if ws_clamps else 0.0
                if c_lim_g <= 0.0:
                    for mk in ("g_h_msg0", "g_h_msg0_pool"):
                        if mk in cur_bank and cur_bank[mk].grad is not None:
                            cur_bank[mk].grad.zero_()
            eps_ps = [p for g in active_opt_extra.param_groups for p in g["params"] if p.grad is not None]
            if eps_ps:
                torch.nn.utils.clip_grad_norm_(eps_ps, 1.0)
            active_opt_extra.step()
            _mask_deep_bank_(cur_bank, step_lp)
            _load_bank_into_model_(step_lp)
        elif opt_extra is not None:
            eps_ps = [p for g in opt_extra.param_groups for p in g["params"] if p.grad is not None]
            if eps_ps:
                torch.nn.utils.clip_grad_norm_(eps_ps, 1.0)
            opt_extra.step()
        if (opt_base is not None or opt_base_rep is not None) and not freeze_base:
            gn_sq = 0.0
            if opt_base is not None:
                base_ps = [p for g in opt_base.param_groups for p in g["params"] if p.grad is not None]
                if base_ps:
                    gn_dt = float(torch.nn.utils.clip_grad_norm_(base_ps, 1.0).item())
                    gn_sq += gn_dt * gn_dt
                opt_base.step()
            if opt_base_rep is not None:
                rep_ps = [p for g in opt_base_rep.param_groups for p in g["params"] if p.grad is not None]
                if rep_ps:
                    gn_rp = float(torch.nn.utils.clip_grad_norm_(rep_ps, 1.0).item())
                    gn_sq += gn_rp * gn_rp
                opt_base_rep.step()
            gnorm = math.sqrt(gn_sq)
        else:
            if opt_base is not None:
                opt_base.zero_grad(set_to_none=True)
            if opt_base_rep is not None:
                opt_base_rep.zero_grad(set_to_none=True)
            gnorm = 0.0

        dt = time.perf_counter() - t0
        if step_1 % args.log_every == 0 or step_1 == 1 or step_1 == total_steps:
            lt = torch.tensor([step_loss], device=device)
            if dist.is_initialized():
                dist.all_reduce(lt, op=dist.ReduceOp.AVG)
            avg_loss = float(lt.item())
            if is_main(rank):
                mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                tps = toks_per_step / max(1e-6, dt)
                rec = {
                    "step": step_1, "tokens": step_1 * toks_per_step, "loss": round(avg_loss, 5),
                    "freeze_base": freeze_base, "gnorm": round(gnorm, 4), "lr_mult": round(mult, 4),
                    "step_s": round(dt, 2), "tok_per_s": round(tps, 1), "mem_gib": round(mem_gb, 2),
                }
                print(
                    f"step {step_1:4d}/{total_steps} | tok={step_1*toks_per_step/1e6:6.1f}M | loss={avg_loss:.4f} "
                    f"| frz={int(freeze_base)} gn={gnorm:.3f} | {dt:.1f}s ({tps/1e3:.1f}k tok/s) | mem={mem_gb:.1f}GiB",
                    flush=True,
                )
                with log_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

        if step_1 % args.eval_every == 0 or step_1 == total_steps:
            if pass_banks and max_loop_passes in pass_banks:
                _load_bank_into_model_(max_loop_passes)
            ev = evaluate_multipass_fsdp(wrap, val_ds, eval_ks, args.val_seqs, rank, world, device)
            if elastic_list:
                by_lp_ev: dict[str, Any] = {}
                for lp in sorted(set(elastic_list)):
                    if pass_banks and lp in pass_banks:
                        _load_bank_into_model_(lp)
                    by_lp_ev[f"P{lp}"] = evaluate_multipass_fsdp(
                        wrap, val_ds, [1, 2, 4, 8], args.val_seqs, rank, world, device, active_loop_passes=lp
                    )
                ev["by_loop_passes"] = by_lp_ev
                if pass_banks and max_loop_passes in pass_banks:
                    _load_bank_into_model_(max_loop_passes)
            ev_hard = evaluate_multipass_fsdp(wrap, val_hard_ds, eval_ks, val_hard_ds.n_seqs, rank, world, device) if val_hard_ds is not None else None
            if is_main(rank):
                tel = wrap.m.collect_telemetry()
                ev["step"], ev["tokens"] = step_1, step_1 * toks_per_step
                if ev_hard is not None:
                    ev["val_hard"] = ev_hard
                print(f"[eval step {step_1}] {json.dumps(ev)} | tel={json.dumps(tel)}", flush=True)
                with log_path.open("a") as f:
                    f.write(json.dumps({"eval": ev, "telemetry": tel}) + "\n")

        if step_1 % args.save_every == 0 or step_1 == total_steps:
            tag = "final" if step_1 == total_steps else f"step{step_1}"
            by_pass_export = None
            if pass_banks:
                if max_loop_passes in pass_banks:
                    _load_bank_into_model_(max_loop_passes)
                by_pass_export = {
                    str(lp): wrap.m.export_extra_state_dict(
                        {bk: bp.detach().float().cpu().contiguous() for bk, bp in pass_banks[lp].items()}
                    )
                    for lp in sorted(pass_banks)
                }
            save_fsdp_bf16_checkpoint(
                args.out_dir, wrap, args.model, rank, step_1, tag=tag,
                extra_only=args.freeze_backbone, by_pass_states=by_pass_export,
            )
            if is_main(rank):
                print(f"[ckpt] saved ckpt_{tag}", flush=True)

    if is_main(rank):
        summary = {
            "mode": args.mode, "loop_passes": args.loop_passes, "passes": args.passes,
            "total_steps": total_steps, "total_tokens": total_steps * toks_per_step,
            "wall_s": round(time.perf_counter() - t_run, 1),
            "final_eval": ev, "telemetry": wrap.m.collect_telemetry(),
            "rba_counters": get_rba_counters(),
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"=== TRAIN COMPLETE ({summary['wall_s']}s) ===", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
