"""Native Official Day-0 vLLM Plugin for Inkling VarLoop + Unified 2D-AttnRes.

Integrates Matrix-Free Unified 2D-AttnRes (`attnres_2d` static gate & `attnres_2d_lerp`
convex Lerp) directly into Official Day-0 `vLLM` (`vllm.models.inkling2.nvidia`):
  - Zero extra KV cache allocation (+0 B VRAM): packs `[H_t, ws_blk0, ws_blk1]` into the
    existing unused power-of-2 head-padding channels (`[832:976)`) of `layers[0..5].conv_state`
    managed natively by vLLM V1's `SlidingWindowManager`.
  - Fused Triton `_attn_res_2d_row_kernel` / `_attn_res_2d_kernel` & `_blend_ws_rms_norm_kernel`
    with Hopper Programmatic Dependent Launch (`launch_pdl=True`).
  - 100% `CUDAGraph` (`UNIFORM_BATCH`) compatible for single-stream (`B = 1`) and batched decode,
    with fast GPU-scanned `K = 4` sub-readout Jacobi fixed-point convergence on multi-token prefill.

Usage:
  1. Automatic via `pip install -e .` (`vllm.general_plugins` entry point):
     If the model directory contains `attnres_2d_extra.pt`, `vllm serve <model_dir>` or
     `vllm.LLM(model=<model_dir>)` activates 2D-AttnRes automatically.
  2. Explicit sidecar cartridge override (e.g. 14 KB frozen-backbone cartridge on stock NVFP4):
     `LOOP2D_EXTRA_PATH=/path/to/attnres_2d_extra.pt vllm serve <stock_nvfp4_dir>`
  3. Causal wire-cut ablation (`H_{t-1} <- 0` on identical weights):
     `LOOP2D_CARRY_CUT=1 vllm serve <model_dir>`
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence, cast

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

_PLUGIN_REGISTERED = False
_ACTIVE_STATUS: dict[str, Any] = {}


def active_status() -> dict[str, Any]:
    """Return telemetry/metadata for the active vLLM 2D-AttnRes patch."""
    return dict(_ACTIVE_STATUS)


def _adapt_extra_state_for_passes(st: dict[str, torch.Tensor], target_p: int, is_grid: bool = False) -> dict[str, torch.Tensor]:
    """Adapt `g_h_core_*`, `g_h_msg_pool`, and `theta_lambda` across elastic VarLoop depths (`P = 1..5`)."""
    adapted: dict[str, torch.Tensor] = {}
    for k, v in st.items():
        t = v.detach().float().cpu().contiguous()
        if k == "theta_lambda":
            if is_grid:
                if t.ndim == 1:
                    adapted[k] = t.unsqueeze(0).expand(target_p, -1).contiguous()
                elif t.shape[0] == target_p:
                    adapted[k] = t
                elif t.shape[0] > target_p:
                    adapted[k] = t[:target_p].contiguous()
                else:
                    pad_r = t[-1:].expand(target_p - t.shape[0], -1)
                    adapted[k] = torch.cat([t, pad_r], dim=0).contiguous()
            else:
                adapted[k] = t[-1].contiguous() if t.ndim == 2 else t
        elif k in ("g_h_core_att", "g_h_core_mlp") and t.ndim == 2:
            src_p = t.shape[1]
            if src_p == target_p:
                adapted[k] = t
            elif src_p > target_p:
                adapted[k] = t[:, :target_p].contiguous()
            else:
                pad_cols = t[:, -1:].expand(-1, target_p - src_p)
                adapted[k] = torch.cat([t, pad_cols], dim=1).contiguous()
        elif k == "g_h_msg_pool":
            if target_p <= 1:
                continue
            need_m = target_p - 1
            src_m = t.shape[1]
            if src_m == need_m:
                adapted[k] = t
            elif src_m > need_m:
                adapted[k] = t[:, :need_m, :].contiguous()
            else:
                pad_m = t[:, -1:, :].expand(-1, need_m - src_m, -1)
                adapted[k] = torch.cat([t, pad_m], dim=1).contiguous()
        else:
            adapted[k] = t
    return adapted


def _resolve_extra_path(model_path: str | None) -> Path | None:
    if os.environ.get("LOOP2D_DISABLE", "").strip() == "1":
        return None
    env_p = os.environ.get("LOOP2D_EXTRA_PATH", "").strip()
    if env_p:
        p = Path(env_p)
        if not p.is_file():
            raise FileNotFoundError(f"LOOP2D_EXTRA_PATH does not exist: {p}")
        return p
    if model_path:
        cand = Path(model_path) / "attnres_2d_extra.pt"
        if cand.is_file():
            return cand
    return None


def register_vllm_plugin() -> bool:
    """Idempotent vLLM plugin entry point patching `Inkling2LoopModel` when `attnres_2d_extra.pt` is present."""
    global _PLUGIN_REGISTERED
    if _PLUGIN_REGISTERED:
        return True
    if os.environ.get("LOOP2D_DISABLE", "").strip() == "1":
        return False
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    try:
        from vllm.config import get_current_vllm_config
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.forward_context import get_forward_context
        from vllm.models.inkling2.nvidia import loop as ink_loop
        from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadata
        from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import (
            sm12x_bf16_ll_gemm,
            use_sm12x_bf16_ll_gemm,
        )
        from vllm.models.inkling2.nvidia.ops.loop import pair_rms_norm
        from vllm.models.inkling2.nvidia.ops.norm import rsqrt
        from vllm.models.inkling2.nvidia.sconv import conv_metadata
        from vllm.triton_utils import tl, tldevice, triton
    except Exception:
        return False

    @triton.jit
    def _load_src_2d(Stack, stride_s, Last, Addend, row_off, offs, mask, n, N_STACK, HAS_ADDEND):
        if n < N_STACK:
            x = tl.load(Stack + n * stride_s + row_off + offs, mask, other=0).to(tl.float32)
        else:
            x = tl.load(Last + row_off + offs, mask, other=0).to(tl.float32)
            if HAS_ADDEND:
                x = x + tl.load(Addend + row_off + offs, mask, other=0).to(tl.float32)
        return x

    @triton.jit
    def _mix_2d(Stack, stride_s, Last, Addend, row_off, offs, mask, probs, n_idx, N_STACK, HAS_ADDEND, BLOCK_D):
        acc = tl.zeros((BLOCK_D,), tl.float32)
        for n in tl.static_range(N_STACK + 1):
            x = _load_src_2d(Stack, stride_s, Last, Addend, row_off, offs, mask, n, N_STACK, HAS_ADDEND)
            acc = tl.fma(tl.sum(tl.where(n_idx == n, probs, 0.0)), x, acc)
        return acc

    @triton.jit
    def _attn_res_2d_row_kernel(
        Stack,
        Last,
        Addend,
        HPrev,
        GammaH,
        Queries,
        NormW,
        Out,
        stride_s,
        T,
        eps,
        norm_eps,
        LOG_NV,
        D: tl.constexpr,
        N_STACK: tl.constexpr,
        HAS_ADDEND: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        NORMALIZE: tl.constexpr,
        APPLY_NORM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        qid = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        q_off = qid * D
        row_off = t * D
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        n_idx = tl.arange(0, BLOCK_N)
        q = tl.load(Queries + q_off + cols, mask, other=0)
        src = (Stack, stride_s, Last, Addend, row_off)

        logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        inv_rms = tl.zeros((BLOCK_N,), tl.float32)
        for n in tl.static_range(N_STACK + 1):
            x = _load_src_2d(*src, cols, mask, n, N_STACK, HAS_ADDEND)
            rstd = rsqrt(tl.fma(tl.sum(x * x), 1.0 / D, eps))
            inv_rms = tl.where(n_idx == n, rstd, inv_rms)
            logits = tl.where(n_idx == n, tl.sum(q * x) * rstd, logits)

        m_v = tl.max(logits)
        probs_raw = tldevice.exp(logits - m_v)
        sum_v = tl.sum(probs_raw)
        inv_sum = tl.div_rn(1.0, sum_v)
        probs = probs_raw * inv_rms if NORMALIZE else probs_raw

        acc = tl.zeros((BLOCK_D,), tl.float32)
        for n in tl.static_range(N_STACK + 1):
            p = tl.sum(tl.where(n_idx == n, probs, 0.0))
            x = _load_src_2d(*src, cols, mask, n, N_STACK, HAS_ADDEND)
            acc = tl.fma(p, x, acc)
        acc = acc * inv_sum

        if HAS_CARRY:
            hv = tl.load(HPrev + row_off + cols, mask, other=0).to(tl.float32)
            h_msq = tl.sum(hv * hv) * (1.0 / D)
            valid_h = tl.where(h_msq > 1e-12, 1.0, 0.0)
            h_rstd = rsqrt(h_msq + eps) * valid_h
            logit_h = tl.sum(q * hv) * h_rstd
            ref_v = (m_v + tldevice.log(sum_v)) - LOG_NV
            diff_h = tl.minimum(tl.maximum(logit_h - ref_v, -15.0), 15.0)
            ratio_h = tldevice.exp(diff_h) * valid_h
            gh = tl.load(GammaH + qid).to(tl.float32)
            denom = 1.0 + tl.abs(gh) * ratio_h
            inv_denom = tl.div_rn(1.0, denom)
            alpha_h_rstd = (gh * ratio_h * inv_denom) * h_rstd
            acc = acc * inv_denom + alpha_h_rstd * hv

        out = Out + qid * T * D + row_off
        if APPLY_NORM:
            out_rstd = rsqrt(tl.div_rn(tl.sum(acc * acc), D) + norm_eps)
            w = tl.load(NormW + q_off + cols, mask, other=0).to(tl.float32)
            acc = acc * out_rstd * w
        tl.store(out + cols, acc.to(Out.dtype.element_ty), mask)

    @triton.jit
    def _attn_res_2d_kernel(
        Stack,
        Last,
        Addend,
        HPrev,
        GammaH,
        Queries,
        NormW,
        Out,
        stride_s,
        T,
        eps,
        norm_eps,
        LOG_NV,
        D: tl.constexpr,
        N_STACK: tl.constexpr,
        HAS_ADDEND: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        NORMALIZE: tl.constexpr,
        APPLY_NORM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        qid = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        q_off = qid * D
        row_off = t * D
        n_idx = tl.arange(0, BLOCK_N)
        d_idx = tl.arange(0, BLOCK_D)

        logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        inv_rms = tl.zeros((BLOCK_N,), tl.float32)
        for n in tl.static_range(N_STACK + 1):
            sum_sq = tl.zeros((BLOCK_D,), tl.float32)
            dots = tl.zeros((BLOCK_D,), tl.float32)
            for d0 in tl.range(0, D, BLOCK_D):
                offs = d0 + d_idx
                mask = offs < D
                x = _load_src_2d(Stack, stride_s, Last, Addend, row_off, offs, mask, n, N_STACK, HAS_ADDEND)
                q = tl.load(Queries + q_off + offs, mask, other=0)
                sum_sq = tl.fma(x, x, sum_sq)
                dots = tl.fma(q, x, dots)
            rstd = rsqrt(tl.fma(tl.sum(sum_sq), 1.0 / D, eps))
            inv_rms = tl.where(n_idx == n, rstd, inv_rms)
            logits = tl.where(n_idx == n, tl.sum(dots) * rstd, logits)

        m_v = tl.max(logits)
        probs_raw = tldevice.exp(logits - m_v)
        sum_v = tl.sum(probs_raw)
        inv_sum = tl.div_rn(1.0, sum_v)
        probs = probs_raw * inv_rms if NORMALIZE else probs_raw

        inv_denom = 1.0
        alpha_h_rstd = 0.0
        if HAS_CARRY:
            h_sq = tl.zeros((BLOCK_D,), tl.float32)
            h_dots = tl.zeros((BLOCK_D,), tl.float32)
            for d0 in tl.range(0, D, BLOCK_D):
                offs = d0 + d_idx
                mask = offs < D
                hv = tl.load(HPrev + row_off + offs, mask, other=0).to(tl.float32)
                q = tl.load(Queries + q_off + offs, mask, other=0)
                h_sq = tl.fma(hv, hv, h_sq)
                h_dots = tl.fma(q, hv, h_dots)
            h_msq = tl.sum(h_sq) * (1.0 / D)
            valid_h = tl.where(h_msq > 1e-12, 1.0, 0.0)
            h_rstd = rsqrt(h_msq + eps) * valid_h
            logit_h = tl.sum(h_dots) * h_rstd
            ref_v = (m_v + tldevice.log(sum_v)) - LOG_NV
            diff_h = tl.minimum(tl.maximum(logit_h - ref_v, -15.0), 15.0)
            ratio_h = tldevice.exp(diff_h) * valid_h
            gh = tl.load(GammaH + qid).to(tl.float32)
            denom = 1.0 + tl.abs(gh) * ratio_h
            inv_denom = tl.div_rn(1.0, denom)
            alpha_h_rstd = (gh * ratio_h * inv_denom) * h_rstd

        out_rstd = 1.0
        if APPLY_NORM:
            sum_sq_out = 0.0
            for d0 in tl.range(0, D, BLOCK_D):
                offs = d0 + d_idx
                mask = offs < D
                acc = _mix_2d(Stack, stride_s, Last, Addend, row_off, offs, mask, probs, n_idx, N_STACK, HAS_ADDEND, BLOCK_D) * inv_sum
                if HAS_CARRY:
                    hv = tl.load(HPrev + row_off + offs, mask, other=0).to(tl.float32)
                    acc = acc * inv_denom + alpha_h_rstd * hv
                sum_sq_out += tl.sum(acc * acc)
            out_rstd = rsqrt(tl.div_rn(sum_sq_out, D) + norm_eps)

        out = Out + qid * T * D + row_off
        for d0 in tl.range(0, D, BLOCK_D):
            offs = d0 + d_idx
            mask = offs < D
            acc = _mix_2d(Stack, stride_s, Last, Addend, row_off, offs, mask, probs, n_idx, N_STACK, HAS_ADDEND, BLOCK_D) * inv_sum
            if HAS_CARRY:
                hv = tl.load(HPrev + row_off + offs, mask, other=0).to(tl.float32)
                acc = acc * inv_denom + alpha_h_rstd * hv
            if APPLY_NORM:
                w = tl.load(NormW + q_off + offs, mask, other=0).to(tl.float32)
                acc = acc * out_rstd * w
            tl.store(out + offs, acc.to(Out.dtype.element_ty), mask)

    def attn_res_2d(
        stack: torch.Tensor,
        last: torch.Tensor,
        addend: torch.Tensor | None,
        queries: torch.Tensor,
        norm_weight: torch.Tensor | None,
        norm_eps: float,
        normalize_values: bool = True,
        h_carry: torch.Tensor | None = None,
        gamma_h: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        num_tokens, d = last.shape
        num_stack = stack.shape[0]
        num_q = queries.shape[0]
        has_carry = (h_carry is not None) and (gamma_h is not None)
        apply_norm = norm_weight is not None
        if norm_weight is None:
            norm_weight = queries
        h_arg = h_carry if has_carry else last
        g_arg = gamma_h if has_carry else queries[:, 0]
        out_dtype = last.dtype if apply_norm else torch.float32
        out = torch.empty((num_q, num_tokens, d), dtype=out_dtype, device=last.device)
        args = (
            stack,
            last,
            addend,
            h_arg,
            g_arg,
            queries,
            norm_weight,
            out,
            stack.stride(0),
            num_tokens,
            eps,
            norm_eps,
            float(math.log(num_stack + 1)),
        )
        meta = dict(
            D=d,
            N_STACK=num_stack,
            HAS_ADDEND=addend is not None,
            HAS_CARRY=has_carry,
            NORMALIZE=normalize_values,
            APPLY_NORM=apply_norm,
            BLOCK_N=triton.next_power_of_2(num_stack + 1),
            enable_fp_fusion=False,
            launch_pdl=True,
        )
        grid = (num_q, num_tokens)
        if num_tokens * num_q <= 256:
            _attn_res_2d_row_kernel[grid](*args, **meta, BLOCK_D=triton.next_power_of_2(d), num_warps=8)
        else:
            _attn_res_2d_kernel[grid](*args, **meta, BLOCK_D=1024, num_warps=4)
        return out

    @triton.jit
    def _blend_ws_rms_norm_kernel(
        Dest,
        Message,
        GainForget,
        WsGate,
        ValidOrPosPtr,
        NormW,
        Out,
        stride_dest_s,
        stride_w_s,
        T,
        norm_eps,
        USE_POS_VALID: tl.constexpr,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        s = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        row = s * T + t
        dest = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0)
        message = tl.load(Message + row * D + cols, mask, other=0)
        if USE_POS_VALID:
            v_t = tl.where(tl.load(ValidOrPosPtr + t) > 0, 1.0, 0.0)
        else:
            v_t = tl.load(ValidOrPosPtr + t).to(tl.float32)
        gs = tl.load(WsGate + s).to(tl.float32) * v_t
        gain = tldevice.tanh(tl.load(GainForget + row * (2 * D) + cols, mask, other=0)) * gs
        forget = tldevice.tanh(tl.load(GainForget + row * (2 * D) + D + cols, mask, other=0)) * gs
        x = (1.0 - forget) * dest + gain * message
        rstd = rsqrt(tl.div_rn(tl.sum(x * x), D) + norm_eps)
        y = x * rstd * tl.load(NormW + s * stride_w_s + cols, mask, other=0).to(tl.float32)
        tl.store(Out + row * D + cols, y.to(Out.dtype.element_ty), mask)

    def blend_ws(
        layer: Any,
        streams: slice,
        dest: torch.Tensor,
        message: torch.Tensor,
        ws_gate: torch.Tensor,
        valid_or_pos: torch.Tensor,
        use_pos_valid: bool,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> torch.Tensor:
        pair = pair_rms_norm(dest, message)
        down = layer.controller_down[streams]
        up = layer.controller_gain_forget[streams]
        if use_sm12x_bf16_ll_gemm(pair, down):
            hidden = sm12x_bf16_ll_gemm(pair, down)
            gain_forget = sm12x_bf16_ll_gemm(hidden, up, out_dtype=torch.float32)
        else:
            hidden = torch.bmm(pair, down.transpose(1, 2))
            gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
        num_streams, num_tokens, d = message.shape
        out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
        if num_tokens:
            _blend_ws_rms_norm_kernel[(num_streams, num_tokens)](
                dest,
                message,
                gain_forget,
                ws_gate,
                valid_or_pos,
                norm_weight,
                out,
                dest.stride(0),
                norm_weight.stride(0),
                num_tokens,
                norm_eps,
                USE_POS_VALID=use_pos_valid,
                D=d,
                BLOCK=triton.next_power_of_2(d),
                num_warps=8,
                enable_fp_fusion=False,
                launch_pdl=True,
            )
        return out

    @triton.jit
    def _read_carry_fused_kernel(
        Cache0,
        Cache1,
        Cache2,
        Cache3,
        Cache4,
        Cache5,
        BTPtr,
        SlotPtr,
        PosPtr,
        SeqIdxPtr,
        QStartPtr,
        OutPtr,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        stride_bt,
        max_blocks,
        N,
        stride_out_v,
        stride_out_t,
        USED_END: tl.constexpr,
        CHUNK_PER_HEAD: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        k = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        slot = tl.load(SlotPtr + t)
        pos = tl.load(PosPtr + t)
        req = tl.load(SeqIdxPtr + t)
        qstart = tl.load(QStartPtr + t)
        src = pos - 1
        cached = (slot >= 0) & (src >= 0) & (t - 1 < qstart)
        safe_src = tl.maximum(src, 0)
        lblk = tl.minimum(safe_src // N, max_blocks - 1)
        blk = tl.load(BTPtr + req * stride_bt + lblk, mask=cached, other=0).to(tl.int64)
        c = tl.arange(0, BLOCK)
        mask = c < HALF_D
        head = c // CHUNK_PER_HEAD
        rem = c % CHUNK_PER_HEAD
        col_off = blk * stride_c_blk + (safe_src % N) * stride_c_n + head * stride_c_h + USED_END + rem
        c_ptr = Cache0
        if k == 1:
            c_ptr = Cache1
        elif k == 2:
            c_ptr = Cache2
        elif k == 3:
            c_ptr = Cache3
        elif k == 4:
            c_ptr = Cache4
        elif k == 5:
            c_ptr = Cache5
        val = tl.load(c_ptr + col_off, mask=mask & cached, other=0.0)
        vec_idx = k // 2
        col_out_base = (k % 2) * HALF_D
        tl.store(OutPtr + vec_idx * stride_out_v + t * stride_out_t + col_out_base + c, val, mask=mask)

    @triton.jit
    def _write_carry_fused_kernel(
        InPtr,
        Cache0,
        Cache1,
        Cache2,
        Cache3,
        Cache4,
        Cache5,
        SlotPtr,
        WriteMaskPtr,
        stride_in_v,
        stride_in_t,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        N,
        HAS_WMASK: tl.constexpr,
        USED_END: tl.constexpr,
        CHUNK_PER_HEAD: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        k = tl.program_id(0).to(tl.int64)
        t = tl.program_id(1).to(tl.int64)
        slot = tl.load(SlotPtr + t)
        valid = slot >= 0
        if HAS_WMASK:
            valid = valid & (tl.load(WriteMaskPtr + t) != 0)
        safe_slot = tl.maximum(slot, 0)
        c = tl.arange(0, BLOCK)
        mask = c < HALF_D
        vec_idx = k // 2
        col_in_base = (k % 2) * HALF_D
        val = tl.load(InPtr + vec_idx * stride_in_v + t * stride_in_t + col_in_base + c, mask=mask, other=0.0)
        head = c // CHUNK_PER_HEAD
        rem = c % CHUNK_PER_HEAD
        col_off = (safe_slot // N) * stride_c_blk + (safe_slot % N) * stride_c_n + head * stride_c_h + USED_END + rem
        c_ptr = Cache0
        if k == 1:
            c_ptr = Cache1
        elif k == 2:
            c_ptr = Cache2
        elif k == 3:
            c_ptr = Cache3
        elif k == 4:
            c_ptr = Cache4
        elif k == 5:
            c_ptr = Cache5
        tl.store(c_ptr + col_off, val.to(Cache0.dtype.element_ty), mask=mask & valid)

    @triton.jit
    def _update_and_write_decode_static_kernel(
        CurPtr,
        PrePtr,
        HPrevPtr,
        LamPtr,
        Ws0Ptr,
        Ws1Ptr,
        Cache0,
        Cache1,
        Cache2,
        Cache3,
        Cache4,
        Cache5,
        SlotPtr,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        N,
        eps,
        HAS_WS: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        USED_END: tl.constexpr,
        CHUNK_PER_HEAD: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        slot = tl.load(SlotPtr + t)
        valid = slot >= 0
        safe_slot = tl.maximum(slot, 0)
        c = tl.arange(0, BLOCK_HALF)
        mask = c < HALF_D
        da = c
        db = HALF_D + c

        ua = tl.load(CurPtr + t * D + da, mask, other=0.0).to(tl.float32) - tl.load(
            PrePtr + t * D + da, mask, other=0.0
        ).to(tl.float32)
        ub = tl.load(CurPtr + t * D + db, mask, other=0.0).to(tl.float32) - tl.load(
            PrePtr + t * D + db, mask, other=0.0
        ).to(tl.float32)
        u_rstd = rsqrt(tl.fma(tl.sum(ua * ua) + tl.sum(ub * ub), 1.0 / D, eps))
        ua = ua * u_rstd
        ub = ub * u_rstd

        ha = tl.load(HPrevPtr + t * D + da, mask, other=0.0).to(tl.float32)
        hb = tl.load(HPrevPtr + t * D + db, mask, other=0.0).to(tl.float32)
        lam_a = tl.load(LamPtr + da, mask, other=0.0).to(tl.float32)
        lam_b = tl.load(LamPtr + db, mask, other=0.0).to(tl.float32)
        za = lam_a * ha + ua
        zb = lam_b * hb + ub
        z_rstd = rsqrt(tl.fma(tl.sum(za * za) + tl.sum(zb * zb), 1.0 / D, eps))
        ha_out = (za * z_rstd).to(Cache0.dtype.element_ty)
        hb_out = (zb * z_rstd).to(Cache0.dtype.element_ty)

        head = c // CHUNK_PER_HEAD
        rem = c % CHUNK_PER_HEAD
        col_off = (safe_slot // N) * stride_c_blk + (safe_slot % N) * stride_c_n + head * stride_c_h + USED_END + rem
        wmask = mask & valid
        tl.store(Cache0 + col_off, ha_out, mask=wmask)
        tl.store(Cache1 + col_off, hb_out, mask=wmask)
        if HAS_WS:
            w0a = tl.load(Ws0Ptr + t * D + da, mask, other=0.0).to(Cache0.dtype.element_ty)
            w0b = tl.load(Ws0Ptr + t * D + db, mask, other=0.0).to(Cache0.dtype.element_ty)
            w1a = tl.load(Ws1Ptr + t * D + da, mask, other=0.0).to(Cache0.dtype.element_ty)
            w1b = tl.load(Ws1Ptr + t * D + db, mask, other=0.0).to(Cache0.dtype.element_ty)
            tl.store(Cache2 + col_off, w0a, mask=wmask)
            tl.store(Cache3 + col_off, w0b, mask=wmask)
            tl.store(Cache4 + col_off, w1a, mask=wmask)
            tl.store(Cache5 + col_off, w1b, mask=wmask)

    @triton.jit
    def _update_and_write_decode_lerp_kernel(
        CurPtr,
        PrePtr,
        HPrevPtr,
        WBetaWPtr,
        WBetaBPtr,
        Ws0Ptr,
        Ws1Ptr,
        Cache0,
        Cache1,
        Cache2,
        Cache3,
        Cache4,
        Cache5,
        SlotPtr,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        N,
        eps,
        HAS_WS: tl.constexpr,
        VH: tl.constexpr,
        DV: tl.constexpr,
        D: tl.constexpr,
        HALF_D: tl.constexpr,
        USED_END: tl.constexpr,
        CHUNK_PER_HEAD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        slot = tl.load(SlotPtr + t)
        valid = slot >= 0
        safe_slot = tl.maximum(slot, 0)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D

        u = tl.load(CurPtr + t * D + cols, mask, other=0.0).to(tl.float32) - tl.load(
            PrePtr + t * D + cols, mask, other=0.0
        ).to(tl.float32)
        u_rstd = rsqrt(tl.fma(tl.sum(u * u), 1.0 / D, eps))
        u_hat = u * u_rstd

        vh_of_col = cols // DV
        beta_vec = tl.zeros((BLOCK_D,), tl.float32)
        for h_i in tl.static_range(VH):
            w_row = tl.load(WBetaWPtr + h_i * D + cols, mask, other=0.0).to(tl.float32)
            b_h = tl.load(WBetaBPtr + h_i).to(tl.float32)
            bh_sig = tl.sigmoid(tl.sum(w_row * u_hat) + b_h)
            beta_vec = tl.where(vh_of_col == h_i, bh_sig, beta_vec)

        hp = tl.load(HPrevPtr + t * D + cols, mask, other=0.0).to(tl.float32)
        h_out = ((1.0 - beta_vec) * hp + beta_vec * u_hat).to(Cache0.dtype.element_ty)

        c_half = cols % HALF_D
        head = c_half // CHUNK_PER_HEAD
        rem = c_half % CHUNK_PER_HEAD
        col_off = (safe_slot // N) * stride_c_blk + (safe_slot % N) * stride_c_n + head * stride_c_h + USED_END + rem
        m_lo = (cols < HALF_D) & valid
        m_hi = (cols >= HALF_D) & (cols < D) & valid
        tl.store(Cache0 + col_off, h_out, mask=m_lo)
        tl.store(Cache1 + col_off, h_out, mask=m_hi)
        if HAS_WS:
            w0 = tl.load(Ws0Ptr + t * D + cols, mask, other=0.0).to(Cache0.dtype.element_ty)
            w1 = tl.load(Ws1Ptr + t * D + cols, mask, other=0.0).to(Cache0.dtype.element_ty)
            tl.store(Cache2 + col_off, w0, mask=m_lo)
            tl.store(Cache3 + col_off, w0, mask=m_hi)
            tl.store(Cache4 + col_off, w1, mask=m_lo)
            tl.store(Cache5 + col_off, w1, mask=m_hi)

    @triton.jit
    def _scan_static_carry_kernel(
        HInit,
        UHat,
        Lam,
        HOut,
        HNextShift,
        QueryStartLoc,
        PosPtr,
        num_tokens,
        eps,
        D: tl.constexpr,
        BLOCK_A: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        s = tl.load(QueryStartLoc + r).to(tl.int64)
        e = tl.minimum(tl.load(QueryStartLoc + r + 1).to(tl.int64), num_tokens)
        ln = e - s
        if (ln <= 0) | (s < 0) | (s >= num_tokens):
            return
        da = tl.arange(0, BLOCK_A)
        db = BLOCK_A + tl.arange(0, BLOCK_B)
        ma = da < D
        mb = db < D
        lam_a = tl.load(Lam + da, ma, other=0.0).to(tl.float32)
        lam_b = tl.load(Lam + db, mb, other=0.0).to(tl.float32)
        ha = tl.load(HInit + s * D + da, ma, other=0.0).to(tl.float32)
        hb = tl.load(HInit + s * D + db, mb, other=0.0).to(tl.float32)
        for idx in tl.range(0, ln):
            t = s + idx
            pos_t = tl.load(PosPtr + t)
            if pos_t == 0:
                ha = tl.zeros((BLOCK_A,), tl.float32)
                hb = tl.zeros((BLOCK_B,), tl.float32)
            tl.store(HNextShift + t * D + da, ha.to(HNextShift.dtype.element_ty), ma)
            tl.store(HNextShift + t * D + db, hb.to(HNextShift.dtype.element_ty), mb)
            ua = tl.load(UHat + t * D + da, ma, other=0.0).to(tl.float32)
            ub = tl.load(UHat + t * D + db, mb, other=0.0).to(tl.float32)
            za = lam_a * ha + ua
            zb = lam_b * hb + ub
            rstd = rsqrt(tl.fma(tl.sum(za * za) + tl.sum(zb * zb), 1.0 / D, eps))
            ha = za * rstd
            hb = zb * rstd
            tl.store(HOut + t * D + da, ha.to(HOut.dtype.element_ty), ma)
            tl.store(HOut + t * D + db, hb.to(HOut.dtype.element_ty), mb)

    @triton.jit
    def _scan_lerp_carry_kernel(
        HInit,
        UHat,
        Beta,
        HOut,
        HNextShift,
        QueryStartLoc,
        PosPtr,
        num_tokens,
        VH: tl.constexpr,
        DV: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        vh = tl.program_id(1).to(tl.int64)
        s = tl.load(QueryStartLoc + r).to(tl.int64)
        e = tl.minimum(tl.load(QueryStartLoc + r + 1).to(tl.int64), num_tokens)
        ln = e - s
        if (ln <= 0) | (s < 0) | (s >= num_tokens):
            return
        D = VH * DV
        offs = vh * DV + tl.arange(0, BLOCK_DV)
        mask = tl.arange(0, BLOCK_DV) < DV
        hv = tl.load(HInit + s * D + offs, mask, other=0.0).to(tl.float32)
        for idx in tl.range(0, ln):
            t = s + idx
            pos_t = tl.load(PosPtr + t)
            if pos_t == 0:
                hv = tl.zeros((BLOCK_DV,), tl.float32)
            tl.store(HNextShift + t * D + offs, hv.to(HNextShift.dtype.element_ty), mask)
            uv = tl.load(UHat + t * D + offs, mask, other=0.0).to(tl.float32)
            b = tl.load(Beta + t * VH + vh).to(tl.float32)
            hv = (1.0 - b) * hv + b * uv
            tl.store(HOut + t * D + offs, hv.to(HOut.dtype.element_ty), mask)

    orig_init = ink_loop.Inkling2LoopModel.__init__
    orig_forward = ink_loop.Inkling2LoopModel.forward

    def _init_loop2d_buffers(self: Any, extra_path: Path) -> None:
        global _ACTIVE_STATUS
        payload = torch.load(extra_path, map_location="cpu", weights_only=False)
        raw_st = payload.get("attnres_2d_state") or payload
        mode = str(payload.get("mode", "attnres_2d_lerp" if "w_beta.weight" in raw_st else "attnres_2d"))
        is_grid = mode == "attnres_2d_grid"
        num_passes = int(self.config.num_loop_passes)
        st = _adapt_extra_state_for_passes(raw_st, num_passes, is_grid=is_grid)
        d = int(self.hidden_size)
        core = self.loop_core
        core_len = len(core)
        post_len = len(self.layers) - core.stop
        carry_cut = os.environ.get("LOOP2D_CARRY_CUT", "").strip() == "1"
        skip_ws = os.environ.get("LOOP2D_SKIP_WS", "").strip() == "1"
        has_msg0_keys = ("g_h_msg0" in st) and ("g_h_msg0_pool" in st)
        msg0_nonzero = bool(has_msg0_keys and float(st["g_h_msg0"].abs().max().item()) > 0.0)

        self._loop2d_enabled = not carry_cut
        self._loop2d_mode = mode
        self._loop2d_is_grid = is_grid
        self._loop2d_has_ws = bool(
            has_msg0_keys
            and msg0_nonzero
            and (not skip_ws)
            and (not is_grid)
            and (mode not in ("attnres_2d_pure", "attnres_2d_pure_lerp"))
        )
        self._loop2d_use_lerp = (mode in ("attnres_2d_lerp", "attnres_2d_pure_lerp")) or ("w_beta.weight" in st)

        # Pre-expand per-visit query gate vectors on GPU; exact-zero gates become None (HAS_CARRY=False fast path!).
        self._l2d_gh_attn: dict[tuple[int, int], torch.Tensor | None] = {}
        self._l2d_gh_mlp: dict[tuple[int, int], torch.Tensor | None] = {}
        self._l2d_gh_msg0_pool: list[torch.Tensor | None] = []
        self._l2d_gh_msg0_tanh: list[torch.Tensor] = []
        self._l2d_gh_msg_pool: dict[tuple[int, int], torch.Tensor | None] = {}

        dev = self.middle_cycle_cross_pass_queries.device

        def _reg_vec(name: str, val: torch.Tensor) -> torch.Tensor:
            buf = val.to(device=dev, dtype=torch.float32).contiguous()
            self.register_buffer(name, buf, persistent=False)
            return getattr(self, name)

        def _reg_gate_or_none(name: str, val: torch.Tensor) -> torch.Tensor | None:
            if float(val.detach().float().abs().max().item()) == 0.0:
                return None
            return _reg_vec(name, val)

        for i in range(1, core.start):
            nq = self.attn_res.attn_queries[i - 1].shape[0]
            self._l2d_gh_attn[(i, 0)] = _reg_gate_or_none(f"_l2d_pre_att_{i}", st["g_h_pre_att"][i - 1].expand(nq))
        for i in range(core.start):
            self._l2d_gh_mlp[(i, 0)] = _reg_gate_or_none(f"_l2d_pre_mlp_{i}", st["g_h_pre_mlp"][i].expand(1))

        for loc_idx, i in enumerate(core):
            nq = self.attn_res.attn_queries[i - 1].shape[0]
            if self._loop2d_has_ws:
                self._l2d_gh_msg0_pool.append(_reg_gate_or_none(f"_l2d_msg0p_{loc_idx}", st["g_h_msg0_pool"][loc_idx].view(4)))
                self._l2d_gh_msg0_tanh.append(_reg_vec(f"_l2d_msg0t_{loc_idx}", torch.tanh(st["g_h_msg0"][loc_idx].float()).view(4)))
            for p in range(num_passes):
                self._l2d_gh_attn[(i, p)] = _reg_gate_or_none(f"_l2d_c_att_{loc_idx}_{p}", st["g_h_core_att"][loc_idx, p].expand(nq))
                self._l2d_gh_mlp[(i, p)] = _reg_gate_or_none(f"_l2d_c_mlp_{loc_idx}_{p}", st["g_h_core_mlp"][loc_idx, p].expand(1))
                if p > 0 and "g_h_msg_pool" in st:
                    self._l2d_gh_msg_pool[(loc_idx, p)] = _reg_gate_or_none(
                        f"_l2d_msgp_{loc_idx}_{p}", st["g_h_msg_pool"][loc_idx, p - 1].view(4)
                    )

        for post_i, i in enumerate(range(core.stop, len(self.layers))):
            nq = self.attn_res.attn_queries[i - 1].shape[0]
            self._l2d_gh_attn[(i, 0)] = _reg_gate_or_none(f"_l2d_post_att_{post_i}", st["g_h_post_att"][post_i].expand(nq))
            self._l2d_gh_mlp[(i, 0)] = _reg_gate_or_none(f"_l2d_post_mlp_{post_i}", st["g_h_post_mlp"][post_i].expand(1))

        self._l2d_gh_final = _reg_gate_or_none("_l2d_final", st["g_h_final"].expand(1))

        if self._loop2d_use_lerp:
            wb_w = st["w_beta.weight"]
            wb_b = st["w_beta.bias"]
            self._loop2d_vec_heads = int(wb_w.shape[0])
            self._l2d_w_beta_w = _reg_vec("_l2d_wb_w", wb_w)
            self._l2d_w_beta_b = _reg_vec("_l2d_wb_b", wb_b)
            self._l2d_lam = None
        else:
            self._loop2d_vec_heads = 0
            self._l2d_lam = _reg_vec("_l2d_lam_sig", torch.sigmoid(st["theta_lambda"].float()))
            self._l2d_w_beta_w = None
            self._l2d_w_beta_b = None

        # Verify unused conv_state padding channels on Prelude layers 0..5 (+0 B extra VRAM!)
        owner0 = self.layers[0].conv_state
        used_end = sum(w for _, w in owner0.stream_ranges)
        half_d = d // 2
        chunk_per_head = half_d // owner0.num_kv_heads
        assert used_end + chunk_per_head <= owner0.head_size, (
            f"Insufficient padding in InklingConvState: used={used_end}, need={chunk_per_head}, head_size={owner0.head_size}"
        )
        self._l2d_used_end = int(used_end)
        self._l2d_chunk_per_head = int(chunk_per_head)
        self._l2d_half_d = int(half_d)

        _ACTIVE_STATUS = {
            "active": True,
            "carry_cut": carry_cut,
            "has_ws": self._loop2d_has_ws,
            "extra_path": str(extra_path),
            "mode": mode,
            "num_loop_passes": num_passes,
            "extra_kv_bytes": 0,
        }
        print(f"[loop2d.vllm_plugin] Activated Unified 2D-AttnRes: {_ACTIVE_STATUS}", flush=True)

    def patched_init(self: Any, config: Any, quant_config: Any, prefix: str) -> None:
        orig_init(self, config, quant_config, prefix)
        self._loop2d_enabled = False
        self._loop2d_has_ws = False
        model_path: str | None = None
        try:
            model_path = get_current_vllm_config().model_config.model
        except Exception:
            model_path = None
        extra_path = _resolve_extra_path(model_path)
        if extra_path is not None:
            _init_loop2d_buffers(self, extra_path)

    def _conv_caches_6(self: Any) -> tuple[torch.Tensor, ...]:
        c0 = self.layers[0].conv_state.kv_cache
        c1 = self.layers[1].conv_state.kv_cache
        if self._loop2d_has_ws or getattr(self, "_loop2d_is_grid", False):
            return (
                c0,
                c1,
                self.layers[2].conv_state.kv_cache,
                self.layers[3].conv_state.kv_cache,
                self.layers[4].conv_state.kv_cache,
                self.layers[5].conv_state.kv_cache,
            )
        return (c0, c1, c0, c0, c0, c0)

    def _read_state_from_conv_padding(self: Any, positions: torch.Tensor, num_tokens: int) -> torch.Tensor:
        """Read `(1..3, T, D)` carry state from `layers[0..1 or 0..5].conv_state` in ONE Triton launch."""
        num_vecs = (
            min(3, int(self.config.num_loop_passes))
            if getattr(self, "_loop2d_is_grid", False)
            else (3 if self._loop2d_has_ws else 1)
        )
        state = torch.empty((num_vecs, num_tokens, self.hidden_size), dtype=torch.bfloat16, device=positions.device)
        if num_tokens == 0:
            return state
        half_d = self._l2d_half_d
        blk_pow2 = triton.next_power_of_2(half_d)
        owner0 = self.layers[0].conv_state
        m = conv_metadata(owner0)
        assert m is not None
        c0, c1, c2, c3, c4, c5 = _conv_caches_6(self)
        _read_carry_fused_kernel[(num_vecs * 2, num_tokens)](
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            m.block_table,
            m.slot_mapping,
            positions,
            m.seq_idx,
            m.query_start,
            state,
            c0.stride(0),
            c0.stride(1),
            c0.stride(2),
            m.block_table.stride(0),
            m.block_table.shape[1],
            c0.shape[2],
            state.stride(0),
            state.stride(1),
            USED_END=self._l2d_used_end,
            CHUNK_PER_HEAD=self._l2d_chunk_per_head,
            HALF_D=half_d,
            BLOCK=blk_pow2,
            num_warps=4,
            launch_pdl=True,
        )
        return state

    def _write_state_to_conv_padding(
        self: Any, state: torch.Tensor, num_tokens: int, write_mask: torch.Tensor | None = None
    ) -> None:
        """Write `(1 or 3, T, D)` carry state into `layers[0..1 or 0..5].conv_state` in ONE Triton launch."""
        if num_tokens == 0:
            return
        num_vecs = int(state.shape[0])
        half_d = self._l2d_half_d
        blk_pow2 = triton.next_power_of_2(half_d)
        has_wmask = write_mask is not None
        wm_arg = write_mask if has_wmask else state[0, :, 0]
        owner0 = self.layers[0].conv_state
        m = conv_metadata(owner0)
        assert m is not None
        c0, c1, c2, c3, c4, c5 = _conv_caches_6(self)
        _write_carry_fused_kernel[(num_vecs * 2, num_tokens)](
            state,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            m.slot_mapping,
            wm_arg,
            state.stride(0),
            state.stride(1),
            c0.stride(0),
            c0.stride(1),
            c0.stride(2),
            c0.shape[2],
            HAS_WMASK=has_wmask,
            USED_END=self._l2d_used_end,
            CHUNK_PER_HEAD=self._l2d_chunk_per_head,
            HALF_D=half_d,
            BLOCK=blk_pow2,
            num_warps=4,
            launch_pdl=True,
        )

    def _update_and_write_decode_static(
        self: Any,
        core_end_partial: torch.Tensor,
        prelude_partial: torch.Tensor,
        h_carry: torch.Tensor,
        ws_out: torch.Tensor | None,
        num_tokens: int,
    ) -> None:
        """Fused 1-launch RMSNorm + contractive gate + conv_state write for B=1 / batched decode."""
        if num_tokens == 0:
            return
        half_d = self._l2d_half_d
        blk_pow2 = triton.next_power_of_2(half_d)
        has_ws = bool(self._loop2d_has_ws and (ws_out is not None))
        ws0_arg = ws_out[0] if has_ws else core_end_partial
        ws1_arg = ws_out[1] if has_ws else core_end_partial
        owner0 = self.layers[0].conv_state
        m = conv_metadata(owner0)
        assert m is not None
        c0, c1, c2, c3, c4, c5 = _conv_caches_6(self)
        _update_and_write_decode_static_kernel[(num_tokens,)](
            core_end_partial,
            prelude_partial,
            h_carry,
            self._l2d_lam,
            ws0_arg,
            ws1_arg,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            m.slot_mapping,
            c0.stride(0),
            c0.stride(1),
            c0.stride(2),
            c0.shape[2],
            self.config.rms_norm_eps,
            HAS_WS=has_ws,
            D=self.hidden_size,
            HALF_D=half_d,
            USED_END=self._l2d_used_end,
            CHUNK_PER_HEAD=self._l2d_chunk_per_head,
            BLOCK_HALF=blk_pow2,
            num_warps=8,
            enable_fp_fusion=False,
            launch_pdl=True,
        )

    def _update_and_write_decode_lerp(
        self: Any,
        core_end_partial: torch.Tensor,
        prelude_partial: torch.Tensor,
        h_carry: torch.Tensor,
        ws_out: torch.Tensor | None,
        num_tokens: int,
    ) -> None:
        """Fused 1-launch RMSNorm + 1-gate convex Lerp + conv_state write for decode."""
        if num_tokens == 0:
            return
        d = int(self.hidden_size)
        vh = int(self._loop2d_vec_heads)
        dv = d // vh
        has_ws = bool(self._loop2d_has_ws and (ws_out is not None))
        ws0_arg = ws_out[0] if has_ws else core_end_partial
        ws1_arg = ws_out[1] if has_ws else core_end_partial
        owner0 = self.layers[0].conv_state
        m = conv_metadata(owner0)
        assert m is not None
        c0, c1, c2, c3, c4, c5 = _conv_caches_6(self)
        _update_and_write_decode_lerp_kernel[(num_tokens,)](
            core_end_partial,
            prelude_partial,
            h_carry,
            self._l2d_w_beta_w,
            self._l2d_w_beta_b,
            ws0_arg,
            ws1_arg,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            m.slot_mapping,
            c0.stride(0),
            c0.stride(1),
            c0.stride(2),
            c0.shape[2],
            self.config.rms_norm_eps,
            HAS_WS=has_ws,
            VH=vh,
            DV=dv,
            D=d,
            HALF_D=self._l2d_half_d,
            USED_END=self._l2d_used_end,
            CHUNK_PER_HEAD=self._l2d_chunk_per_head,
            BLOCK_D=triton.next_power_of_2(d),
            num_warps=8,
            enable_fp_fusion=False,
            launch_pdl=True,
        )

    def _update_carry_decode(self: Any, h_prev: torch.Tensor, write_sig: torch.Tensor) -> torch.Tensor:
        eps = self.config.rms_norm_eps
        u_hat = write_sig * torch.rsqrt(write_sig.square().mean(dim=-1, keepdim=True) + eps)
        if self._loop2d_use_lerp:
            vh = self._loop2d_vec_heads
            dv = self.hidden_size // vh
            logits = F.linear(u_hat, self._l2d_w_beta_w, self._l2d_w_beta_b)
            beta = torch.sigmoid(logits).unsqueeze(-1)
            hp = h_prev.float().view(-1, vh, dv)
            up = u_hat.view(-1, vh, dv)
            return ((1.0 - beta) * hp + beta * up).reshape(-1, self.hidden_size).to(torch.bfloat16)
        z = self._l2d_lam * h_prev.float() + u_hat
        return (z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)

    def _scan_carry_prefill(
        self: Any,
        h_init: torch.Tensor,
        write_sig: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        same_req_prev: torch.Tensor,
        idx_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.config.rms_norm_eps
        num_tokens, d = write_sig.shape
        num_reqs = max(1, int(query_start_loc.shape[0]) - 1)
        u_hat = (write_sig * torch.rsqrt(write_sig.square().mean(dim=-1, keepdim=True) + eps)).contiguous()
        h_out = torch.zeros((num_tokens, d), dtype=torch.bfloat16, device=write_sig.device)
        h_shift = torch.zeros((num_tokens, d), dtype=torch.bfloat16, device=write_sig.device)
        if self._loop2d_use_lerp:
            vh = self._loop2d_vec_heads
            dv = d // vh
            beta = torch.sigmoid(F.linear(u_hat, self._l2d_w_beta_w, self._l2d_w_beta_b)).contiguous()
            _scan_lerp_carry_kernel[(num_reqs, vh)](
                h_init,
                u_hat,
                beta,
                h_out,
                h_shift,
                query_start_loc,
                positions,
                num_tokens,
                VH=vh,
                DV=dv,
                BLOCK_DV=triton.next_power_of_2(dv),
                num_warps=2,
            )
        else:
            block_a = triton.next_power_of_2(d + 1) // 2
            block_b = max(triton.next_power_of_2(d - block_a), 16)
            _scan_static_carry_kernel[(num_reqs,)](
                h_init,
                u_hat,
                self._l2d_lam,
                h_out,
                h_shift,
                query_start_loc,
                positions,
                num_tokens,
                eps,
                D=d,
                BLOCK_A=block_a,
                BLOCK_B=block_b,
                num_warps=8,
            )
        h_next_in = h_shift
        if num_tokens > 1:
            h_next_in = torch.where(same_req_prev.unsqueeze(-1), h_out[idx_prev], h_shift)
        return h_out, h_next_in

    def _run_layer_2d(
        self: Any,
        i: int,
        pass_idx: int,
        stack: torch.Tensor,
        num_blocks: int,
        inputs: torch.Tensor | None,
        bank: torch.Tensor | None,
        ws_bank: torch.Tensor | None,
        ws_valid_or_pos: torch.Tensor | None,
        use_pos_valid: bool,
        h_carry: torch.Tensor,
        next_h_carry: torch.Tensor,
        next_query: torch.Tensor,
        next_norm: nn.Module | None,
        next_gh: torch.Tensor | None,
        positions: torch.Tensor,
        tau: torch.Tensor | None,
    ) -> tuple[int, torch.Tensor]:
        layer = self.layers[i]
        partial = stack[num_blocks]
        owner = layer.conv_states[pass_idx]
        core = self.loop_core
        in_core = i in core
        loc_idx = i - core.start
        messages = None
        ws_messages = None
        use_ws = (bank is None) and in_core and (ws_bank is not None)

        attn_inputs: Sequence[torch.Tensor]
        if bank is not None:
            gm_pool = self._l2d_gh_msg_pool.get((loc_idx, pass_idx))
            messages = attn_res_2d(
                bank[:1],
                bank[1],
                None,
                self.message_queries[loc_idx],
                None,
                0.0,
                True,
                h_carry=h_carry,
                gamma_h=gm_pool,
            )
            norm = layer.attn_norm
            dests, norm_weight = inputs, norm.weight
            if layer.is_local:
                dests = dests.expand(3, -1, -1)
                norm_weight = norm_weight.expand(3, -1)
            attn_inputs = layer.blend(slice(0, 3), dests, messages[:3], norm_weight, norm.eps)
        elif use_ws:
            assert ws_bank is not None and inputs is not None and ws_valid_or_pos is not None
            ws_messages = attn_res_2d(
                ws_bank[:1],
                ws_bank[1],
                None,
                self.message_queries[loc_idx],
                None,
                0.0,
                True,
                h_carry=h_carry,
                gamma_h=self._l2d_gh_msg0_pool[loc_idx],
            )
            norm = layer.attn_norm
            dests, norm_weight = inputs, norm.weight
            if layer.is_local:
                dests = dests.expand(3, -1, -1)
                norm_weight = norm_weight.expand(3, -1)
            attn_inputs = blend_ws(
                layer,
                slice(0, 3),
                dests,
                ws_messages[:3],
                self._l2d_gh_msg0_tanh[loc_idx][:3],
                ws_valid_or_pos,
                use_pos_valid,
                norm_weight,
                norm.eps,
            )
        elif inputs is None:
            attn_inputs = [layer.attn_norm(partial, j) for j in range(layer.num_attn_inputs)]
        else:
            attn_inputs = inputs

        attn_partial = layer.attention(positions, attn_inputs, tau, pass_idx=pass_idx)
        attn_reduced = tensor_model_parallel_all_reduce(attn_partial)

        first = i % self.block_size == 0
        attn_out = torch.empty_like(partial)
        layer.attn_sconv(attn_reduced, positions, out=attn_out, owner=owner)

        mlp_norm = None if (messages is not None or use_ws) else layer.mlp_norm
        mlp_in = attn_res_2d(
            stack[: num_blocks + first],
            attn_out if first else partial,
            None if first else attn_out,
            self.attn_res.mlp_queries[i],
            None if mlp_norm is None else mlp_norm.weight,
            0.0 if mlp_norm is None else mlp_norm.eps,
            self.normalize_values,
            h_carry=h_carry,
            gamma_h=self._l2d_gh_mlp[(i, pass_idx)],
        )
        if messages is not None:
            norm = layer.mlp_norm
            mlp_in = layer.blend(slice(3, 4), mlp_in, messages[3:], norm.weight, norm.eps)
        elif use_ws:
            assert ws_messages is not None and ws_valid_or_pos is not None
            norm = layer.mlp_norm
            mlp_in = blend_ws(
                layer,
                slice(3, 4),
                mlp_in,
                ws_messages[3:],
                self._l2d_gh_msg0_tanh[loc_idx][3:],
                ws_valid_or_pos,
                use_pos_valid,
                norm.weight,
                norm.eps,
            )

        residual = None if first else partial
        if residual is None:
            num_blocks += 1
        mlp_y = layer.mlp(mlp_in[0], pass_idx=pass_idx)
        layer.mlp_sconv(mlp_y, positions, addend=attn_out, residual=residual, out=stack[num_blocks], owner=owner)
        outputs = attn_res_2d(
            stack[:num_blocks],
            stack[num_blocks],
            None,
            next_query,
            None if next_norm is None else next_norm.weight,
            0.0 if next_norm is None else next_norm.eps,
            self.normalize_values,
            h_carry=next_h_carry,
            gamma_h=next_gh,
        )
        return num_blocks, outputs

    def _run_visits_2d(
        self: Any,
        visits: list[tuple[int, int]],
        stack: torch.Tensor,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
        tau: torch.Tensor | None,
        h_carry: torch.Tensor,
        ws_bank: torch.Tensor | None,
        ws_valid_or_pos: torch.Tensor | None,
        use_pos_valid: bool,
        include_coda: bool,
        clone_ws: bool,
    ) -> tuple[torch.Tensor | None, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor | None, list[torch.Tensor]]:
        core = self.loop_core
        is_grid = bool(getattr(self, "_loop2d_is_grid", False) and h_carry.ndim == 3)
        n_tracks = int(h_carry.shape[0]) if is_grid else 1
        stack[0].copy_(inputs_embeds)
        num_blocks = 0
        inputs = bank = prelude_blocks = prelude_partial = None
        core_end_partial: torch.Tensor | None = None
        ws_out: torch.Tensor | None = None
        grid_ends: list[torch.Tensor] = []
        aux_hidden_states: list[torch.Tensor] = []

        def _hc_for_visit(li: int, lp: int) -> torch.Tensor:
            if not is_grid:
                return h_carry
            if li < core.start:
                return h_carry[0]
            if li in core:
                return h_carry[min(lp, n_tracks - 1)]
            return h_carry[n_tracks - 1]

        eff_visits = visits if include_coda else [v for v in visits if v[0] < core.stop]
        for visit, (i, pass_idx) in enumerate(eff_visits):
            looped = pass_idx > 0
            cur_hc = _hc_for_visit(i, pass_idx)
            if i == core.start and not looped:
                prelude_blocks = num_blocks
                prelude_partial = (
                    stack[num_blocks].clone()
                    if (self.config.num_loop_passes > 1 or clone_ws or is_grid)
                    else stack[num_blocks]
                )
            elif i == core.start:
                assert prelude_blocks is not None and prelude_partial is not None
                bank = stack[prelude_blocks + 1 : num_blocks + 1].clone()
                num_blocks = prelude_blocks
                stack[num_blocks].copy_(prelude_partial)
                inputs = attn_res_2d(
                    stack[:num_blocks],
                    prelude_partial,
                    None,
                    self.attn_res.attn_queries[i - 1],
                    None,
                    0.0,
                    True,
                    h_carry=cur_hc,
                    gamma_h=self._l2d_gh_attn[(i, pass_idx)],
                )

            if include_coda and visit in self.aux_hidden_state_layers:
                aux_hidden_states.append(stack[num_blocks].clone())

            if visit + 1 == len(eff_visits):
                next_hc = h_carry[n_tracks - 1] if is_grid else h_carry
                if include_coda:
                    next_query, next_norm, next_gh = self.attn_res.output_query, self.norm, self._l2d_gh_final
                else:
                    next_query, next_norm, next_gh = self.attn_res.output_query, None, None
            else:
                next_i, next_pass = eff_visits[visit + 1]
                next_hc = _hc_for_visit(next_i, next_pass)
                next_query = self.attn_res.attn_queries[next_i - 1]
                next_uses_blend = (next_pass > 0) or ((ws_bank is not None) and (next_i in core))
                next_norm = None if next_uses_blend else self.layers[next_i].attn_norm
                next_gh = self._l2d_gh_attn[(next_i, next_pass)]

            num_blocks, inputs = _run_layer_2d(
                self,
                i,
                pass_idx,
                stack,
                num_blocks,
                inputs,
                bank if looped else None,
                ws_bank,
                ws_valid_or_pos,
                use_pos_valid,
                cur_hc,
                next_hc,
                next_query,
                next_norm,
                next_gh,
                positions,
                tau,
            )

            if i == core.stop - 1:
                if is_grid:
                    grid_ends.append(stack[num_blocks].clone())
                if pass_idx == self.config.num_loop_passes - 1:
                    assert prelude_blocks is not None and prelude_partial is not None
                    core_end_partial = stack[num_blocks].clone() if clone_ws else stack[num_blocks]
                    if self._loop2d_has_ws:
                        ws_slice = stack[prelude_blocks + 1 : num_blocks + 1]
                        ws_out = ws_slice.clone() if clone_ws else ws_slice

        assert core_end_partial is not None and prelude_partial is not None
        out = inputs[0] if (include_coda and inputs is not None) else None
        return out, aux_hidden_states, core_end_partial, prelude_partial, ws_out, grid_ends

    def patched_forward(
        self: Any, positions: torch.Tensor, inputs_embeds: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if not getattr(self, "_loop2d_enabled", False):
            return orig_forward(self, positions, inputs_embeds)

        m0 = conv_metadata(self.layers[0].conv_state)
        if m0 is None:
            # vLLM startup memory profile run: no conv/KV caches bound yet.
            return orig_forward(self, positions, inputs_embeds)

        num_tokens, hidden = inputs_embeds.shape
        core = self.loop_core
        num_passes = self.config.num_loop_passes
        stack = inputs_embeds.new_empty((self._max_loop_blocks() + 1, num_tokens, hidden))
        tau = self._log_scaling_tau(positions)

        visits = [(i, 0) for i in range(core.start)]
        visits += [(i, p) for p in range(num_passes) for i in core]
        visits += [(i, 0) for i in range(core.stop, len(self.layers))]

        attn_md_dict = get_forward_context().attn_metadata
        layer0_name, _ = self.layers[0].attn._pass_cache(0)
        md0 = cast(Inkling2AttentionMetadata, attn_md_dict[layer0_name]) if isinstance(attn_md_dict, dict) else None
        is_multi_token = (md0 is not None) and (md0.max_query_len > 1)

        if not is_multi_token:
            # Fast O(1) CUDAGraph-safe 1-token decode path (+0 CPU syncs, +0 B extra KV, 2 fused Triton launches)
            is_grid = bool(getattr(self, "_loop2d_is_grid", False))
            prev_state = _read_state_from_conv_padding(self, positions, num_tokens)
            h_carry = prev_state if is_grid else prev_state[0]
            ws_bank = prev_state[1:3] if self._loop2d_has_ws else None
            out, aux_hs, core_end_p, pre_p, ws_out, grid_ends = _run_visits_2d(
                self,
                visits,
                stack,
                inputs_embeds,
                positions,
                tau,
                h_carry,
                ws_bank,
                positions,
                True,
                include_coda=True,
                clone_ws=False,
            )
            if is_grid:
                m_dec = conv_metadata(self.layers[0].conv_state)
                assert m_dec is not None
                all_c = _conv_caches_6(self)
                blk_h = triton.next_power_of_2(self._l2d_half_d)
                for p_i in range(int(prev_state.shape[0])):
                    c_lo, c_hi = all_c[2 * p_i], all_c[2 * p_i + 1]
                    _update_and_write_decode_static_kernel[(num_tokens,)](
                        grid_ends[p_i],
                        pre_p,
                        prev_state[p_i],
                        self._l2d_lam[p_i],
                        grid_ends[p_i],
                        grid_ends[p_i],
                        c_lo,
                        c_hi,
                        c_lo,
                        c_lo,
                        c_lo,
                        c_lo,
                        m_dec.slot_mapping,
                        c_lo.stride(0),
                        c_lo.stride(1),
                        c_lo.stride(2),
                        c_lo.shape[2],
                        self.config.rms_norm_eps,
                        HAS_WS=False,
                        D=self.hidden_size,
                        HALF_D=self._l2d_half_d,
                        USED_END=self._l2d_used_end,
                        CHUNK_PER_HEAD=self._l2d_chunk_per_head,
                        BLOCK_HALF=blk_h,
                        num_warps=8,
                        enable_fp_fusion=False,
                        launch_pdl=True,
                    )
            elif not self._loop2d_use_lerp:
                _update_and_write_decode_static(self, core_end_p, pre_p, h_carry, ws_out, num_tokens)
            else:
                _update_and_write_decode_lerp(self, core_end_p, pre_p, h_carry, ws_out, num_tokens)
            assert out is not None
            if self.aux_hidden_state_layers:
                return out, [*aux_hs, out]
            return out

        # Multi-token prefill / chunked-prefill / piecewise CUDAGraph: 100% pure-GPU (zero CPU->GPU copies)
        assert md0 is not None
        is_grid = bool(getattr(self, "_loop2d_is_grid", False))
        qsl_gpu = md0.query_start_loc
        toff = torch.arange(num_tokens, device=positions.device)
        valid_tok = m0.slot_mapping >= 0
        same_req_prev = valid_tok & (toff > m0.query_start.to(torch.int64)) & (positions > 0)
        idx_prev = (toff - 1).clamp_min(0)

        init_state = _read_state_from_conv_padding(self, positions, num_tokens)
        h_init = init_state if is_grid else init_state[0]
        ws_init: torch.Tensor | None = init_state[1:3] if self._loop2d_has_ws else None
        h_carry = h_init.clone()
        ws_bank = ws_init

        jacobi_passes = int(os.environ.get("LOOP2D_PREFILL_PASSES", "4"))
        out_final: torch.Tensor | None = None
        aux_final: list[torch.Tensor] = []
        h_out_final: torch.Tensor | None = None
        ws_out_final: torch.Tensor | None = None

        for kp in range(jacobi_passes):
            is_last = kp == (jacobi_passes - 1)
            ws_valid_pf = (
                (ws_bank.float().square().mean(dim=(0, 2)) > 1e-12).to(torch.float32)
                if ws_bank is not None
                else None
            )
            out_k, aux_k, core_end_p, pre_p, ws_out, grid_ends = _run_visits_2d(
                self,
                visits,
                stack,
                inputs_embeds,
                positions,
                tau,
                h_carry,
                ws_bank,
                ws_valid_pf,
                False,
                include_coda=is_last,
                clone_ws=True,
            )
            if is_grid:
                n_tr = int(init_state.shape[0])
                ho_list, hn_list = [], []
                block_a = triton.next_power_of_2(self.hidden_size + 1) // 2
                block_b = max(triton.next_power_of_2(self.hidden_size - block_a), 16)
                num_reqs = max(1, int(qsl_gpu.shape[0]) - 1)
                eps = self.config.rms_norm_eps
                for p_i in range(n_tr):
                    wsig_p = grid_ends[p_i].float() - pre_p.float()
                    uh_p = (wsig_p * torch.rsqrt(wsig_p.square().mean(dim=-1, keepdim=True) + eps)).contiguous()
                    ho_p = torch.zeros((num_tokens, self.hidden_size), dtype=torch.bfloat16, device=wsig_p.device)
                    hs_p = torch.zeros((num_tokens, self.hidden_size), dtype=torch.bfloat16, device=wsig_p.device)
                    _scan_static_carry_kernel[(num_reqs,)](
                        init_state[p_i], uh_p, self._l2d_lam[p_i], ho_p, hs_p,
                        qsl_gpu, positions, num_tokens, eps,
                        D=self.hidden_size, BLOCK_A=block_a, BLOCK_B=block_b, num_warps=8,
                    )
                    hni_p = torch.where(same_req_prev.unsqueeze(-1), ho_p[idx_prev], hs_p) if num_tokens > 1 else hs_p
                    ho_list.append(ho_p)
                    hn_list.append(hni_p)
                h_out = torch.stack(ho_list, dim=0)
                h_next_in = torch.stack(hn_list, dim=0)
            else:
                write_sig = core_end_p.float() - pre_p.float()
                h_out, h_next_in = _scan_carry_prefill(
                    self, h_init, write_sig, positions, qsl_gpu, same_req_prev, idx_prev
                )
            if is_last:
                out_final, aux_final, h_out_final, ws_out_final = out_k, aux_k, h_out, ws_out
            else:
                h_carry = h_next_in
                if ws_init is not None and ws_out is not None:
                    ws_shifted = ws_init
                    if num_tokens > 1:
                        ws_shifted = torch.where(same_req_prev.view(1, -1, 1), ws_out[:, idx_prev, :], ws_init)
                    ws_bank = ws_shifted
                else:
                    ws_bank = None

        assert out_final is not None and h_out_final is not None
        # Only write trailing N tokens per request so sliding-window conv blocks never collide intra-prefill
        n_blk = int(self.layers[0].conv_state.kv_cache.shape[2])
        num_q_reqs = max(1, int(qsl_gpu.shape[0]) - 1)
        safe_req = m0.seq_idx.to(torch.int64).clamp(0, num_q_reqs - 1)
        req_ends = qsl_gpu[safe_req + 1].to(torch.int64)
        wmask_gpu = (valid_tok & (toff >= (req_ends - n_blk))).to(torch.int32)
        next_state = (
            h_out_final
            if is_grid
            else (
                torch.stack((h_out_final, ws_out_final[0], ws_out_final[1]), dim=0)
                if (self._loop2d_has_ws and ws_out_final is not None)
                else h_out_final.unsqueeze(0)
            )
        )
        _write_state_to_conv_padding(self, next_state, num_tokens, write_mask=wmask_gpu)
        if self.aux_hidden_state_layers:
            return out_final, [*aux_final, out_final]
        return out_final

    ink_loop.Inkling2LoopModel.__init__ = patched_init
    ink_loop.Inkling2LoopModel.forward = patched_forward
    _PLUGIN_REGISTERED = True
    return True
