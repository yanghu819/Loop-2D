"""Native Official Day-0 vLLM Plugin for Inkling VarLoop + Unified 2D-AttnRes.

Integrates Matrix-Free Unified 2D-AttnRes (`attnres_2d` & pass-aligned `attnres_2d_grid`)
directly into Official Day-0 `vLLM` (`vllm.models.inkling2.nvidia`):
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

import inspect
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

    _HAS_GDC_LAUNCH = hasattr(getattr(getattr(tl, "extra", None), "cuda", None), "gdc_launch_dependents")
    _cand_ar = getattr(ink_loop, "attn_res", None)
    _orig_attn_res = (
        _cand_ar
        if (_cand_ar is not None and len(inspect.signature(_cand_ar).parameters) in (7, 8))
        else None
    )

    @triton.jit
    def _sconv_attn_res_2d_kernel(
        XPtr,
        CachePtr,
        ConvWPtr,
        ConvOutPtr,
        ResPtr,
        AddendPtr,
        PosPtr,
        SeqIdxPtr,
        SlotPtr,
        BTPtr,
        QStartPtr,
        Stack,
        Last,
        HPrev,
        GammaH,
        QueryPtr,
        NormW,
        Out,
        stride_x,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        stride_w0,
        stride_w1,
        stride_bt,
        max_blocks,
        N,
        conv_scale,
        stride_s,
        T,
        eps,
        norm_eps,
        LOG_NV,
        STREAM_OFF: tl.constexpr,
        STREAM_W: tl.constexpr,
        H_CACHE: tl.constexpr,
        D: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_ADDEND: tl.constexpr,
        CONV_IS_ADDEND: tl.constexpr,
        N_STACK: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        NORMALIZE: tl.constexpr,
        APPLY_NORM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        slot = tl.load(SlotPtr + t)
        valid = slot >= 0
        pos = tl.load(PosPtr + t)
        req = tl.load(SeqIdxPtr + t)
        qstart = tl.load(QStartPtr + t)
        cache_col = tl.minimum(cols // STREAM_W, H_CACHE - 1) * stride_c_h + STREAM_OFF + (cols % STREAM_W)

        # Preload historical cached conv taps before waiting on the producer of X (PDL).
        src0 = pos - 3
        cached0_flag = valid & (src0 >= 0) & (t - 3 < qstart)
        safe0 = tl.maximum(src0, 0)
        blk0 = tl.load(BTPtr + req * stride_bt + tl.minimum(safe0 // N, max_blocks - 1), mask=cached0_flag, other=0).to(tl.int64)
        ctap0 = tl.load(CachePtr + blk0 * stride_c_blk + (safe0 % N) * stride_c_n + cache_col, mask=mask & cached0_flag, other=0.0).to(tl.float32)

        src1 = pos - 2
        cached1_flag = valid & (src1 >= 0) & (t - 2 < qstart)
        safe1 = tl.maximum(src1, 0)
        blk1 = tl.load(BTPtr + req * stride_bt + tl.minimum(safe1 // N, max_blocks - 1), mask=cached1_flag, other=0).to(tl.int64)
        ctap1 = tl.load(CachePtr + blk1 * stride_c_blk + (safe1 % N) * stride_c_n + cache_col, mask=mask & cached1_flag, other=0.0).to(tl.float32)

        src2 = pos - 1
        cached2_flag = valid & (src2 >= 0) & (t - 1 < qstart)
        safe2 = tl.maximum(src2, 0)
        blk2 = tl.load(BTPtr + req * stride_bt + tl.minimum(safe2 // N, max_blocks - 1), mask=cached2_flag, other=0).to(tl.int64)
        ctap2 = tl.load(CachePtr + blk2 * stride_c_blk + (safe2 % N) * stride_c_n + cache_col, mask=mask & cached2_flag, other=0.0).to(tl.float32)

        src3 = pos
        cached3_flag = valid & (src3 >= 0) & (t < qstart)
        safe3 = tl.maximum(src3, 0)
        blk3 = tl.load(BTPtr + req * stride_bt + tl.minimum(safe3 // N, max_blocks - 1), mask=cached3_flag, other=0).to(tl.int64)
        ctap3 = tl.load(CachePtr + blk3 * stride_c_blk + (safe3 % N) * stride_c_n + cache_col, mask=mask & cached3_flag, other=0.0).to(tl.float32)

        tl.extra.cuda.gdc_wait()
        c_dtype = CachePtr.dtype.element_ty
        cur = tl.load(XPtr + t * stride_x + cols, mask=mask, other=0.0).to(c_dtype)
        safe_slot = tl.maximum(slot, 0)
        dst = CachePtr + (safe_slot // N) * stride_c_blk + (safe_slot % N) * stride_c_n + cache_col
        tl.store(dst, cur, mask=mask & valid)

        acc_c = tl.zeros((BLOCK_D,), tl.float32)
        for k in tl.static_range(4):
            lag = 3 - k
            src_k = pos - lag
            row_k = t - lag
            in_win = valid & (src_k >= 0)
            intra = in_win & (row_k >= qstart)
            xt = tl.load(XPtr + tl.maximum(row_k, 0) * stride_x + cols, mask=mask & intra, other=0.0).to(c_dtype).to(tl.float32)
            if k == 0:
                xt += ctap0
            elif k == 1:
                xt += ctap1
            elif k == 2:
                xt += ctap2
            else:
                xt += ctap3
            wk = tl.load(ConvWPtr + cols * stride_w0 + k * stride_w1, mask=mask, other=0.0).to(c_dtype).to(tl.float32)
            acc_c = tl.fma(xt, wk, acc_c)

        y_conv = ((acc_c + cur.to(tl.float32)) * conv_scale).to(ConvOutPtr.dtype.element_ty)
        if HAS_ADDEND:
            racc = tl.load(AddendPtr + t * D + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_RES:
                racc = tl.load(ResPtr + t * D + cols, mask=mask, other=0.0).to(tl.float32) + racc
            y_conv = (racc + y_conv.to(tl.float32)).to(ConvOutPtr.dtype.element_ty)
        tl.store(ConvOutPtr + t * D + cols, y_conv, mask=mask)
        y_f32 = y_conv.to(tl.float32)

        row_off = t * D
        n_idx = tl.arange(0, BLOCK_N)
        q = tl.load(QueryPtr + cols, mask=mask, other=0.0)

        logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        inv_rms = tl.zeros((BLOCK_N,), tl.float32)
        for n in tl.static_range(N_STACK + 1):
            if n < N_STACK:
                x_src = tl.load(Stack + n * stride_s + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            elif CONV_IS_ADDEND:
                x_src = tl.load(Last + row_off + cols, mask=mask, other=0.0).to(tl.float32) + y_f32
            else:
                x_src = y_f32
            rstd = rsqrt(tl.fma(tl.sum(x_src * x_src), 1.0 / D, eps))
            inv_rms = tl.where(n_idx == n, rstd, inv_rms)
            logits = tl.where(n_idx == n, tl.sum(q * x_src) * rstd, logits)

        m_v = tl.max(logits)
        probs_raw = tldevice.exp(logits - m_v)
        sum_v = tl.sum(probs_raw)
        inv_sum = tl.div_rn(1.0, sum_v)
        probs = probs_raw * inv_rms if NORMALIZE else probs_raw

        acc = tl.zeros((BLOCK_D,), tl.float32)
        for n in tl.static_range(N_STACK + 1):
            p = tl.sum(tl.where(n_idx == n, probs, 0.0))
            if n < N_STACK:
                x_src = tl.load(Stack + n * stride_s + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            elif CONV_IS_ADDEND:
                x_src = tl.load(Last + row_off + cols, mask=mask, other=0.0).to(tl.float32) + y_f32
            else:
                x_src = y_f32
            acc = tl.fma(p, x_src, acc)
        acc = acc * inv_sum

        if HAS_CARRY:
            hv = tl.load(HPrev + row_off + cols, mask=mask, other=0.0).to(tl.float32)
            h_msq = tl.sum(hv * hv) * (1.0 / D)
            valid_h = tl.where(h_msq > 1e-12, 1.0, 0.0)
            h_rstd = rsqrt(h_msq + eps) * valid_h
            logit_h = tl.sum(q * hv) * h_rstd
            ref_v = (m_v + tldevice.log(sum_v)) - LOG_NV
            diff_h = tl.minimum(tl.maximum(logit_h - ref_v, -15.0), 15.0)
            ratio_h = tldevice.exp(diff_h) * valid_h
            gh = tl.load(GammaH).to(tl.float32)
            denom = 1.0 + tl.abs(gh) * ratio_h
            inv_denom = tl.div_rn(1.0, denom)
            alpha_h_rstd = (gh * ratio_h * inv_denom) * h_rstd
            acc = acc * inv_denom + alpha_h_rstd * hv

        if APPLY_NORM:
            out_rstd = rsqrt(tl.div_rn(tl.sum(acc * acc), D) + norm_eps)
            w = tl.load(NormW + cols, mask=mask, other=0.0).to(tl.float32)
            acc = acc * out_rstd * w
        tl.store(Out + row_off + cols, acc.to(Out.dtype.element_ty), mask=mask)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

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
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        qid = tl.program_id(1).to(tl.int64)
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
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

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
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        qid = tl.program_id(1).to(tl.int64)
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
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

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
        has_carry = (h_carry is not None) and (gamma_h is not None)
        if (not has_carry) and (_orig_attn_res is not None):
            return _orig_attn_res(
                stack, last, addend, queries, norm_weight, norm_eps, normalize_values
            )
        num_tokens, d = last.shape
        num_stack = stack.shape[0]
        num_q = queries.shape[0]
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
            HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
        grid = (num_tokens, num_q)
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
        t = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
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

    @triton.jit
    def _ws_down_sm90_pdl_kernel(
        Dest,
        Message,
        Down,
        Hidden,
        stride_dest_s,
        T,
        norm_eps,
        R: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        st_id = tl.program_id(0).to(tl.int64)
        r_id = tl.program_id(1).to(tl.int64)
        s = st_id // T
        t = st_id % T
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        dv = tl.load(Dest + s * stride_dest_s + t * D + cols, mask, other=0.0).to(tl.float32)
        mv = tl.load(Message + st_id * D + cols, mask, other=0.0).to(tl.float32)
        dn = (dv * rsqrt(tl.div_rn(tl.sum(dv * dv), D) + norm_eps)).to(tl.bfloat16).to(tl.float32)
        mn = (mv * rsqrt(tl.div_rn(tl.sum(mv * mv), D) + norm_eps)).to(tl.float32)
        mn = mn.to(tl.bfloat16).to(tl.float32)
        w_ptr = Down + (s * R + r_id) * (2 * D)
        h_val = (
            tl.sum(dn * tl.load(w_ptr + cols, mask, other=0.0).to(tl.float32))
            + tl.sum(mn * tl.load(w_ptr + D + cols, mask, other=0.0).to(tl.float32))
        ).to(tl.bfloat16)
        tl.store(Hidden + st_id * R + r_id, h_val)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _ws_up_mix_l1_sm90_pdl_kernel(
        Dest,
        Message,
        Hidden,
        Up,
        WsGate,
        ValidOrPosPtr,
        XBuf,
        stride_dest_s,
        T,
        USE_POS_VALID: tl.constexpr,
        HAS_WS_GATE: tl.constexpr,
        R: tl.constexpr,
        D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        st_id = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        s = st_id // T
        t = st_id % T
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < D
        r_offs = tl.arange(0, R)
        hf = tl.load(Hidden + st_id * R + r_offs).to(tl.float32)
        up_base = Up + s * (2 * D * R)
        ug = tl.load(up_base + m_offs[:, None] * R + r_offs[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        uf = tl.load(up_base + (D + m_offs[:, None]) * R + r_offs[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        g_raw = tl.sum(ug * hf[None, :], axis=1)
        f_raw = tl.sum(uf * hf[None, :], axis=1)
        if HAS_WS_GATE:
            if USE_POS_VALID:
                v_t = tl.where(tl.load(ValidOrPosPtr + t) > 0, 1.0, 0.0)
            else:
                v_t = tl.load(ValidOrPosPtr + t).to(tl.float32)
            gs = tl.load(WsGate + s).to(tl.float32) * v_t
        else:
            gs = 1.0
        gain = tldevice.tanh(g_raw) * gs
        forget = tldevice.tanh(f_raw) * gs
        dv = tl.load(Dest + s * stride_dest_s + t * D + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        mv = tl.load(Message + st_id * D + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        xv = (1.0 - forget) * dv + gain * mv
        tl.store(XBuf + st_id * D + m_offs, xv, mask=m_mask)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _ws_norm_l1_sm90_pdl_kernel(
        XBuf,
        NormW,
        Out,
        stride_w_s,
        T,
        norm_eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        st_id = tl.program_id(0).to(tl.int64)
        s = st_id // T
        cols = tl.arange(0, BLOCK_D)
        d_mask = cols < D
        xv = tl.load(XBuf + st_id * D + cols, mask=d_mask, other=0.0).to(tl.float32)
        rstd = rsqrt(tl.div_rn(tl.sum(xv * xv), D) + norm_eps)
        w = tl.load(NormW + s * stride_w_s + cols, mask=d_mask, other=0.0).to(tl.float32)
        yv = xv * rstd * w
        tl.store(Out + st_id * D + cols, yv.to(Out.dtype.element_ty), mask=d_mask)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    _USE_SM90_PDL_BLEND = os.environ.get("LOOP2D_SM90_WS_FUSED", "1").strip() != "0"
    _WS_SCRATCH: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_ws_scratch(dev: torch.device, d: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (dev, d)
        bufs = _WS_SCRATCH.get(key)
        if bufs is None:
            bufs = (
                torch.empty((32, 64), dtype=torch.bfloat16, device=dev),
                torch.empty((32, d), dtype=torch.float32, device=dev),
            )
            _WS_SCRATCH[key] = bufs
        return bufs

    def blend_ws(
        layer: Any,
        streams: slice,
        dest: torch.Tensor,
        message: torch.Tensor,
        ws_gate: torch.Tensor | None,
        valid_or_pos: torch.Tensor | None,
        use_pos_valid: bool,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> torch.Tensor:
        num_streams, num_tokens, d = message.shape
        if num_tokens == 0:
            return message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
        down = layer.controller_down[streams]
        up = layer.controller_gain_forget[streams]
        rank = int(down.shape[1])
        if (
            _USE_SM90_PDL_BLEND
            and num_tokens <= 8
            and rank == 64
            and down.is_contiguous()
            and up.is_contiguous()
            and message.is_contiguous()
            and (not use_sm12x_bf16_ll_gemm(dest, down))
        ):
            out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
            st_cnt = num_streams * num_tokens
            hidden, x_buf = _get_ws_scratch(message.device, d)
            blk_d = triton.next_power_of_2(d)
            _ws_down_sm90_pdl_kernel[(st_cnt, rank)](
                dest,
                message,
                down,
                hidden,
                dest.stride(0),
                num_tokens,
                norm_eps,
                R=rank,
                D=d,
                BLOCK_D=blk_d,
                HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                num_warps=4,
                enable_fp_fusion=False,
                launch_pdl=True,
            )
            has_wg = ws_gate is not None
            wg_arg = ws_gate if has_wg else norm_weight
            vp_arg = valid_or_pos if has_wg else norm_weight
            blk_m = 32 if st_cnt == 1 else 64
            m_blocks = triton.cdiv(d, blk_m)
            _ws_up_mix_l1_sm90_pdl_kernel[(st_cnt, m_blocks)](
                dest,
                message,
                hidden,
                up,
                wg_arg,
                vp_arg,
                x_buf,
                dest.stride(0),
                num_tokens,
                USE_POS_VALID=use_pos_valid,
                HAS_WS_GATE=has_wg,
                R=rank,
                D=d,
                BLOCK_M=blk_m,
                HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                num_warps=4,
                enable_fp_fusion=False,
                launch_pdl=True,
            )
            _ws_norm_l1_sm90_pdl_kernel[(st_cnt,)](
                x_buf,
                norm_weight,
                out,
                norm_weight.stride(0),
                num_tokens,
                norm_eps,
                D=d,
                BLOCK_D=blk_d,
                HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                num_warps=8,
                enable_fp_fusion=False,
                launch_pdl=True,
            )
            return out

        if ws_gate is None:
            return layer.blend(streams, dest, message, norm_weight, norm_eps)

        out = message.new_empty((num_streams, num_tokens, d), dtype=torch.bfloat16)
        pair = pair_rms_norm(dest, message)
        if use_sm12x_bf16_ll_gemm(pair, down):
            hidden = sm12x_bf16_ll_gemm(pair, down)
            gain_forget = sm12x_bf16_ll_gemm(hidden, up, out_dtype=torch.float32)
        else:
            hidden = torch.bmm(pair, down.transpose(1, 2))
            gain_forget = torch.bmm(hidden, up.transpose(1, 2), out_dtype=torch.float32)
        assert valid_or_pos is not None
        _blend_ws_rms_norm_kernel[(num_tokens, num_streams)](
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
        BT0,
        BT1,
        BT2,
        BT3,
        BT4,
        BT5,
        Slot0,
        Slot1,
        Slot2,
        Slot3,
        Slot4,
        Slot5,
        PosPtr,
        SeqIdxPtr,
        QStartPtr,
        OutPtr,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        stride_bt0,
        stride_bt1,
        stride_bt2,
        stride_bt3,
        stride_bt4,
        stride_bt5,
        max_blk0,
        max_blk1,
        max_blk2,
        max_blk3,
        max_blk4,
        max_blk5,
        N,
        stride_out_v,
        stride_out_t,
        USED_END: tl.constexpr,
        CHUNK_PER_HEAD: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK: tl.constexpr,
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        k = tl.program_id(1).to(tl.int64)
        c_ptr = Cache0
        bt_ptr = BT0
        slot_ptr = Slot0
        stride_bt = stride_bt0
        max_blocks = max_blk0
        if k == 1:
            c_ptr, bt_ptr, slot_ptr, stride_bt, max_blocks = Cache1, BT1, Slot1, stride_bt1, max_blk1
        elif k == 2:
            c_ptr, bt_ptr, slot_ptr, stride_bt, max_blocks = Cache2, BT2, Slot2, stride_bt2, max_blk2
        elif k == 3:
            c_ptr, bt_ptr, slot_ptr, stride_bt, max_blocks = Cache3, BT3, Slot3, stride_bt3, max_blk3
        elif k == 4:
            c_ptr, bt_ptr, slot_ptr, stride_bt, max_blocks = Cache4, BT4, Slot4, stride_bt4, max_blk4
        elif k == 5:
            c_ptr, bt_ptr, slot_ptr, stride_bt, max_blocks = Cache5, BT5, Slot5, stride_bt5, max_blk5
        slot = tl.load(slot_ptr + t)
        pos = tl.load(PosPtr + t)
        req = tl.load(SeqIdxPtr + t)
        qstart = tl.load(QStartPtr + t)
        src = pos - 1
        cached = (slot >= 0) & (src >= 0) & (t - 1 < qstart)
        safe_src = tl.maximum(src, 0)
        lblk = tl.minimum(safe_src // N, max_blocks - 1)
        blk = tl.load(bt_ptr + req * stride_bt + lblk, mask=cached, other=0).to(tl.int64)
        c = tl.arange(0, BLOCK)
        mask = c < HALF_D
        head = c // CHUNK_PER_HEAD
        rem = c % CHUNK_PER_HEAD
        col_off = blk * stride_c_blk + (safe_src % N) * stride_c_n + head * stride_c_h + USED_END + rem
        val = tl.load(c_ptr + col_off, mask=mask & cached, other=0.0)
        vec_idx = k // 2
        col_out_base = (k % 2) * HALF_D
        tl.store(OutPtr + vec_idx * stride_out_v + t * stride_out_t + col_out_base + c, val, mask=mask)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _write_carry_fused_kernel(
        InPtr,
        Cache0,
        Cache1,
        Cache2,
        Cache3,
        Cache4,
        Cache5,
        Slot0,
        Slot1,
        Slot2,
        Slot3,
        Slot4,
        Slot5,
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
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        k = tl.program_id(1).to(tl.int64)
        c_ptr = Cache0
        slot_ptr = Slot0
        if k == 1:
            c_ptr, slot_ptr = Cache1, Slot1
        elif k == 2:
            c_ptr, slot_ptr = Cache2, Slot2
        elif k == 3:
            c_ptr, slot_ptr = Cache3, Slot3
        elif k == 4:
            c_ptr, slot_ptr = Cache4, Slot4
        elif k == 5:
            c_ptr, slot_ptr = Cache5, Slot5
        slot = tl.load(slot_ptr + t)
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
        tl.store(c_ptr + col_off, val.to(Cache0.dtype.element_ty), mask=mask & valid)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _store_half_decode(
        CachePtr,
        SlotPtr,
        t,
        val,
        mask,
        head,
        rem,
        stride_c_blk,
        stride_c_h,
        stride_c_n,
        N,
        USED_END: tl.constexpr,
    ):
        slot = tl.load(SlotPtr + t)
        valid = slot >= 0
        safe_slot = tl.maximum(slot, 0)
        col_off = (safe_slot // N) * stride_c_blk + (safe_slot % N) * stride_c_n + head * stride_c_h + USED_END + rem
        tl.store(CachePtr + col_off, val, mask=mask & valid)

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
        Slot0,
        Slot1,
        Slot2,
        Slot3,
        Slot4,
        Slot5,
        stride_cur_v,
        stride_h_v,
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
        HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        p_i = tl.program_id(1).to(tl.int64)
        c = tl.arange(0, BLOCK_HALF)
        mask = c < HALF_D
        da = c
        db = HALF_D + c

        cur_base = CurPtr + p_i * stride_cur_v + t * D
        ua = tl.load(cur_base + da, mask, other=0.0).to(tl.float32) - tl.load(
            PrePtr + t * D + da, mask, other=0.0
        ).to(tl.float32)
        ub = tl.load(cur_base + db, mask, other=0.0).to(tl.float32) - tl.load(
            PrePtr + t * D + db, mask, other=0.0
        ).to(tl.float32)
        u_rstd = rsqrt(tl.fma(tl.sum(ua * ua) + tl.sum(ub * ub), 1.0 / D, eps))
        ua = ua * u_rstd
        ub = ub * u_rstd

        h_base = HPrevPtr + p_i * stride_h_v + t * D
        lam_base = LamPtr + p_i * D
        ha = tl.load(h_base + da, mask, other=0.0).to(tl.float32)
        hb = tl.load(h_base + db, mask, other=0.0).to(tl.float32)
        lam_a = tl.load(lam_base + da, mask, other=0.0).to(tl.float32)
        lam_b = tl.load(lam_base + db, mask, other=0.0).to(tl.float32)
        za = lam_a * ha + ua
        zb = lam_b * hb + ub
        z_rstd = rsqrt(tl.fma(tl.sum(za * za) + tl.sum(zb * zb), 1.0 / D, eps))
        ha_out = (za * z_rstd).to(Cache0.dtype.element_ty)
        hb_out = (zb * z_rstd).to(Cache0.dtype.element_ty)

        head = c // CHUNK_PER_HEAD
        rem = c % CHUNK_PER_HEAD
        c_lo, s_lo, c_hi, s_hi = Cache0, Slot0, Cache1, Slot1
        if p_i == 1:
            c_lo, s_lo, c_hi, s_hi = Cache2, Slot2, Cache3, Slot3
        elif p_i == 2:
            c_lo, s_lo, c_hi, s_hi = Cache4, Slot4, Cache5, Slot5
        _store_half_decode(c_lo, s_lo, t, ha_out, mask, head, rem, stride_c_blk, stride_c_h, stride_c_n, N, USED_END)
        _store_half_decode(c_hi, s_hi, t, hb_out, mask, head, rem, stride_c_blk, stride_c_h, stride_c_n, N, USED_END)
        if HAS_WS:
            w0a = tl.load(Ws0Ptr + t * D + da, mask, other=0.0).to(Cache0.dtype.element_ty)
            w0b = tl.load(Ws0Ptr + t * D + db, mask, other=0.0).to(Cache0.dtype.element_ty)
            w1a = tl.load(Ws1Ptr + t * D + da, mask, other=0.0).to(Cache0.dtype.element_ty)
            w1b = tl.load(Ws1Ptr + t * D + db, mask, other=0.0).to(Cache0.dtype.element_ty)
            _store_half_decode(Cache2, Slot2, t, w0a, mask, head, rem, stride_c_blk, stride_c_h, stride_c_n, N, USED_END)
            _store_half_decode(Cache3, Slot3, t, w0b, mask, head, rem, stride_c_blk, stride_c_h, stride_c_n, N, USED_END)
            _store_half_decode(Cache4, Slot4, t, w1a, mask, head, rem, stride_c_blk, stride_c_h, stride_c_n, N, USED_END)
            _store_half_decode(Cache5, Slot5, t, w1b, mask, head, rem, stride_c_blk, stride_c_h, stride_c_n, N, USED_END)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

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

    orig_init = ink_loop.Inkling2LoopModel.__init__
    orig_forward = ink_loop.Inkling2LoopModel.forward

    def _init_loop2d_buffers(self: Any, extra_path: Path) -> None:
        global _ACTIVE_STATUS
        payload = torch.load(extra_path, map_location="cpu", weights_only=False)
        num_passes = int(self.config.num_loop_passes)
        by_pass = payload.get("by_pass") if isinstance(payload, dict) else None
        if isinstance(by_pass, dict) and str(num_passes) in by_pass:
            raw_st = dict(by_pass[str(num_passes)])
            if "theta_lambda" not in raw_st:
                shared_lam = payload.get("theta_lambda")
                if shared_lam is None and isinstance(payload.get("attnres_2d_state"), dict):
                    shared_lam = payload["attnres_2d_state"].get("theta_lambda")
                if shared_lam is not None:
                    raw_st["theta_lambda"] = shared_lam
        else:
            raw_st = payload["attnres_2d_state"] if ("attnres_2d_state" in payload) else payload
        mode = str(payload.get("mode", "attnres_2d"))
        if mode == "std" or not raw_st or "g_h_core_att" not in raw_st:
            self._loop2d_enabled = False
            self._loop2d_has_ws = False
            return
        is_grid = mode == "attnres_2d_grid"
        st = _adapt_extra_state_for_passes(raw_st, num_passes, is_grid=is_grid)
        d = int(self.hidden_size)
        core = self.loop_core
        core_len = len(core)
        post_len = len(self.layers) - core.stop
        try:
            self._l2d_max_num_seqs = int(get_current_vllm_config().scheduler_config.max_num_seqs)
        except Exception:
            self._l2d_max_num_seqs = 1024
        carry_cut = os.environ.get("LOOP2D_CARRY_CUT", "").strip() == "1"
        skip_ws = os.environ.get("LOOP2D_SKIP_WS", "").strip() == "1"
        has_by_pass_ws = isinstance(by_pass, dict) and str(num_passes) in by_pass
        ws_max_p = int(os.environ.get("LOOP2D_WS_MAX_PASSES", "99" if has_by_pass_ws else "2"))
        if num_passes > ws_max_p:
            skip_ws = True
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
        )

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

        pre_att = st.get("g_h_pre_att")
        pre_mlp = st.get("g_h_pre_mlp")
        core_mlp = st.get("g_h_core_mlp")
        post_att = st.get("g_h_post_att")
        post_mlp = st.get("g_h_post_mlp")
        for i in range(1, core.start):
            nq = self.attn_res.attn_queries[i - 1].shape[0]
            self._l2d_gh_attn[(i, 0)] = _reg_gate_or_none(f"_l2d_pre_att_{i}", pre_att[i - 1].expand(nq)) if pre_att is not None else None
        for i in range(core.start):
            self._l2d_gh_mlp[(i, 0)] = _reg_gate_or_none(f"_l2d_pre_mlp_{i}", pre_mlp[i].expand(1)) if pre_mlp is not None else None

        for loc_idx, i in enumerate(core):
            nq = self.attn_res.attn_queries[i - 1].shape[0]
            if self._loop2d_has_ws:
                self._l2d_gh_msg0_pool.append(_reg_gate_or_none(f"_l2d_msg0p_{loc_idx}", st["g_h_msg0_pool"][loc_idx].view(4)))
                self._l2d_gh_msg0_tanh.append(_reg_gate_or_none(f"_l2d_msg0t_{loc_idx}", torch.tanh(st["g_h_msg0"][loc_idx].float()).view(4)))
            for p in range(num_passes):
                self._l2d_gh_attn[(i, p)] = _reg_gate_or_none(f"_l2d_c_att_{loc_idx}_{p}", st["g_h_core_att"][loc_idx, p].expand(nq))
                self._l2d_gh_mlp[(i, p)] = _reg_gate_or_none(f"_l2d_c_mlp_{loc_idx}_{p}", core_mlp[loc_idx, p].expand(1)) if core_mlp is not None else None
                if p > 0 and "g_h_msg_pool" in st:
                    self._l2d_gh_msg_pool[(loc_idx, p)] = _reg_gate_or_none(
                        f"_l2d_msgp_{loc_idx}_{p}", st["g_h_msg_pool"][loc_idx, p - 1].view(4)
                    )

        self._l2d_all_msg_queries = _reg_vec(
            "_l2d_msgq_all", torch.cat([self.message_queries[idx] for idx in range(core_len)], dim=0)
        )
        if self._loop2d_has_ws:
            self._l2d_all_msg0_pool = _reg_gate_or_none(
                "_l2d_msg0p_all", torch.cat([st["g_h_msg0_pool"][idx].view(4) for idx in range(core_len)], dim=0)
            )
        else:
            self._l2d_all_msg0_pool = None
        self._l2d_all_msg_pool_by_pass: dict[int, torch.Tensor | None] = {}
        if "g_h_msg_pool" in st:
            for p in range(1, num_passes):
                self._l2d_all_msg_pool_by_pass[p] = _reg_gate_or_none(
                    f"_l2d_msgp_all_{p}",
                    torch.cat([st["g_h_msg_pool"][idx, p - 1].view(4) for idx in range(core_len)], dim=0),
                )

        for post_i, i in enumerate(range(core.stop, len(self.layers))):
            nq = self.attn_res.attn_queries[i - 1].shape[0]
            self._l2d_gh_attn[(i, 0)] = _reg_gate_or_none(f"_l2d_post_att_{post_i}", post_att[post_i].expand(nq)) if post_att is not None else None
            self._l2d_gh_mlp[(i, 0)] = _reg_gate_or_none(f"_l2d_post_mlp_{post_i}", post_mlp[post_i].expand(1)) if post_mlp is not None else None

        self._l2d_gh_final = _reg_gate_or_none("_l2d_final", st["g_h_final"].expand(1)) if "g_h_final" in st else None
        if "theta_lambda" in st and not bool(payload.get("fixed_lambda", False)):
            lam_val = torch.sigmoid(st["theta_lambda"].float())
        else:
            base_lam = torch.linspace(0.25, 0.95, d, dtype=torch.float32)
            lam_val = base_lam.unsqueeze(0).expand(num_passes, -1).contiguous() if is_grid else base_lam
        self._l2d_lam = _reg_vec("_l2d_lam_sig", lam_val)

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

    def _conv_caches_and_meta_6(self: Any) -> tuple[tuple[torch.Tensor, ...], tuple[Any, ...]]:
        o0 = self.layers[0].conv_state
        o1 = self.layers[1].conv_state
        if self._loop2d_has_ws or getattr(self, "_loop2d_is_grid", False):
            owners = (
                o0,
                o1,
                self.layers[2].conv_state,
                self.layers[3].conv_state,
                self.layers[4].conv_state,
                self.layers[5].conv_state,
            )
        else:
            owners = (o0, o1, o0, o0, o0, o0)
        caches = tuple(o.kv_cache for o in owners)
        metas = tuple(conv_metadata(o) for o in owners)
        assert all(m is not None for m in metas)
        return caches, metas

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
        (c0, c1, c2, c3, c4, c5), (m0, m1, m2, m3, m4, m5) = _conv_caches_and_meta_6(self)
        _read_carry_fused_kernel[(num_tokens, num_vecs * 2)](
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            m0.block_table,
            m1.block_table,
            m2.block_table,
            m3.block_table,
            m4.block_table,
            m5.block_table,
            m0.slot_mapping,
            m1.slot_mapping,
            m2.slot_mapping,
            m3.slot_mapping,
            m4.slot_mapping,
            m5.slot_mapping,
            positions,
            m0.seq_idx,
            m0.query_start,
            state,
            c0.stride(0),
            c0.stride(1),
            c0.stride(2),
            m0.block_table.stride(0),
            m1.block_table.stride(0),
            m2.block_table.stride(0),
            m3.block_table.stride(0),
            m4.block_table.stride(0),
            m5.block_table.stride(0),
            m0.block_table.shape[1],
            m1.block_table.shape[1],
            m2.block_table.shape[1],
            m3.block_table.shape[1],
            m4.block_table.shape[1],
            m5.block_table.shape[1],
            c0.shape[2],
            state.stride(0),
            state.stride(1),
            USED_END=self._l2d_used_end,
            CHUNK_PER_HEAD=self._l2d_chunk_per_head,
            HALF_D=half_d,
            BLOCK=blk_pow2,
            HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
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
        (c0, c1, c2, c3, c4, c5), (m0, m1, m2, m3, m4, m5) = _conv_caches_and_meta_6(self)
        _write_carry_fused_kernel[(num_tokens, num_vecs * 2)](
            state,
            c0,
            c1,
            c2,
            c3,
            c4,
            c5,
            m0.slot_mapping,
            m1.slot_mapping,
            m2.slot_mapping,
            m3.slot_mapping,
            m4.slot_mapping,
            m5.slot_mapping,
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
            HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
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
        (c0, c1, c2, c3, c4, c5), (m0, m1, m2, m3, m4, m5) = _conv_caches_and_meta_6(self)
        _update_and_write_decode_static_kernel[(num_tokens, 1)](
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
            m0.slot_mapping,
            m1.slot_mapping,
            m2.slot_mapping,
            m3.slot_mapping,
            m4.slot_mapping,
            m5.slot_mapping,
            0,
            0,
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
            HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
            num_warps=8,
            enable_fp_fusion=False,
            launch_pdl=True,
        )

    def _update_carry_decode(self: Any, h_prev: torch.Tensor, write_sig: torch.Tensor) -> torch.Tensor:
        eps = self.config.rms_norm_eps
        u_hat = write_sig * torch.rsqrt(write_sig.square().mean(dim=-1, keepdim=True) + eps)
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
        max_seqs = getattr(self, "_l2d_max_num_seqs", 1024)
        num_reqs = max(1, int(query_start_loc.shape[0]) - 1, min(num_tokens, max_seqs))
        u_hat = (write_sig * torch.rsqrt(write_sig.square().mean(dim=-1, keepdim=True) + eps)).contiguous()
        h_out = torch.zeros((num_tokens, d), dtype=torch.bfloat16, device=write_sig.device)
        h_shift = torch.zeros((num_tokens, d), dtype=torch.bfloat16, device=write_sig.device)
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

    def _sconv_and_attn_res_2d(
        self: Any,
        sconv_mod: Any,
        x: torch.Tensor,
        positions: torch.Tensor,
        conv_out: torch.Tensor,
        owner: Any,
        stack_slice: torch.Tensor,
        last_if_addend: torch.Tensor | None,
        next_query: torch.Tensor,
        next_norm: nn.Module | None,
        next_h_carry: torch.Tensor,
        next_gh: torch.Tensor | None,
        addend: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        compute_next: bool = True,
    ) -> torch.Tensor | None:
        if not compute_next:
            sconv_mod(x, positions, addend=addend, residual=residual, out=conv_out, owner=owner)
            return None
        num_tokens, d = conv_out.shape
        conv_w = sconv_mod.conv_weight if not sconv_mod.dynamic else None
        norm_ok = (next_norm is None) or (next_norm.weight.shape == next_query.shape and next_norm.weight.is_contiguous())
        bufs_ok = (
            num_tokens > 0
            and conv_out.is_contiguous()
            and stack_slice.shape[0] > 0
            and stack_slice.stride(1) == d
            and stack_slice.stride(2) == 1
            and next_query.is_contiguous()
            and norm_ok
            and (conv_w is not None and conv_w.shape == (d, 4) and conv_w.is_contiguous())
            and (addend is None or (addend.is_contiguous() and addend.shape == conv_out.shape))
            and (residual is None or (addend is not None and residual.is_contiguous() and residual.shape == conv_out.shape))
            and (last_if_addend is None or (last_if_addend.is_contiguous() and last_if_addend.shape == conv_out.shape))
        )
        if (next_gh is None) and self.normalize_values and bufs_ok and x.dtype == torch.bfloat16:
            x_c = x if x.is_contiguous() else x.contiguous()
            return sconv_mod.conv_mix(
                x_c,
                positions,
                conv_out,
                stack_slice,
                last_if_addend,
                next_query,
                next_norm,
                addend=addend,
                residual=residual,
                owner=owner,
            )
        m = conv_metadata(owner)
        num_stack = int(stack_slice.shape[0])
        if (
            bufs_ok
            and num_tokens <= 4
            and int(next_query.shape[0]) == 1
            and num_stack <= 16
            and m is not None
            and x.stride(1) == 1
            and (next_gh is None or next_h_carry.is_contiguous())
        ):
            stream_off, stream_w = owner.stream_ranges[sconv_mod.stream]
            cache = owner.kv_cache
            if cache.stride(3) == 1:
                apply_norm = next_norm is not None
                out_dtype = conv_out.dtype if apply_norm else torch.float32
                out = torch.empty((1, num_tokens, d), dtype=out_dtype, device=conv_out.device)
                has_carry = next_gh is not None
                conv_is_addend = last_if_addend is not None
                _sconv_attn_res_2d_kernel[(num_tokens,)](
                    x,
                    cache,
                    conv_w,
                    conv_out,
                    residual if residual is not None else conv_out,
                    addend if addend is not None else conv_out,
                    positions,
                    m.seq_idx,
                    m.slot_mapping,
                    m.block_table,
                    m.query_start,
                    stack_slice,
                    last_if_addend if conv_is_addend else conv_out,
                    next_h_carry if has_carry else conv_out,
                    next_gh if has_carry else next_query[:, 0],
                    next_query,
                    next_norm.weight if apply_norm else next_query,
                    out,
                    x.stride(0),
                    cache.stride(0),
                    cache.stride(1),
                    cache.stride(2),
                    conv_w.stride(0),
                    conv_w.stride(1),
                    m.block_table.stride(0),
                    m.block_table.shape[1],
                    cache.shape[2],
                    5.0 ** -0.5,
                    stack_slice.stride(0),
                    num_tokens,
                    1e-6,
                    0.0 if next_norm is None else next_norm.eps,
                    float(math.log(num_stack + 1)),
                    STREAM_OFF=stream_off,
                    STREAM_W=stream_w,
                    H_CACHE=cache.shape[1],
                    D=d,
                    HAS_RES=residual is not None,
                    HAS_ADDEND=addend is not None,
                    CONV_IS_ADDEND=conv_is_addend,
                    N_STACK=num_stack,
                    HAS_CARRY=has_carry,
                    NORMALIZE=self.normalize_values,
                    APPLY_NORM=apply_norm,
                    BLOCK_N=triton.next_power_of_2(num_stack + 1),
                    BLOCK_D=triton.next_power_of_2(d),
                    HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                    num_warps=8,
                    enable_fp_fusion=False,
                    launch_pdl=True,
                )
                return out
        sconv_mod(x, positions, addend=addend, residual=residual, out=conv_out, owner=owner)
        return attn_res_2d(
            stack_slice,
            last_if_addend if last_if_addend is not None else conv_out,
            conv_out if last_if_addend is not None else None,
            next_query,
            None if next_norm is None else next_norm.weight,
            0.0 if next_norm is None else next_norm.eps,
            self.normalize_values,
            h_carry=next_h_carry,
            gamma_h=next_gh,
        )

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
        compute_next: bool = True,
    ) -> tuple[int, torch.Tensor | None]:
        layer = self.layers[i]
        partial = stack[num_blocks]
        owner = layer.conv_states[pass_idx]
        core = self.loop_core
        in_core = i in core
        loc_idx = i - core.start
        messages = None
        ws_messages = None
        use_ws = (
            (bank is None)
            and in_core
            and (ws_bank is not None)
            and (self._l2d_gh_msg0_tanh[loc_idx] is not None)
        )

        attn_inputs: Sequence[torch.Tensor]
        if bank is not None:
            if _USE_SM90_PDL_BLEND and bank.ndim == 4:
                messages = bank[loc_idx]
            else:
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
            if _USE_SM90_PDL_BLEND and ws_bank.ndim == 4:
                ws_messages = ws_bank[loc_idx]
            else:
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
        mlp_norm = None if (messages is not None or use_ws) else layer.mlp_norm
        mlp_in = _sconv_and_attn_res_2d(
            self,
            layer.attn_sconv,
            attn_reduced,
            positions,
            attn_out,
            owner,
            stack[: num_blocks + first],
            None if first else partial,
            self.attn_res.mlp_queries[i],
            mlp_norm,
            h_carry,
            self._l2d_gh_mlp[(i, pass_idx)],
        )
        assert mlp_in is not None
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
        outputs = _sconv_and_attn_res_2d(
            self,
            layer.mlp_sconv,
            mlp_y,
            positions,
            stack[num_blocks],
            owner,
            stack[:num_blocks],
            None,
            next_query,
            next_norm,
            next_h_carry,
            next_gh,
            addend=attn_out,
            residual=residual,
            compute_next=compute_next,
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
        saved_prelude: tuple[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        core = self.loop_core
        num_passes = self.config.num_loop_passes
        is_grid = bool(getattr(self, "_loop2d_is_grid", False) and h_carry.ndim == 3)
        n_tracks = int(h_carry.shape[0]) if is_grid else 1

        def _hc_for_visit(li: int, lp: int) -> torch.Tensor:
            if not is_grid:
                return h_carry
            if li < core.start:
                return h_carry[0]
            if li in core:
                return h_carry[min(lp, n_tracks - 1)]
            return h_carry[n_tracks - 1]

        n_tok_v, d_v = inputs_embeds.shape
        grid_ends: torch.Tensor | None = (
            inputs_embeds.new_empty((n_tracks, n_tok_v, d_v)) if is_grid else None
        )
        any_ws_active = bool(getattr(self, "_loop2d_has_ws", False)) and any(
            g is not None for g in self._l2d_gh_msg0_tanh
        )
        ws_arg_pass0 = ws_bank if any_ws_active else None
        if _USE_SM90_PDL_BLEND and (ws_arg_pass0 is not None) and n_tok_v <= 4:
            ws_arg_pass0 = attn_res_2d(
                ws_arg_pass0[:1],
                ws_arg_pass0[1],
                None,
                self._l2d_all_msg_queries,
                None,
                0.0,
                True,
                h_carry=_hc_for_visit(core.start, 0),
                gamma_h=self._l2d_all_msg0_pool,
            ).view(len(core), 4, n_tok_v, d_v)

        bank: torch.Tensor | None = None
        core_end_partial: torch.Tensor | None = None
        ws_out: torch.Tensor | None = None
        aux_hidden_states: list[torch.Tensor] = []

        if saved_prelude is None:
            stack[0].copy_(inputs_embeds)
            num_blocks = 0
            inputs: torch.Tensor | None = None
            prelude_blocks: int | None = None
            prelude_partial: torch.Tensor | None = None
            start_visit = 0
        else:
            prelude_blocks, prelude_partial = saved_prelude
            num_blocks = prelude_blocks
            stack[num_blocks].copy_(prelude_partial)
            core0_uses_ws = (ws_arg_pass0 is not None) and (self._l2d_gh_msg0_tanh[0] is not None)
            core0_norm = None if core0_uses_ws else self.layers[core.start].attn_norm
            inputs = attn_res_2d(
                stack[:num_blocks],
                prelude_partial,
                None,
                self.attn_res.attn_queries[core.start - 1],
                None if core0_norm is None else core0_norm.weight,
                0.0 if core0_norm is None else core0_norm.eps,
                self.normalize_values,
                h_carry=_hc_for_visit(core.start, 0),
                gamma_h=self._l2d_gh_attn[(core.start, 0)],
            )
            start_visit = core.start

        eff_visits = visits if include_coda else [v for v in visits if v[0] < core.stop]
        for visit in range(start_visit, len(eff_visits)):
            i, pass_idx = eff_visits[visit]
            looped = pass_idx > 0
            cur_hc = _hc_for_visit(i, pass_idx)
            if i == core.start and not looped:
                if saved_prelude is None:
                    prelude_blocks = num_blocks
                    prelude_partial = (
                        stack[num_blocks].clone()
                        if (num_passes > 1 or clone_ws or is_grid)
                        else stack[num_blocks]
                    )
            elif i == core.start:
                assert prelude_blocks is not None and prelude_partial is not None
                if _USE_SM90_PDL_BLEND and n_tok_v <= 4:
                    raw_bank = stack[prelude_blocks + 1 : num_blocks + 1]
                    bank = attn_res_2d(
                        raw_bank[:1],
                        raw_bank[1],
                        None,
                        self._l2d_all_msg_queries,
                        None,
                        0.0,
                        True,
                        h_carry=cur_hc,
                        gamma_h=self._l2d_all_msg_pool_by_pass.get(pass_idx),
                    ).view(len(core), 4, n_tok_v, d_v)
                else:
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

            compute_next = not (i == core.stop - 1 and pass_idx < num_passes - 1)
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
                next_uses_ws = (
                    (ws_arg_pass0 is not None)
                    and (next_i in core)
                    and (self._l2d_gh_msg0_tanh[next_i - core.start] is not None)
                )
                next_uses_blend = (next_pass > 0) or next_uses_ws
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
                ws_arg_pass0,
                ws_valid_or_pos,
                use_pos_valid,
                cur_hc,
                next_hc,
                next_query,
                next_norm,
                next_gh,
                positions,
                tau,
                compute_next=compute_next,
            )

            if i == core.stop - 1:
                if is_grid and grid_ends is not None and pass_idx < n_tracks:
                    grid_ends[pass_idx].copy_(stack[num_blocks])
                if pass_idx == num_passes - 1:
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
        if not getattr(self, "_l2d_msgq_synced", False):
            if hasattr(self, "_l2d_all_msg_queries"):
                self._l2d_all_msg_queries.copy_(
                    torch.cat([self.message_queries[idx] for idx in range(len(self.loop_core))], dim=0)
                )
            self._l2d_msgq_synced = True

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

        fwd_ctx = get_forward_context()
        attn_md_dict = fwd_ctx.attn_metadata
        layer0_name, _ = self.layers[0].attn._pass_cache(0)
        md0 = cast(Inkling2AttentionMetadata, attn_md_dict[layer0_name]) if isinstance(attn_md_dict, dict) else None
        cg_mode = getattr(fwd_ctx, "cudagraph_runtime_mode", None)
        is_piecewise_cg = (cg_mode is not None) and (getattr(cg_mode, "name", "") == "PIECEWISE")
        is_multi_token = ((md0 is not None) and (md0.max_query_len > 1)) or (
            is_piecewise_cg and num_tokens > 1
        )

        if not is_multi_token:
            # Fast O(1) CUDAGraph-safe 1-token decode path (+0 CPU syncs, +0 B extra KV, 2 fused Triton launches)
            is_grid = bool(getattr(self, "_loop2d_is_grid", False))
            prev_state = _read_state_from_conv_padding(self, positions, num_tokens)
            h_carry = prev_state if is_grid else prev_state[0]
            ws_bank = prev_state[1:3] if self._loop2d_has_ws else None
            ws_valid_dec = (
                (ws_bank.float().square().mean(dim=(0, 2)) > 1e-12).to(torch.float32)
                if ws_bank is not None
                else None
            )
            out, aux_hs, core_end_p, pre_p, ws_out, grid_ends = _run_visits_2d(
                self,
                visits,
                stack,
                inputs_embeds,
                positions,
                tau,
                h_carry,
                ws_bank,
                ws_valid_dec,
                False,
                include_coda=True,
                clone_ws=False,
            )
            if is_grid:
                assert grid_ends is not None
                if num_tokens > 0:
                    (c0, c1, c2, c3, c4, c5), (m0, m1, m2, m3, m4, m5) = _conv_caches_and_meta_6(self)
                    blk_h = triton.next_power_of_2(self._l2d_half_d)
                    _update_and_write_decode_static_kernel[(num_tokens, int(prev_state.shape[0]))](
                        grid_ends,
                        pre_p,
                        prev_state,
                        self._l2d_lam,
                        grid_ends,
                        grid_ends,
                        c0,
                        c1,
                        c2,
                        c3,
                        c4,
                        c5,
                        m0.slot_mapping,
                        m1.slot_mapping,
                        m2.slot_mapping,
                        m3.slot_mapping,
                        m4.slot_mapping,
                        m5.slot_mapping,
                        grid_ends.stride(0),
                        prev_state.stride(0),
                        c0.stride(0),
                        c0.stride(1),
                        c0.stride(2),
                        c0.shape[2],
                        self.config.rms_norm_eps,
                        HAS_WS=False,
                        D=self.hidden_size,
                        HALF_D=self._l2d_half_d,
                        USED_END=self._l2d_used_end,
                        CHUNK_PER_HEAD=self._l2d_chunk_per_head,
                        BLOCK_HALF=blk_h,
                        HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                        num_warps=8,
                        enable_fp_fusion=False,
                        launch_pdl=True,
                    )
            else:
                _update_and_write_decode_static(self, core_end_p, pre_p, h_carry, ws_out, num_tokens)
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

        default_pf = "2" if self._loop2d_has_ws else "1"
        jacobi_passes = int(os.environ.get("LOOP2D_PREFILL_PASSES", default_pf))
        all_pre_zero = all(
            self._l2d_gh_attn.get((i, 0)) is None for i in range(1, core.start)
        ) and all(
            self._l2d_gh_mlp.get((i, 0)) is None for i in range(core.start)
        )
        can_skip_prelude = bool(
            core.start > 0
            and all_pre_zero
            and not any(v < core.start for v in self.aux_hidden_state_layers)
        )
        prelude_blocks_const = sum(1 for ii in range(core.start) if ii % self.block_size == 0)
        saved_prelude: tuple[int, torch.Tensor] | None = None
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
                saved_prelude=saved_prelude if (kp > 0 and can_skip_prelude) else None,
            )
            if kp == 0 and can_skip_prelude:
                saved_prelude = (prelude_blocks_const, pre_p)
            if is_grid:
                n_tr = int(init_state.shape[0])
                ho_list, hn_list = [], []
                block_a = triton.next_power_of_2(self.hidden_size + 1) // 2
                block_b = max(triton.next_power_of_2(self.hidden_size - block_a), 16)
                max_seqs = getattr(self, "_l2d_max_num_seqs", 1024)
                num_reqs = max(1, int(qsl_gpu.shape[0]) - 1, min(num_tokens, max_seqs))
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
        # Match vllm.models.inkling2.nvidia.ops.sconv._conv: write every valid slot (slot_mapping >= 0)
        # so Automatic Prefix Caching (APC) blocks retain exact H_t while SlidingWindowManager skips slot < 0.
        next_state = (
            h_out_final
            if is_grid
            else (
                torch.stack((h_out_final, ws_out_final[0], ws_out_final[1]), dim=0)
                if (self._loop2d_has_ws and ws_out_final is not None)
                else h_out_final.unsqueeze(0)
            )
        )
        _write_state_to_conv_padding(self, next_state, num_tokens, write_mask=None)
        if self.aux_hidden_state_layers:
            return out_final, [*aux_final, out_final]
        return out_final

    orig_pwal = ink_loop.Inkling2LoopModel.process_weights_after_loading

    def patched_pwal(self: Any) -> None:
        orig_pwal(self)
        if getattr(self, "_loop2d_enabled", False) and hasattr(self, "_l2d_all_msg_queries"):
            self._l2d_all_msg_queries.copy_(
                torch.cat([self.message_queries[idx] for idx in range(len(self.loop_core))], dim=0)
            )

    ink_loop.Inkling2LoopModel.__init__ = patched_init
    ink_loop.Inkling2LoopModel.process_weights_after_loading = patched_pwal
    ink_loop.Inkling2LoopModel.forward = patched_forward
    _PLUGIN_REGISTERED = True
    return True
