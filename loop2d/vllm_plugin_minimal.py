"""Ultra-Minimal Official Day-0 vLLM Plugin for Loop-2D (`< 485` lines).

By applying Occam's Razor across the entire Loop-2D stack:
  1. Unified 1-Vector Carry (`1 x D` H_{t-1} for ALL P = 1, 2, 3..5 -- zero `ws_state`, zero 3-track Grid),
     stored in unused head-padding channels of `layers[0..1].conv_state` (+0 B extra VRAM).
  2. Core-Only `[L/4, 3L/4]` Read Gates (12-24 scalars at P=1,2; 36 scalars = 144 B at P=3):
     Prelude `[0, L/4)`, Postlude `[3L/4, L)`, Core MLP, and cross-pass Message pools ALL run
     at `has_carry = False` (direct Stock `ink_loop.attn_res` fast path), and `pass > 0` uses Stock `layer.blend`.
  3. Single-Pass Prefill (`K = 1` default, configurable via `LOOP2D_PREFILL_PASSES`):
     runs a single pass (`~3.8x` faster TTFT) and scans `H_t` across prompt tokens in one 20us Triton kernel.
"""
from __future__ import annotations

import inspect
import math
import os
from pathlib import Path
from typing import Any, Sequence, cast

import torch
from torch import nn

_PLUGIN_REGISTERED = False
_ACTIVE_STATUS: dict[str, Any] = {}


def active_status() -> dict[str, Any]:
    return dict(_ACTIVE_STATUS)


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
    """Register Ultra-Minimal 1-Vector Core-Only Loop-2D patch on `Inkling2LoopModel`."""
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
        from vllm.models.inkling2.nvidia.ops.norm import rsqrt
        from vllm.models.inkling2.nvidia.sconv import conv_metadata
        from vllm.triton_utils import tl, tldevice, triton
    except Exception:
        return False

    _HAS_GDC_LAUNCH = hasattr(getattr(getattr(tl, "extra", None), "cuda", None), "gdc_launch_dependents")
    _cand_ar = getattr(ink_loop, "attn_res", None)
    _orig_attn_res = (
        _cand_ar
        if (_cand_ar is not None and len(inspect.signature(_cand_ar).parameters) in (7, 8))
        else None
    )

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
    def _sconv_attn_res_2d_kernel(
        XPtr, CachePtr, ConvWPtr, ConvOutPtr, ResPtr, AddendPtr,
        PosPtr, SeqIdxPtr, SlotPtr, BTPtr, QStartPtr,
        Stack, Last, HPrev, GammaH, QueryPtr, NormW, Out,
        stride_x, stride_c_blk, stride_c_h, stride_c_n, stride_w0, stride_w1,
        stride_bt, max_blocks, N, conv_scale, stride_s, T, eps, norm_eps, LOG_NV,
        STREAM_OFF: tl.constexpr, STREAM_W: tl.constexpr, H_CACHE: tl.constexpr,
        D: tl.constexpr, HAS_RES: tl.constexpr, HAS_ADDEND: tl.constexpr,
        CONV_IS_ADDEND: tl.constexpr, N_STACK: tl.constexpr, HAS_CARRY: tl.constexpr,
        NORMALIZE: tl.constexpr, APPLY_NORM: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, HAS_GDC_LAUNCH: tl.constexpr,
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

    def _sconv_and_attn_res_min(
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
        h_carry: torch.Tensor,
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
                x_c, positions, conv_out, stack_slice, last_if_addend,
                next_query, next_norm, addend=addend, residual=residual, owner=owner,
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
            and (next_gh is None or h_carry.is_contiguous())
        ):
            stream_off, stream_w = owner.stream_ranges[sconv_mod.stream]
            cache = owner.kv_cache
            if cache.stride(3) == 1:
                apply_norm = next_norm is not None
                out = torch.empty((1, num_tokens, d), dtype=(conv_out.dtype if apply_norm else torch.float32), device=conv_out.device)
                has_carry = next_gh is not None
                conv_is_addend = last_if_addend is not None
                _sconv_attn_res_2d_kernel[(num_tokens,)](
                    x, cache, conv_w, conv_out,
                    residual if residual is not None else conv_out,
                    addend if addend is not None else conv_out,
                    positions, m.seq_idx, m.slot_mapping, m.block_table, m.query_start,
                    stack_slice,
                    last_if_addend if conv_is_addend else conv_out,
                    h_carry if has_carry else conv_out,
                    next_gh if has_carry else next_query[:, 0],
                    next_query,
                    next_norm.weight if apply_norm else next_query,
                    out,
                    x.stride(0), cache.stride(0), cache.stride(1), cache.stride(2),
                    conv_w.stride(0), conv_w.stride(1),
                    m.block_table.stride(0), m.block_table.shape[1], cache.shape[2],
                    5.0 ** -0.5, stack_slice.stride(0), num_tokens, 1e-6,
                    0.0 if next_norm is None else next_norm.eps,
                    float(math.log(num_stack + 1)),
                    STREAM_OFF=stream_off, STREAM_W=stream_w, H_CACHE=cache.shape[1],
                    D=d, HAS_RES=residual is not None, HAS_ADDEND=addend is not None,
                    CONV_IS_ADDEND=conv_is_addend, N_STACK=num_stack, HAS_CARRY=has_carry,
                    NORMALIZE=self.normalize_values, APPLY_NORM=apply_norm,
                    BLOCK_N=triton.next_power_of_2(num_stack + 1),
                    BLOCK_D=triton.next_power_of_2(d),
                    HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                    num_warps=8, enable_fp_fusion=False, launch_pdl=True,
                )
                return out
        sconv_mod(x, positions, addend=addend, residual=residual, out=conv_out, owner=owner)
        return attn_res_2d_min(
            stack_slice,
            last_if_addend if last_if_addend is not None else conv_out,
            conv_out if last_if_addend is not None else None,
            next_query,
            None if next_norm is None else next_norm.weight,
            0.0 if next_norm is None else next_norm.eps,
            self.normalize_values,
            h_carry=h_carry,
            gamma_h=next_gh,
        )

    @triton.jit
    def _attn_res_2d_row_kernel(
        Stack, Last, Addend, HPrev, GammaH, Queries, NormW, Out,
        stride_s, T, eps, norm_eps, LOG_NV,
        D: tl.constexpr, N_STACK: tl.constexpr, HAS_ADDEND: tl.constexpr,
        HAS_CARRY: tl.constexpr, NORMALIZE: tl.constexpr, APPLY_NORM: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, HAS_GDC_LAUNCH: tl.constexpr,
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
            ratio_h = tldevice.exp(tl.minimum(tl.maximum(logit_h - ref_v, -15.0), 15.0)) * valid_h
            gh = tl.load(GammaH + qid).to(tl.float32)
            inv_denom = tl.div_rn(1.0, 1.0 + tl.abs(gh) * ratio_h)
            acc = acc * inv_denom + (gh * ratio_h * inv_denom * h_rstd) * hv

        out = Out + qid * T * D + row_off
        if APPLY_NORM:
            out_rstd = rsqrt(tl.div_rn(tl.sum(acc * acc), D) + norm_eps)
            w = tl.load(NormW + q_off + cols, mask, other=0).to(tl.float32)
            acc = acc * out_rstd * w
        tl.store(out + cols, acc.to(Out.dtype.element_ty), mask)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    def attn_res_2d_min(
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
            return _orig_attn_res(stack, last, addend, queries, norm_weight, norm_eps, normalize_values)
        num_tokens, d = last.shape
        num_stack = stack.shape[0]
        num_q = queries.shape[0]
        apply_norm = norm_weight is not None
        out = torch.empty((num_q, num_tokens, d), dtype=(last.dtype if apply_norm else torch.float32), device=last.device)
        _attn_res_2d_row_kernel[(num_tokens, num_q)](
            stack, last, addend,
            h_carry if has_carry else last,
            gamma_h if has_carry else queries[:, 0],
            queries,
            norm_weight if apply_norm else queries,
            out,
            stack.stride(0), num_tokens, eps, norm_eps, float(math.log(num_stack + 1)),
            D=d, N_STACK=num_stack, HAS_ADDEND=addend is not None,
            HAS_CARRY=has_carry, NORMALIZE=normalize_values, APPLY_NORM=apply_norm,
            BLOCK_N=triton.next_power_of_2(num_stack + 1),
            BLOCK_D=triton.next_power_of_2(d),
            HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
            num_warps=8, enable_fp_fusion=False, launch_pdl=True,
        )
        return out

    @triton.jit
    def _read_1vec_kernel(
        Cache0, Cache1, BT0, BT1, Slot0, Slot1, PosPtr, SeqIdxPtr, QStartPtr, OutPtr,
        stride_c_blk, stride_c_h, stride_c_n, stride_bt0, stride_bt1, max_blk0, max_blk1, N, stride_out_t,
        USED_END: tl.constexpr, CHUNK_PER_HEAD: tl.constexpr, HALF_D: tl.constexpr,
        BLOCK: tl.constexpr, HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        k = tl.program_id(1).to(tl.int64)
        c_ptr = Cache1 if k == 1 else Cache0
        bt_ptr = BT1 if k == 1 else BT0
        slot_ptr = Slot1 if k == 1 else Slot0
        stride_bt = stride_bt1 if k == 1 else stride_bt0
        max_blocks = max_blk1 if k == 1 else max_blk0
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
        col_off = blk * stride_c_blk + (safe_src % N) * stride_c_n + (c // CHUNK_PER_HEAD) * stride_c_h + USED_END + (c % CHUNK_PER_HEAD)
        val = tl.load(c_ptr + col_off, mask=mask & cached, other=0.0)
        tl.store(OutPtr + t * stride_out_t + k * HALF_D + c, val, mask=mask)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _write_1vec_kernel(
        InPtr, Cache0, Cache1, Slot0, Slot1, WriteMaskPtr,
        stride_in_t, stride_c_blk, stride_c_h, stride_c_n, N,
        HAS_WMASK: tl.constexpr, USED_END: tl.constexpr, CHUNK_PER_HEAD: tl.constexpr,
        HALF_D: tl.constexpr, BLOCK: tl.constexpr, HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        k = tl.program_id(1).to(tl.int64)
        c_ptr = Cache1 if k == 1 else Cache0
        slot_ptr = Slot1 if k == 1 else Slot0
        slot = tl.load(slot_ptr + t)
        valid = slot >= 0
        if HAS_WMASK:
            valid = valid & (tl.load(WriteMaskPtr + t) != 0)
        safe_slot = tl.maximum(slot, 0)
        c = tl.arange(0, BLOCK)
        mask = c < HALF_D
        val = tl.load(InPtr + t * stride_in_t + k * HALF_D + c, mask=mask, other=0.0)
        col_off = (safe_slot // N) * stride_c_blk + (safe_slot % N) * stride_c_n + (c // CHUNK_PER_HEAD) * stride_c_h + USED_END + (c % CHUNK_PER_HEAD)
        tl.store(c_ptr + col_off, val.to(Cache0.dtype.element_ty), mask=mask & valid)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _update_write_decode_1vec_kernel(
        CurPtr, PrePtr, HPrevPtr, LamPtr, Cache0, Cache1, Slot0, Slot1,
        stride_c_blk, stride_c_h, stride_c_n, N, eps,
        D: tl.constexpr, HALF_D: tl.constexpr, USED_END: tl.constexpr,
        CHUNK_PER_HEAD: tl.constexpr, BLOCK_HALF: tl.constexpr, HAS_GDC_LAUNCH: tl.constexpr,
    ):
        tl.extra.cuda.gdc_wait()
        t = tl.program_id(0).to(tl.int64)
        s0 = tl.load(Slot0 + t)
        s1 = tl.load(Slot1 + t)
        v0, v1 = s0 >= 0, s1 >= 0
        ss0, ss1 = tl.maximum(s0, 0), tl.maximum(s1, 0)
        c = tl.arange(0, BLOCK_HALF)
        mask = c < HALF_D
        da, db = c, HALF_D + c

        ua = tl.load(CurPtr + t * D + da, mask, other=0.0).to(tl.float32) - tl.load(PrePtr + t * D + da, mask, other=0.0).to(tl.float32)
        ub = tl.load(CurPtr + t * D + db, mask, other=0.0).to(tl.float32) - tl.load(PrePtr + t * D + db, mask, other=0.0).to(tl.float32)
        u_rstd = rsqrt(tl.fma(tl.sum(ua * ua) + tl.sum(ub * ub), 1.0 / D, eps))
        za = tl.load(LamPtr + da, mask, other=0.0).to(tl.float32) * tl.load(HPrevPtr + t * D + da, mask, other=0.0).to(tl.float32) + ua * u_rstd
        zb = tl.load(LamPtr + db, mask, other=0.0).to(tl.float32) * tl.load(HPrevPtr + t * D + db, mask, other=0.0).to(tl.float32) + ub * u_rstd
        z_rstd = rsqrt(tl.fma(tl.sum(za * za) + tl.sum(zb * zb), 1.0 / D, eps))

        head_off = (c // CHUNK_PER_HEAD) * stride_c_h + USED_END + (c % CHUNK_PER_HEAD)
        col0 = (ss0 // N) * stride_c_blk + (ss0 % N) * stride_c_n + head_off
        col1 = (ss1 // N) * stride_c_blk + (ss1 % N) * stride_c_n + head_off
        tl.store(Cache0 + col0, (za * z_rstd).to(Cache0.dtype.element_ty), mask=mask & v0)
        tl.store(Cache1 + col1, (zb * z_rstd).to(Cache1.dtype.element_ty), mask=mask & v1)
        if HAS_GDC_LAUNCH:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _scan_prefill_1vec_kernel(
        HInit, UHat, Lam, HOut, QueryStartLoc, PosPtr, num_tokens, eps,
        D: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        s = tl.load(QueryStartLoc + r).to(tl.int64)
        e = tl.minimum(tl.load(QueryStartLoc + r + 1).to(tl.int64), num_tokens)
        ln = e - s
        if (ln <= 0) | (s < 0) | (s >= num_tokens):
            return
        da, db = tl.arange(0, BLOCK_A), BLOCK_A + tl.arange(0, BLOCK_B)
        ma, mb = da < D, db < D
        lam_a = tl.load(Lam + da, ma, other=0.0).to(tl.float32)
        lam_b = tl.load(Lam + db, mb, other=0.0).to(tl.float32)
        ha = tl.load(HInit + s * D + da, ma, other=0.0).to(tl.float32)
        hb = tl.load(HInit + s * D + db, mb, other=0.0).to(tl.float32)
        for idx in tl.range(0, ln):
            t = s + idx
            if tl.load(PosPtr + t) == 0:
                ha = tl.zeros((BLOCK_A,), tl.float32)
                hb = tl.zeros((BLOCK_B,), tl.float32)
            ua = tl.load(UHat + t * D + da, ma, other=0.0).to(tl.float32)
            ub = tl.load(UHat + t * D + db, mb, other=0.0).to(tl.float32)
            za, zb = lam_a * ha + ua, lam_b * hb + ub
            rstd = rsqrt(tl.fma(tl.sum(za * za) + tl.sum(zb * zb), 1.0 / D, eps))
            ha, hb = za * rstd, zb * rstd
            tl.store(HOut + t * D + da, ha.to(HOut.dtype.element_ty), ma)
            tl.store(HOut + t * D + db, hb.to(HOut.dtype.element_ty), mb)

    orig_init = ink_loop.Inkling2LoopModel.__init__
    orig_forward = ink_loop.Inkling2LoopModel.forward

    def _init_min_buffers(self: Any, extra_path: Path) -> None:
        global _ACTIVE_STATUS
        payload = torch.load(extra_path, map_location="cpu", weights_only=False)
        num_passes = int(self.config.num_loop_passes)
        by_pass = payload.get("by_pass") if isinstance(payload, dict) else None
        if isinstance(by_pass, dict) and str(num_passes) in by_pass:
            st = dict(by_pass[str(num_passes)])
            if "theta_lambda" not in st:
                shared_lam = payload.get("theta_lambda")
                if shared_lam is None and isinstance(payload.get("attnres_2d_state"), dict):
                    shared_lam = payload["attnres_2d_state"].get("theta_lambda")
                if shared_lam is not None:
                    st["theta_lambda"] = shared_lam
        else:
            st = payload["attnres_2d_state"] if ("attnres_2d_state" in payload) else payload
        if str(payload.get("mode", "")) == "std" or not st or "g_h_core_att" not in st:
            self._loop2d_enabled = False
            return
        core = self.loop_core
        d = int(self.hidden_size)
        dev = self.middle_cycle_cross_pass_queries.device
        carry_cut = os.environ.get("LOOP2D_CARRY_CUT", "").strip() == "1"
        self._loop2d_enabled = not carry_cut

        def _reg_or_none(name: str, val: torch.Tensor) -> torch.Tensor | None:
            if float(val.detach().float().abs().max().item()) == 0.0:
                return None
            buf = val.detach().to(device=dev, dtype=torch.float32).contiguous()
            self.register_buffer(name, buf, persistent=False)
            return getattr(self, name)

        ca = st["g_h_core_att"].detach().float()
        if ca.shape[1] < num_passes:
            ca = torch.cat([ca, ca[:, -1:].expand(-1, num_passes - ca.shape[1])], dim=1)
        cm = st.get("g_h_core_mlp", torch.zeros_like(ca)).detach().float()
        if cm.shape[1] < num_passes:
            cm = torch.cat([cm, cm[:, -1:].expand(-1, num_passes - cm.shape[1])], dim=1)

        self._l2d_gh_attn: dict[tuple[int, int], torch.Tensor | None] = {}
        self._l2d_gh_mlp: dict[tuple[int, int], torch.Tensor | None] = {}
        for loc_idx, i in enumerate(core):
            nq = self.attn_res.attn_queries[i - 1].shape[0]
            for p in range(num_passes):
                self._l2d_gh_attn[(i, p)] = _reg_or_none(f"_l2d_ca_{loc_idx}_{p}", ca[loc_idx, p].expand(nq))
                self._l2d_gh_mlp[(i, p)] = _reg_or_none(f"_l2d_cm_{loc_idx}_{p}", cm[loc_idx, p].expand(1))

        if "theta_lambda" in st:
            tlam = st["theta_lambda"].detach().float()
            lam_1d = torch.sigmoid(tlam[-1] if tlam.ndim == 2 else tlam)
        else:
            lam_1d = torch.linspace(0.25, 0.95, d, dtype=torch.float32)
        self.register_buffer("_l2d_lam", lam_1d.to(device=dev, dtype=torch.float32).contiguous(), persistent=False)
        self.register_buffer(
            "_l2d_all_msg_q",
            torch.cat([q.detach() for q in self.message_queries], dim=0).to(device=dev, dtype=torch.float32).contiguous(),
            persistent=False,
        )

        owner0 = self.layers[0].conv_state
        self._l2d_used_end = int(sum(w for _, w in owner0.stream_ranges))
        self._l2d_half_d = d // 2
        self._l2d_chunk_per_head = self._l2d_half_d // owner0.num_kv_heads
        _ACTIVE_STATUS = {"active": True, "minimal_1vec_core_only": True, "num_loop_passes": num_passes, "extra_kv_bytes": 0}
        print(f"[loop2d.vllm_plugin_minimal] Activated Ultra-Minimal Loop-2D: {_ACTIVE_STATUS}", flush=True)

    def patched_init(self: Any, config: Any, quant_config: Any, prefix: str) -> None:
        orig_init(self, config, quant_config, prefix)
        self._loop2d_enabled = False
        model_path = None
        try:
            model_path = get_current_vllm_config().model_config.model
        except Exception:
            pass
        ep = _resolve_extra_path(model_path)
        if ep is not None:
            _init_min_buffers(self, ep)

    def patched_forward(self: Any, positions: torch.Tensor, inputs_embeds: torch.Tensor) -> Any:
        if not getattr(self, "_loop2d_enabled", False):
            return orig_forward(self, positions, inputs_embeds)
        if not getattr(self, "_l2d_msgq_synced", False):
            if hasattr(self, "_l2d_all_msg_q"):
                self._l2d_all_msg_q.copy_(torch.cat([q.detach() for q in self.message_queries], dim=0))
            self._l2d_msgq_synced = True
        m0 = conv_metadata(self.layers[0].conv_state)
        m1 = conv_metadata(self.layers[1].conv_state)
        if m0 is None or m1 is None:
            return orig_forward(self, positions, inputs_embeds)

        num_tokens, hidden = inputs_embeds.shape
        core = self.loop_core
        num_passes = self.config.num_loop_passes
        stack = inputs_embeds.new_empty((self._max_loop_blocks() + 1, num_tokens, hidden))
        tau = self._log_scaling_tau(positions)
        visits = [(i, 0) for i in range(core.start)] + [(i, p) for p in range(num_passes) for i in core] + [(i, 0) for i in range(core.stop, len(self.layers))]

        attn_md_dict = get_forward_context().attn_metadata
        layer0_name, _ = self.layers[0].attn._pass_cache(0)
        md0 = cast(Inkling2AttentionMetadata, attn_md_dict[layer0_name]) if isinstance(attn_md_dict, dict) else None
        is_multi_token = (md0 is not None) and (md0.max_query_len > 1)

        c0, c1 = self.layers[0].conv_state.kv_cache, self.layers[1].conv_state.kv_cache
        half_d, blk_h = self._l2d_half_d, triton.next_power_of_2(self._l2d_half_d)
        h_carry = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=positions.device)
        if num_tokens > 0:
            _read_1vec_kernel[(num_tokens, 2)](
                c0, c1, m0.block_table, m1.block_table, m0.slot_mapping, m1.slot_mapping,
                positions, m0.seq_idx, m0.query_start, h_carry,
                c0.stride(0), c0.stride(1), c0.stride(2),
                m0.block_table.stride(0), m1.block_table.stride(0),
                m0.block_table.shape[1], m1.block_table.shape[1],
                c0.shape[2], h_carry.stride(0),
                USED_END=self._l2d_used_end, CHUNK_PER_HEAD=self._l2d_chunk_per_head,
                HALF_D=half_d, BLOCK=blk_h, HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                num_warps=4, launch_pdl=True,
            )

        pf_passes = int(os.environ.get("LOOP2D_PREFILL_PASSES", "1")) if is_multi_token else 1
        toff = torch.arange(num_tokens, device=positions.device) if pf_passes > 1 else None
        same_req_prev = (
            ((m0.slot_mapping >= 0) & (toff > m0.query_start.to(torch.int64)) & (positions > 0))
            if (pf_passes > 1 and toff is not None)
            else None
        )
        idx_prev = (toff - 1).clamp_min(0) if (pf_passes > 1 and toff is not None) else None
        h_init = h_carry.clone() if pf_passes > 1 else h_carry
        all_pre_zero = all(
            self._l2d_gh_attn.get((i, 0)) is None for i in range(1, core.start)
        ) and all(
            self._l2d_gh_mlp.get((i, 0)) is None for i in range(core.start)
        )
        can_skip_prelude = bool(
            core.start > 0 and all_pre_zero and not any(v < core.start for v in self.aux_hidden_state_layers)
        )
        prelude_blocks_const = sum(1 for ii in range(core.start) if ii % self.block_size == 0)
        saved_prelude: tuple[int, torch.Tensor] | None = None
        out = core_end_partial = prelude_partial = h_out = None
        aux_hidden_states: list[torch.Tensor] = []

        for kp in range(pf_passes):
            is_last_kp = kp == (pf_passes - 1)
            eff_visits = visits if is_last_kp else [v for v in visits if v[0] < core.stop]
            pass_msgs = None
            aux_hidden_states = []
            skip_pre = (kp > 0) and can_skip_prelude and (saved_prelude is not None)
            if skip_pre:
                assert saved_prelude is not None
                prelude_blocks, prelude_partial = saved_prelude
                num_blocks = prelude_blocks
                stack[num_blocks].copy_(prelude_partial)
                inputs = attn_res_2d_min(
                    stack[:num_blocks], prelude_partial, None, self.attn_res.attn_queries[core.start - 1],
                    self.layers[core.start].attn_norm.weight, self.layers[core.start].attn_norm.eps,
                    self.normalize_values, h_carry=h_carry, gamma_h=self._l2d_gh_attn.get((core.start, 0)),
                )
                start_visit = core.start
            else:
                stack[0].copy_(inputs_embeds)
                num_blocks = 0
                inputs = prelude_blocks = prelude_partial = None
                start_visit = 0
            core_end_partial = None

            for visit in range(start_visit, len(eff_visits)):
                i, pass_idx = eff_visits[visit]
                looped = pass_idx > 0
                if i == core.start and not looped:
                    if not skip_pre:
                        prelude_blocks = num_blocks
                        prelude_partial = stack[num_blocks].clone() if (num_passes > 1 or is_multi_token) else stack[num_blocks]
                elif i == core.start:
                    assert prelude_blocks is not None and prelude_partial is not None
                    bank = stack[prelude_blocks + 1 : num_blocks + 1]
                    pass_msgs = attn_res_2d_min(bank[:1], bank[1], None, self._l2d_all_msg_q, None, 0.0, True)
                    num_blocks = prelude_blocks
                    stack[num_blocks].copy_(prelude_partial)
                    inputs = attn_res_2d_min(
                        stack[:num_blocks], prelude_partial, None, self.attn_res.attn_queries[i - 1],
                        None, 0.0, True, h_carry=h_carry, gamma_h=self._l2d_gh_attn.get((i, pass_idx)),
                    )

                if is_last_kp and visit in self.aux_hidden_state_layers:
                    aux_hidden_states.append(stack[num_blocks].clone())

                compute_next = not (i == core.stop - 1 and pass_idx < num_passes - 1)
                if visit + 1 == len(eff_visits):
                    next_query = self.attn_res.output_query
                    next_norm = self.norm if is_last_kp else None
                    next_gh = None
                else:
                    next_i, next_pass = eff_visits[visit + 1]
                    next_query = self.attn_res.attn_queries[next_i - 1]
                    next_norm = None if next_pass > 0 else self.layers[next_i].attn_norm
                    next_gh = self._l2d_gh_attn.get((next_i, next_pass))

                layer = self.layers[i]
                partial = stack[num_blocks]
                owner = layer.conv_states[pass_idx]
                loc_idx = i - core.start
                messages = None
                attn_inputs: Sequence[torch.Tensor]
                if looped and pass_msgs is not None:
                    messages = pass_msgs[4 * loc_idx : 4 * (loc_idx + 1)]
                    dests, nw = inputs, layer.attn_norm.weight
                    if layer.is_local:
                        dests, nw = dests.expand(3, -1, -1), nw.expand(3, -1)
                    attn_inputs = layer.blend(slice(0, 3), dests, messages[:3], nw, layer.attn_norm.eps)
                elif inputs is None:
                    attn_inputs = [layer.attn_norm(partial, j) for j in range(layer.num_attn_inputs)]
                else:
                    attn_inputs = inputs

                attn_reduced = tensor_model_parallel_all_reduce(layer.attention(positions, attn_inputs, tau, pass_idx=pass_idx))
                first = i % self.block_size == 0
                attn_out = torch.empty_like(partial)
                mlp_norm = None if messages is not None else layer.mlp_norm
                mlp_in = _sconv_and_attn_res_min(
                    self, layer.attn_sconv, attn_reduced, positions, attn_out, owner,
                    stack[: num_blocks + first], None if first else partial,
                    self.attn_res.mlp_queries[i], mlp_norm, h_carry, self._l2d_gh_mlp.get((i, pass_idx)),
                )
                assert mlp_in is not None
                if messages is not None:
                    mlp_in = layer.blend(slice(3, 4), mlp_in, messages[3:], layer.mlp_norm.weight, layer.mlp_norm.eps)

                residual = None if first else partial
                if residual is None:
                    num_blocks += 1
                mlp_y = layer.mlp(mlp_in[0], pass_idx=pass_idx)
                inputs = _sconv_and_attn_res_min(
                    self, layer.mlp_sconv, mlp_y, positions, stack[num_blocks], owner,
                    stack[:num_blocks], None, next_query, next_norm, h_carry, next_gh,
                    addend=attn_out, residual=residual, compute_next=compute_next,
                )
                if i == core.stop - 1 and pass_idx == num_passes - 1:
                    core_end_partial = stack[num_blocks].clone() if is_multi_token else stack[num_blocks]

            assert core_end_partial is not None and prelude_partial is not None
            if kp == 0 and can_skip_prelude and pf_passes > 1:
                saved_prelude = (prelude_blocks_const, prelude_partial)
            if is_multi_token and num_tokens > 0:
                assert md0 is not None
                qsl = md0.query_start_loc
                eps = self.config.rms_norm_eps
                wsig = core_end_partial.float() - prelude_partial.float()
                u_hat = (wsig * torch.rsqrt(wsig.square().mean(dim=-1, keepdim=True) + eps)).contiguous()
                h_out = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16, device=wsig.device)
                ba = triton.next_power_of_2(hidden + 1) // 2
                bb = max(triton.next_power_of_2(hidden - ba), 16)
                _scan_prefill_1vec_kernel[(max(1, int(qsl.shape[0]) - 1),)](
                    h_init, u_hat, self._l2d_lam, h_out, qsl, positions, num_tokens, eps,
                    D=hidden, BLOCK_A=ba, BLOCK_B=bb, num_warps=8,
                )
                if not is_last_kp and same_req_prev is not None and idx_prev is not None:
                    h_carry = torch.where(same_req_prev.unsqueeze(-1), h_out[idx_prev], h_init) if num_tokens > 1 else h_init
            if is_last_kp:
                out = inputs[0]

        assert out is not None and core_end_partial is not None and prelude_partial is not None
        if not is_multi_token:
            if num_tokens > 0:
                _update_write_decode_1vec_kernel[(num_tokens,)](
                    core_end_partial, prelude_partial, h_carry, self._l2d_lam, c0, c1, m0.slot_mapping, m1.slot_mapping,
                    c0.stride(0), c0.stride(1), c0.stride(2), c0.shape[2], self.config.rms_norm_eps,
                    D=hidden, HALF_D=half_d, USED_END=self._l2d_used_end, CHUNK_PER_HEAD=self._l2d_chunk_per_head,
                    BLOCK_HALF=blk_h, HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                    num_warps=8, enable_fp_fusion=False, launch_pdl=True,
                )
        elif num_tokens > 0 and h_out is not None:
            _write_1vec_kernel[(num_tokens, 2)](
                h_out, c0, c1, m0.slot_mapping, m1.slot_mapping, m0.slot_mapping, h_out.stride(0),
                c0.stride(0), c0.stride(1), c0.stride(2), c0.shape[2],
                HAS_WMASK=False, USED_END=self._l2d_used_end, CHUNK_PER_HEAD=self._l2d_chunk_per_head,
                HALF_D=half_d, BLOCK=blk_h, HAS_GDC_LAUNCH=_HAS_GDC_LAUNCH,
                num_warps=4, launch_pdl=True,
            )

        return (out, [*aux_hidden_states, out]) if self.aux_hidden_state_layers else out

    orig_pwal = ink_loop.Inkling2LoopModel.process_weights_after_loading

    def patched_pwal(self: Any) -> None:
        orig_pwal(self)
        if getattr(self, "_loop2d_enabled", False) and hasattr(self, "_l2d_all_msg_q"):
            self._l2d_all_msg_q.copy_(torch.cat([q.detach() for q in self.message_queries], dim=0))

    ink_loop.Inkling2LoopModel.__init__ = patched_init
    ink_loop.Inkling2LoopModel.process_weights_after_loading = patched_pwal
    ink_loop.Inkling2LoopModel.forward = patched_forward
    _PLUGIN_REGISTERED = True
    return True
