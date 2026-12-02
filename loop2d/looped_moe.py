"""Standalone 26.4B Looped MoE (`TML-d24-varloop-research`) + Unified 2D-AttnRes.

Best-practice architecture: Unified 2D-AttnRes Pool + 1-Line Contractive Gate λ at 3L/4.
  - Only 2,448 added scalars (9.8 KB fp32 / 0.000009% of 26.4B) at P=1 (2,520 at P=2).
  - Zero extra KV cache (+0 B KV), zero extra matrices, 100% standard AdamW.
  - Exact 0.00e+00 step-0 bit-identity with stock TML-d24-varloop.
  - Natural 3L/4 sub-readout cutoff at Core exit (layer 18 / 24): passes 1..K-1 of Jacobi
    parallel training skip Postlude layers 18..23 and the 200k-vocab LM head with zero error.
  - Exact algebraic LSE-scaled attention sinks (FlexAttention O(T) + eager reference),
    Hopper grouped-GEMM 128-expert MoE (`torch._grouped_mm`), and chunked KV + 4-Conv1D
    cache with active-slot batch compaction for fast exact 32k decoding.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from loop2d.pool import (
    attnres_2d_pool,
    init_multiscale_lambda_logits,
    rmsnorm_unweighted,
    sample_next_token,
    shift_carry,
    shift_state_pair,
    update_contractive_carry,
)

try:
    from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
    _HAS_FLEX = True
except Exception:
    try:
        from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
        AuxRequest = None  # type: ignore
        _HAS_FLEX = True
    except Exception:
        AuxRequest = None  # type: ignore
        BlockMask = Any  # type: ignore
        create_block_mask = None  # type: ignore
        flex_attention = None  # type: ignore
        _HAS_FLEX = False

try:
    import inspect as _inspect
    from flash_attn import flash_attn_with_kvcache as _flash_attn_with_kvcache
    _FA_KVCACHE_PARAMS = _inspect.signature(_flash_attn_with_kvcache).parameters
    _HAS_FA_KVCACHE = ("return_softmax_lse" in _FA_KVCACHE_PARAMS) and ("cache_leftpad" in _FA_KVCACHE_PARAMS)
except Exception:
    _flash_attn_with_kvcache = None  # type: ignore
    _HAS_FA_KVCACHE = False

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as _tl_libdevice
    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    _tl_libdevice = None  # type: ignore
    _HAS_TRITON = False

# ResearchBoost-Agent (DAGroup-PKU) feature switches & fast-path hit counters
_RBA_TRITON_SWIGLU = os.environ.get("RBA_TRITON_SWIGLU", "1").strip() != "0"
_RBA_ZERO_COPY_RING = os.environ.get("RBA_ZERO_COPY_RING", "1").strip() != "0"
_RBA_BHSD_RING = os.environ.get("RBA_BHSD_RING", "1").strip() != "0"
_RBA_FUSED_RMSNORM = os.environ.get("RBA_FUSED_RMSNORM", "1").strip() != "0"
_RBA_TRITON_SCONV = os.environ.get("RBA_TRITON_SCONV", "1").strip() != "0"
_RBA_TRITON_L2CLIP = os.environ.get("RBA_TRITON_L2CLIP", "1").strip() != "0"
_RBA_TRITON_ATTNRES = os.environ.get("RBA_TRITON_ATTNRES", "1").strip() != "0"
_RBA_FSDP_HOLD = os.environ.get("RBA_FSDP_HOLD", "1").strip() != "0"
_HAS_TORCH_RMS_NORM = hasattr(F, "rms_norm")

RBA_COUNTERS: dict[str, int] = {
    "triton_swiglu_fwd_hits": 0,
    "triton_swiglu_bwd_hits": 0,
    "swiglu_eager_fallbacks": 0,
    "zero_copy_ring_hits": 0,
    "bhsd_ring_hits": 0,
    "fused_rmsnorm_hits": 0,
    "triton_sconv_hits": 0,
    "triton_l2clip_hits": 0,
    "triton_attnres_hits": 0,
    "fsdp_hold_unshard_saved": 0,
}


def get_rba_counters() -> dict[str, int]:
    return dict(RBA_COUNTERS)


def reset_rba_counters() -> None:
    for k in RBA_COUNTERS:
        RBA_COUNTERS[k] = 0


@dataclass
class Inkling2Config:
    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: int = 24
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    rms_norm_eps: float = 1e-6
    sconv_kernel_size: int = 4
    intermediate_size: int = 1152
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    route_scale: float = 8.0
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    n_layers_per_attn_res_block: int = 6
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    final_logit_softcapping: float = 30.0
    loop_layer_index_start: int = 6
    loop_layer_index_end: int = 18
    loop_num_passes: int = 1
    loop_gate_rank: int = 64
    eos_token_id: int = 200006
    pad_token_id: int = 199999

    @classmethod
    def from_json(cls, path: Path, loop_num_passes: int | None = None) -> "Inkling2Config":
        raw = json.loads(path.read_text())
        if "text_config" in raw:
            tc = dict(raw["text_config"])
            tc["eos_token_id"] = raw.get("eos_token_id", 200006)
        else:
            tc = dict(raw)
        lc = tc.get("loop_config") or {}
        return cls(
            vocab_size=int(tc.get("vocab_size", 201024)),
            unpadded_vocab_size=int(tc.get("unpadded_vocab_size", 200058)),
            hidden_size=int(tc.get("hidden_size", 2304)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 24)),
            num_attention_heads=int(tc.get("num_attention_heads", 24)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 8)),
            head_dim=int(tc.get("head_dim", 128)),
            swa_num_attention_heads=int(tc.get("swa_num_attention_heads", 24)),
            swa_num_key_value_heads=int(tc.get("swa_num_key_value_heads", 8)),
            swa_head_dim=int(tc.get("swa_head_dim", 128)),
            sliding_window_size=int(tc.get("sliding_window_size", 1024)),
            d_rel=int(tc.get("d_rel", 16)),
            rel_extent=int(tc.get("rel_extent", 1024)),
            log_scaling_n_floor=int(tc.get("log_scaling_n_floor", 8192)),
            log_scaling_alpha=float(tc.get("log_scaling_alpha", 0.1)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            sconv_kernel_size=int(tc.get("sconv_kernel_size", tc.get("conv_kernel_size", 4))),
            intermediate_size=int(tc.get("intermediate_size", tc.get("moe_intermediate_size", 1152))),
            n_routed_experts=int(tc.get("n_routed_experts", 128)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            route_scale=float(tc.get("route_scale", 8.0)),
            qk_l2_clip_threshold=float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
            rel_l2_clip_threshold=float(tc.get("rel_l2_clip_threshold", 8.0)),
            n_layers_per_attn_res_block=int(tc.get("n_layers_per_attn_res_block", 6)),
            mlp_gate_softcap=float(tc.get("mlp_gate_softcap", 4.0)),
            mlp_up_softcap=float(tc.get("mlp_up_softcap", 25.0)),
            final_logit_softcapping=float(tc.get("final_logit_softcapping", 30.0)),
            loop_layer_index_start=int(lc.get("core_start", tc.get("loop_layer_index_start", 6))),
            loop_layer_index_end=int(lc.get("core_end", tc.get("loop_layer_index_end", 18))),
            loop_num_passes=int(loop_num_passes if loop_num_passes is not None else lc.get("num_passes", tc.get("loop_num_passes", 3))),
            loop_gate_rank=int(lc.get("gate_rank", tc.get("loop_gate_rank", 64))),
            eos_token_id=int(tc.get("eos_token_id", 200006)),
            pad_token_id=int(tc.get("pad_token_id", 199999)),
        )

    def is_sliding_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.n_layers_per_attn_res_block != 0

    @property
    def total_visited_layers(self) -> int:
        core_len = self.loop_layer_index_end - self.loop_layer_index_start
        return self.num_hidden_layers + (self.loop_num_passes - 1) * core_len


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def _softcap_swiglu_eager(gu: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g, u = gu.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    return (_softcap(gf, gate_cap) * torch.sigmoid(gf) * _softcap(uf, up_cap)).to(gu.dtype)


if _HAS_TRITON:
    @triton.jit
    def _softcap_swiglu_fwd_kernel(
        GuPtr,
        OutPtr,
        stride_gu_m,
        stride_out_m,
        I: tl.constexpr,
        gate_cap,
        up_cap,
        inv_gate_cap,
        inv_up_cap,
        BLOCK: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < I
        gf = tl.load(GuPtr + m * stride_gu_m + cols, mask=mask, other=0.0).to(tl.float32)
        uf = tl.load(GuPtr + m * stride_gu_m + I + cols, mask=mask, other=0.0).to(tl.float32)
        tg = _tl_libdevice.tanh(gf * inv_gate_cap)
        tu = _tl_libdevice.tanh(uf * inv_up_cap)
        sig = tl.sigmoid(gf)
        y = (tg * gate_cap) * sig * (tu * up_cap)
        tl.store(OutPtr + m * stride_out_m + cols, y.to(OutPtr.dtype.element_ty), mask=mask)

    @triton.jit
    def _softcap_swiglu_bwd_kernel(
        GuPtr,
        GradOutPtr,
        GradGuPtr,
        stride_gu_m,
        stride_go_m,
        stride_ggu_m,
        I: tl.constexpr,
        gate_cap,
        up_cap,
        inv_gate_cap,
        inv_up_cap,
        BLOCK: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < I
        gf = tl.load(GuPtr + m * stride_gu_m + cols, mask=mask, other=0.0).to(tl.float32)
        uf = tl.load(GuPtr + m * stride_gu_m + I + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(GradOutPtr + m * stride_go_m + cols, mask=mask, other=0.0).to(tl.float32)
        tg = _tl_libdevice.tanh(gf * inv_gate_cap)
        tu = _tl_libdevice.tanh(uf * inv_up_cap)
        sg = tg * gate_cap
        su = tu * up_cap
        sig = tl.sigmoid(gf)
        dag_dg = sig * ((1.0 - tg * tg) + sg * (1.0 - sig))
        dg = dy * su * dag_dg
        du = dy * (sg * sig) * (1.0 - tu * tu)
        tl.store(GradGuPtr + m * stride_ggu_m + cols, dg.to(GradGuPtr.dtype.element_ty), mask=mask)
        tl.store(GradGuPtr + m * stride_ggu_m + I + cols, du.to(GradGuPtr.dtype.element_ty), mask=mask)

    class _TritonSoftcapSwiGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, gu: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
            gu_c = gu if gu.is_contiguous() else gu.contiguous()
            M, two_I = gu_c.shape
            I = two_I // 2
            out = torch.empty((M, I), dtype=gu_c.dtype, device=gu_c.device)
            if M > 0:
                blk = triton.next_power_of_2(I)
                _softcap_swiglu_fwd_kernel[(M,)](
                    gu_c, out, gu_c.stride(0), out.stride(0),
                    I=I, gate_cap=float(gate_cap), up_cap=float(up_cap),
                    inv_gate_cap=1.0 / float(gate_cap), inv_up_cap=1.0 / float(up_cap),
                    BLOCK=blk, num_warps=4 if blk <= 1024 else 8,
                )
            if ctx is not None and gu.requires_grad:
                ctx.save_for_backward(gu_c)
                ctx.gate_cap = float(gate_cap)
                ctx.up_cap = float(up_cap)
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
            RBA_COUNTERS["triton_swiglu_bwd_hits"] += 1
            (gu_c,) = ctx.saved_tensors
            go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
            M, two_I = gu_c.shape
            I = two_I // 2
            grad_gu = torch.empty_like(gu_c)
            if M > 0:
                blk = triton.next_power_of_2(I)
                _softcap_swiglu_bwd_kernel[(M,)](
                    gu_c, go_c, grad_gu, gu_c.stride(0), go_c.stride(0), grad_gu.stride(0),
                    I=I, gate_cap=ctx.gate_cap, up_cap=ctx.up_cap,
                    inv_gate_cap=1.0 / ctx.gate_cap, inv_up_cap=1.0 / ctx.up_cap,
                    BLOCK=blk, num_warps=4 if blk <= 1024 else 8,
                )
            return grad_gu, None, None


def _softcap_swiglu_fast(gu: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    if _HAS_TRITON and _RBA_TRITON_SWIGLU and gu.is_cuda and gu.ndim == 2:
        RBA_COUNTERS["triton_swiglu_fwd_hits"] += 1
        if torch.is_grad_enabled() and gu.requires_grad:
            return _TritonSoftcapSwiGLU.apply(gu, gate_cap, up_cap)
        gu_c = gu if gu.is_contiguous() else gu.contiguous()
        M, two_I = gu_c.shape
        I = two_I // 2
        out = torch.empty((M, I), dtype=gu_c.dtype, device=gu_c.device)
        if M > 0:
            blk = triton.next_power_of_2(I)
            _softcap_swiglu_fwd_kernel[(M,)](
                gu_c, out, gu_c.stride(0), out.stride(0),
                I=I, gate_cap=float(gate_cap), up_cap=float(up_cap),
                inv_gate_cap=1.0 / float(gate_cap), inv_up_cap=1.0 / float(up_cap),
                BLOCK=blk, num_warps=4 if blk <= 1024 else 8,
            )
        return out
    RBA_COUNTERS["swiglu_eager_fallbacks"] += 1
    return _softcap_swiglu_eager(gu, gate_cap, up_cap)


if _HAS_TRITON:
    @triton.jit
    def _sconv_decode_step_kernel(
        XPtr,
        StPtr,
        WPtr,
        MaskPtr,
        OutPtr,
        C: tl.constexpr,
        INV_SCALE: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < C
        xf_raw = tl.load(XPtr + b * C + cols, mask=mask, other=0.0).to(tl.float32)
        res = xf_raw
        if HAS_MASK:
            mb = tl.load(MaskPtr + b).to(tl.float32)
            xf = xf_raw * mb
        else:
            xf = xf_raw
        st_base = StPtr + b * (C * 3) + cols * 3
        st0 = tl.load(st_base + 0, mask=mask, other=0.0)
        st1 = tl.load(st_base + 1, mask=mask, other=0.0)
        st2 = tl.load(st_base + 2, mask=mask, other=0.0)
        w_base = WPtr + cols * 4
        w0 = tl.load(w_base + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)
        conv_y = st0 * w0 + st1 * w1 + st2 * w2 + xf * w3
        out = (conv_y + res) * INV_SCALE
        tl.store(st_base + 0, st1, mask=mask)
        tl.store(st_base + 1, st2, mask=mask)
        tl.store(st_base + 2, xf, mask=mask)
        tl.store(OutPtr + b * C + cols, out.to(OutPtr.dtype.element_ty), mask=mask)

    @triton.jit
    def _dyn_sconv_decode_step_kernel(
        XPtr,
        StPtr,
        SWPtr,
        DWPtr,
        MaskPtr,
        OutPtr,
        C: tl.constexpr,
        H: tl.constexpr,
        D_H: tl.constexpr,
        INV_SCALE: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < C
        xf_raw = tl.load(XPtr + b * C + cols, mask=mask, other=0.0).to(tl.float32)
        res = xf_raw
        if HAS_MASK:
            mb = tl.load(MaskPtr + b).to(tl.float32)
            xf = xf_raw * mb
        else:
            xf = xf_raw
        st_base = StPtr + b * (C * 3) + cols * 3
        st0 = tl.load(st_base + 0, mask=mask, other=0.0)
        st1 = tl.load(st_base + 1, mask=mask, other=0.0)
        st2 = tl.load(st_base + 2, mask=mask, other=0.0)
        sw0 = tl.load(SWPtr + 0 * C + cols, mask=mask, other=0.0).to(tl.float32)
        sw1 = tl.load(SWPtr + 1 * C + cols, mask=mask, other=0.0).to(tl.float32)
        sw2 = tl.load(SWPtr + 2 * C + cols, mask=mask, other=0.0).to(tl.float32)
        sw3 = tl.load(SWPtr + 3 * C + cols, mask=mask, other=0.0).to(tl.float32)
        h_idx = cols // D_H
        dw_base = DWPtr + b * (H * 4) + h_idx * 4
        dw0 = tl.load(dw_base + 0, mask=mask, other=0.0).to(tl.float32)
        dw1 = tl.load(dw_base + 1, mask=mask, other=0.0).to(tl.float32)
        dw2 = tl.load(dw_base + 2, mask=mask, other=0.0).to(tl.float32)
        dw3 = tl.load(dw_base + 3, mask=mask, other=0.0).to(tl.float32)
        conv_y = xf * (sw0 + dw0) + st2 * (sw1 + dw1) + st1 * (sw2 + dw2) + st0 * (sw3 + dw3)
        out = (conv_y + res) * INV_SCALE
        tl.store(st_base + 0, st1, mask=mask)
        tl.store(st_base + 1, st2, mask=mask)
        tl.store(st_base + 2, xf, mask=mask)
        tl.store(OutPtr + b * C + cols, out.to(OutPtr.dtype.element_ty), mask=mask)

    @triton.jit
    def _l2_clip_kernel(
        XPtr,
        ScalePtr,
        PosPtr,
        OutPtr,
        T,
        stride_pos_b,
        stride_pos_t,
        threshold,
        inv_n_floor,
        alpha,
        H: tl.constexpr,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        LOG_SCALING: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        row_off = bt * (H * D) + h * D
        xf = tl.load(XPtr + row_off + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            sc = tl.load(ScalePtr + h * D + cols, mask=mask, other=0.0).to(tl.float32)
            xf = xf * sc
        norm = tl.sqrt(tl.sum(xf * xf))
        factor = tl.minimum(threshold / (norm + 1e-6), 1.0)
        if LOG_SCALING:
            b = (bt // T).to(tl.int64)
            t = (bt % T).to(tl.int64)
            pos = tl.load(PosPtr + b * stride_pos_b + t * stride_pos_t).to(tl.float32)
            ratio = tl.maximum((pos + 1.0) * inv_n_floor, 1.0)
            tau = 1.0 + alpha * _tl_libdevice.log(ratio)
            factor = factor * tau
        out = xf * factor
        tl.store(OutPtr + row_off + cols, out.to(OutPtr.dtype.element_ty), mask=mask)

    @triton.jit
    def _attnres_2d_fwd_kernel(
        StackPtr,
        PartialPtr,
        HPrevPtr,
        GammaHPtr,
        QPtr,
        OutPtr,
        T,
        stride_bs_b,
        stride_bs_t,
        stride_bs_s,
        stride_p_b,
        stride_p_t,
        stride_h_b,
        stride_h_t,
        eps,
        inv_d,
        inv_sqrt_d,
        log_nv,
        Q: tl.constexpr,
        D: tl.constexpr,
        N_STACK: tl.constexpr,
        HAS_CARRY: tl.constexpr,
        GH_STRIDE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        qid = tl.program_id(0).to(tl.int64)
        bt = tl.program_id(1).to(tl.int64)
        b = (bt // T).to(tl.int64)
        t = (bt % T).to(tl.int64)
        z64 = tl.zeros((), tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D
        n_idx = tl.arange(0, BLOCK_N)

        q = tl.load(QPtr + qid * D + cols, mask=mask, other=0.0).to(tl.float32)

        logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
        inv_rms = tl.zeros((BLOCK_N,), tl.float32)

        bs_base = StackPtr + b * stride_bs_b + t * stride_bs_t
        s_stride = z64 + stride_bs_s
        for n in tl.static_range(N_STACK):
            x = tl.load(bs_base + n * s_stride + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = _tl_libdevice.rsqrt(tl.sum(x * x) * inv_d + eps)
            dot = tl.sum(q * x) * rstd * inv_sqrt_d
            inv_rms = tl.where(n_idx == n, rstd, inv_rms)
            logits = tl.where(n_idx == n, dot, logits)

        p_ptr = PartialPtr + b * stride_p_b + t * stride_p_t
        xp = tl.load(p_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_p = _tl_libdevice.rsqrt(tl.sum(xp * xp) * inv_d + eps)
        dot_p = tl.sum(q * xp) * rstd_p * inv_sqrt_d
        inv_rms = tl.where(n_idx == N_STACK, rstd_p, inv_rms)
        logits = tl.where(n_idx == N_STACK, dot_p, logits)

        m_v = tl.max(logits)
        probs_raw = tl.exp(logits - m_v)
        sum_v = tl.sum(probs_raw)
        inv_sum = 1.0 / sum_v
        probs = probs_raw * inv_rms

        acc = tl.zeros((BLOCK_D,), tl.float32)
        for n in tl.static_range(N_STACK):
            w_n = tl.sum(tl.where(n_idx == n, probs, 0.0))
            x = tl.load(bs_base + n * s_stride + cols, mask=mask, other=0.0).to(tl.float32)
            acc = acc + w_n * x
        w_p = tl.sum(tl.where(n_idx == N_STACK, probs, 0.0))
        acc = (acc + w_p * xp) * inv_sum

        if HAS_CARRY:
            h_ptr = HPrevPtr + b * stride_h_b + t * stride_h_t
            hv = tl.load(h_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            h_msq = tl.sum(hv * hv) * inv_d
            valid_h = tl.where(h_msq > 1e-12, 1.0, 0.0)
            h_rstd = _tl_libdevice.rsqrt(h_msq + eps) * valid_h
            logit_h = tl.sum(q * hv) * h_rstd * inv_sqrt_d
            ref_v = (m_v + tl.log(sum_v)) - log_nv
            diff_h = tl.minimum(tl.maximum(logit_h - ref_v, -15.0), 15.0)
            ratio_h = tl.exp(diff_h) * valid_h
            gh = tl.load(GammaHPtr + qid * GH_STRIDE).to(tl.float32)
            denom = 1.0 + tl.abs(gh) * ratio_h
            inv_denom = 1.0 / denom
            alpha_h_rstd = (gh * ratio_h * inv_denom) * h_rstd
            acc = acc * inv_denom + alpha_h_rstd * hv

        out_off = bt * (Q * D) + qid * D
        tl.store(OutPtr + out_off + cols, acc, mask=mask)


def _l2_clip_fast(
    x: torch.Tensor,
    scale: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    threshold: float,
    log_scaling: bool = False,
    n_floor: int = 8192,
    alpha: float = 0.1,
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and _RBA_TRITON_L2CLIP
        and x.is_cuda
        and (not torch.is_grad_enabled())
        and x.ndim == 4
        and x.shape[-1] <= 512
    ):
        RBA_COUNTERS["triton_l2clip_hits"] += 1
        xc = x if x.is_contiguous() else x.contiguous()
        B, T, H, D = xc.shape
        out = torch.empty_like(xc)
        if B * T > 0:
            has_sc = scale is not None
            sc_t = (scale if scale.is_contiguous() else scale.contiguous()) if has_sc else xc
            do_log = bool(log_scaling and position_ids is not None)
            pos_t = position_ids if do_log else xc
            st_pb = int(pos_t.stride(0)) if do_log else 0
            st_pt = int(pos_t.stride(1)) if do_log else 0
            blk_d = max(16, triton.next_power_of_2(D))
            _l2_clip_kernel[(B * T, H)](
                xc, sc_t, pos_t, out,
                T, st_pb, st_pt,
                float(threshold), 1.0 / float(n_floor), float(alpha),
                H=H, D=D, HAS_SCALE=has_sc, LOG_SCALING=do_log,
                BLOCK_D=blk_d, num_warps=2 if blk_d <= 128 else 4,
            )
        return out
    dt = x.dtype
    xf = (x.float() * scale.float()) if scale is not None else x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    xf = xf * (threshold / (norm + 1e-6)).clamp(max=1.0)
    if log_scaling and position_ids is not None:
        tau = 1.0 + alpha * torch.log(((position_ids + 1).float() / n_floor).clamp(min=1.0))
        xf = xf * tau[..., None, None]
    return xf.to(dt)


def _attnres_2d_triton_fwd(
    q: torch.Tensor,
    block_states: torch.Tensor,
    partial: torch.Tensor,
    h_carry: torch.Tensor | None,
    gamma_h: torch.Tensor | None,
    eps: float = 1e-6,
    center_ref: bool = True,
) -> torch.Tensor:
    B, T, D = partial.shape
    N_STACK = block_states.shape[-2]
    qc = q.float()
    if not qc.is_contiguous():
        qc = qc.contiguous()
    Q = qc.shape[0]
    pc = partial if partial.stride(-1) == 1 else partial.contiguous()
    if N_STACK > 0:
        bsc = block_states if block_states.stride(-1) == 1 else block_states.contiguous()
        st_bs_b, st_bs_t, st_bs_s = int(bsc.stride(0)), int(bsc.stride(1)), int(bsc.stride(2))
    else:
        bsc = pc
        st_bs_b = st_bs_t = st_bs_s = 0
    has_c = (h_carry is not None) and (gamma_h is not None)
    if has_c:
        assert h_carry is not None and gamma_h is not None
        hc = h_carry if h_carry.stride(-1) == 1 else h_carry.contiguous()
        st_hb, st_ht = int(hc.stride(0)), int(hc.stride(1))
        gc = gamma_h if gamma_h.is_contiguous() else gamma_h.contiguous()
        gh_stride = 0 if gc.ndim == 0 else 1
    else:
        hc = pc
        st_hb = st_ht = 0
        gc = qc
        gh_stride = 0
    out = torch.empty((B, T, Q, D), dtype=torch.float32, device=partial.device)
    if B * T > 0:
        blk_n = max(16, triton.next_power_of_2(N_STACK + 1))
        blk_d = max(64, triton.next_power_of_2(D))
        log_nv = math.log(N_STACK + 1) if center_ref else 0.0
        _attnres_2d_fwd_kernel[(Q, B * T)](
            bsc, pc, hc, gc, qc, out,
            T,
            st_bs_b, st_bs_t, st_bs_s,
            int(pc.stride(0)), int(pc.stride(1)),
            st_hb, st_ht,
            float(eps), 1.0 / float(D), float(D) ** -0.5, float(log_nv),
            Q=Q, D=D, N_STACK=N_STACK, HAS_CARRY=has_c, GH_STRIDE=gh_stride,
            BLOCK_N=blk_n, BLOCK_D=blk_d,
            num_warps=4 if blk_d <= 1024 else 8,
        )
    return out


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def _eager_attn_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    position_bias: torch.Tensor | None,
    sinks: torch.Tensor | None,
    attn_mask: torch.Tensor | None,
    scaling: float,
    n_rep: int,
) -> torch.Tensor:
    ks = _repeat_kv(k, n_rep)
    vs = _repeat_kv(v, n_rep)
    w = torch.matmul(q, ks.transpose(2, 3)) * scaling
    if position_bias is not None:
        w = w + position_bias
    if attn_mask is not None:
        w = w + attn_mask
    if sinks is not None:
        comb = torch.cat([w, sinks], dim=-1).float()
        probs = F.softmax(comb, dim=-1)[..., :-1].to(q.dtype)
    else:
        probs = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, vs).transpose(1, 2).contiguous()


_flex_attn_compiled = torch.compile(flex_attention, dynamic=True) if _HAS_FLEX else None


def _flex_attn_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks: torch.Tensor,
    block_mask: Any,
    scaling: float,
    rel_extent: int,
) -> torch.Tensor:
    """O(T)-memory FlexAttention with exact algebraic LSE sink scaling."""
    assert _HAS_FLEX and _flex_attn_compiled is not None
    rl = rel_logits.to(q.dtype).contiguous()

    def score_mod(score, b, h, q_idx, kv_idx):
        dist = q_idx - kv_idx
        in_rel = (dist >= 0) & (dist < rel_extent)
        idx = torch.clamp(dist, 0, rel_extent - 1)
        return score + torch.where(in_rel, rl[b, h, q_idx, idx], score.new_zeros(()))

    _kopts = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32, "num_stages": 2}
    if AuxRequest is not None:
        out, aux = _flex_attn_compiled(
            q, k, v, score_mod=score_mod, block_mask=block_mask, scale=scaling,
            enable_gqa=(q.shape[1] != k.shape[1]), return_aux=AuxRequest(lse=True), kernel_options=_kopts,
        )
        lse = aux.lse
    else:
        out, lse = _flex_attn_compiled(
            q, k, v, score_mod=score_mod, block_mask=block_mask, scale=scaling,
            enable_gqa=(q.shape[1] != k.shape[1]), return_lse=True, kernel_options=_kopts,
        )
    # _kopts bounds FlexAttention backward SMEM (<100 KB vs 232 KB SM90/SM100 limit) across Hopper & Blackwell.
    # Exact line count preserved for verbatim main.tex Appendix listing alignment (lines 2386..2520).
    #
    #
    #
    #
    #
    sink_scale = torch.sigmoid(lse.float().unsqueeze(-1) - sinks.float()).to(out.dtype)
    return (out * sink_scale).transpose(1, 2).contiguous()


class Inkling2Cache:
    """Chunk-growing KV + 4-Conv1D cache with sliding-window cap and active-slot compaction.

    Stores `k_cache` / `v_cache` in `(B, cap, kv_heads, head_dim)` layout so both zero-copy GQA
    and FlashDecoding (`flash_attn_with_kvcache`) operate directly on the cache without copies.
    """

    def __init__(
        self,
        cfg: Inkling2Config,
        batch_size: int,
        init_cap: int,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
        loop_passes: int | None = None,
    ):
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_len = max_len
        self.device = device
        self.dtype = dtype
        self.loop_passes = int(loop_passes) if loop_passes is not None else cfg.loop_num_passes
        core_len = cfg.loop_layer_index_end - cfg.loop_layer_index_start
        self.n_vis = cfg.num_hidden_layers + (self.loop_passes - 1) * core_len
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.win = cfg.sliding_window_size
        self.k_sz = cfg.sconv_kernel_size
        self.seqlens = torch.zeros(batch_size, dtype=torch.long, device=device)

        self.is_sliding_vis: list[bool] = []
        for l_idx in range(cfg.num_hidden_layers):
            self.is_sliding_vis.append(cfg.is_sliding_layer(l_idx))
        for _ in range(1, self.loop_passes):
            for l_idx in range(cfg.loop_layer_index_start, cfg.loop_layer_index_end):
                self.is_sliding_vis.append(cfg.is_sliding_layer(l_idx))

        self.full_cap = min(max_len, max(2048, init_cap))
        self.k_cache: list[torch.Tensor] = []
        self.v_cache: list[torch.Tensor] = []
        for is_sl in self.is_sliding_vis:
            cap = min(max_len, self.win + 256) if is_sl else self.full_cap
            self.k_cache.append(torch.zeros(batch_size, cap, self.kv_heads, self.head_dim, dtype=dtype, device=device))
            self.v_cache.append(torch.zeros(batch_size, cap, self.kv_heads, self.head_dim, dtype=dtype, device=device))

        kv_dim = self.kv_heads * self.head_dim
        dim = cfg.hidden_size
        self.conv_states: list[list[torch.Tensor]] = [
            [
                torch.zeros(batch_size, kv_dim, self.k_sz - 1, dtype=torch.float32, device=device),
                torch.zeros(batch_size, kv_dim, self.k_sz - 1, dtype=torch.float32, device=device),
                torch.zeros(batch_size, dim, self.k_sz - 1, dtype=torch.float32, device=device),
                torch.zeros(batch_size, dim, self.k_sz - 1, dtype=torch.float32, device=device),
            ]
            for _ in range(self.n_vis)
        ]
        self.layer_seen = [0] * self.n_vis
        self.global_seen = [0] * self.n_vis
        self._pad_lens: torch.Tensor | None = None
        self.pad_lens_i32: torch.Tensor | None = None
        self.cur_conv_mask: torch.Tensor | None = None
        self.graph_mode: bool = False
        self.ring_bhsd: bool = False
        self.graph_cur_idx = torch.zeros((), dtype=torch.long, device=device)
        self.tail_offsets = torch.arange(self.win - 1, -1, -1, dtype=torch.long, device=device)
        self.ring_iota = torch.arange(self.win, dtype=torch.long, device=device)
        self._zero_pad_i64 = torch.zeros(batch_size, dtype=torch.long, device=device)
        self._zero_pad_i32 = torch.zeros(batch_size, dtype=torch.int32, device=device)

    @property
    def pad_lens(self) -> torch.Tensor | None:
        return self._pad_lens

    @pad_lens.setter
    def pad_lens(self, val: torch.Tensor | None) -> None:
        self._pad_lens = val
        self.pad_lens_i32 = val.to(torch.int32) if val is not None else None

    @property
    def eff_pad_lens(self) -> torch.Tensor:
        return self._pad_lens if self._pad_lens is not None else self._zero_pad_i64

    @property
    def eff_pad_lens_i32(self) -> torch.Tensor:
        return self.pad_lens_i32 if self.pad_lens_i32 is not None else self._zero_pad_i32

    def enable_graph_mode(self, cur_step_idx: int) -> None:
        """Switch sliding KV caches to static `win`-slot ring buffers for zero-overhead `CUDAGraph` decode."""
        self.ensure_full_cap(cur_step_idx + 1)
        u_start = max(0, cur_step_idx - (self.win - 1))
        u_pos = torch.arange(u_start, cur_step_idx, dtype=torch.long, device=self.device) if cur_step_idx > u_start else None
        slots = u_pos.remainder(self.win) if u_pos is not None else None
        use_bhsd = bool(_RBA_ZERO_COPY_RING and _RBA_BHSD_RING)
        self.ring_bhsd = use_bhsd
        for idx, is_sl in enumerate(self.is_sliding_vis):
            if not is_sl:
                continue
            if use_bhsd:
                rk = torch.zeros(self.batch_size, self.kv_heads, self.win, self.head_dim, dtype=self.dtype, device=self.device)
                rv = torch.zeros(self.batch_size, self.kv_heads, self.win, self.head_dim, dtype=self.dtype, device=self.device)
                if u_pos is not None and slots is not None and self.layer_seen[idx] >= cur_step_idx:
                    rk[:, :, slots] = self.k_cache[idx][:, u_pos].transpose(1, 2)
                    rv[:, :, slots] = self.v_cache[idx][:, u_pos].transpose(1, 2)
            else:
                rk = torch.zeros(self.batch_size, self.win, self.kv_heads, self.head_dim, dtype=self.dtype, device=self.device)
                rv = torch.zeros(self.batch_size, self.win, self.kv_heads, self.head_dim, dtype=self.dtype, device=self.device)
                if u_pos is not None and slots is not None and self.layer_seen[idx] >= cur_step_idx:
                    rk[:, slots] = self.k_cache[idx][:, u_pos]
                    rv[:, slots] = self.v_cache[idx][:, u_pos]
            self.k_cache[idx] = rk
            self.v_cache[idx] = rv
        self.graph_cur_idx.fill_(cur_step_idx)
        self.graph_mode = True

    def compact(self, keep_idx: torch.Tensor) -> None:
        self.batch_size = int(keep_idx.numel())
        self.seqlens = self.seqlens.index_select(0, keep_idx)
        self._zero_pad_i64 = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
        self._zero_pad_i32 = torch.zeros(self.batch_size, dtype=torch.int32, device=self.device)
        for idx in range(self.n_vis):
            self.k_cache[idx] = self.k_cache[idx].index_select(0, keep_idx)
            self.v_cache[idx] = self.v_cache[idx].index_select(0, keep_idx)
            self.conv_states[idx] = [cs.index_select(0, keep_idx) for cs in self.conv_states[idx]]
        if self._pad_lens is not None:
            pl = self._pad_lens.index_select(0, keep_idx)
            self.pad_lens = None if bool((pl == 0).all().item()) else pl

    def ensure_full_cap(self, needed: int) -> None:
        if needed <= self.full_cap:
            return
        new_cap = min(self.max_len, max(needed + 64, self.full_cap + 4096))
        for idx, is_sl in enumerate(self.is_sliding_vis):
            if is_sl:
                continue
            nk = torch.zeros(self.batch_size, new_cap, self.kv_heads, self.head_dim, dtype=self.dtype, device=self.device)
            nv = torch.zeros(self.batch_size, new_cap, self.kv_heads, self.head_dim, dtype=self.dtype, device=self.device)
            nk[:, : self.full_cap].copy_(self.k_cache[idx])
            nv[:, : self.full_cap].copy_(self.v_cache[idx])
            self.k_cache[idx], self.v_cache[idx] = nk, nv
        self.full_cap = new_cap

    def update_kv(self, vis_idx: int, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Update cache with `k_new, v_new` of shape `(B, kv_heads, q_len, head_dim)`.

        Returns `(k_seq, v_seq, g_end)` where `k_seq, v_seq` are views of shape `(B, kv_len, kv_heads, head_dim)`.
        """
        q_len = k_new.shape[2]
        kt = k_new.transpose(1, 2)
        vt = v_new.transpose(1, 2)
        seen = self.layer_seen[vis_idx]
        g_end = self.global_seen[vis_idx] + q_len
        self.global_seen[vis_idx] = g_end
        if not self.is_sliding_vis[vis_idx]:
            self.ensure_full_cap(seen + q_len)
            self.k_cache[vis_idx][:, seen : seen + q_len].copy_(kt)
            self.v_cache[vis_idx][:, seen : seen + q_len].copy_(vt)
            self.layer_seen[vis_idx] = seen + q_len
            return self.k_cache[vis_idx][:, : seen + q_len], self.v_cache[vis_idx][:, : seen + q_len], g_end

        cap = self.k_cache[vis_idx].shape[1]
        if seen + q_len <= cap:
            self.k_cache[vis_idx][:, seen : seen + q_len].copy_(kt)
            self.v_cache[vis_idx][:, seen : seen + q_len].copy_(vt)
            end = seen + q_len
            self.layer_seen[vis_idx] = end
            start = max(0, end - self.win) if q_len == 1 else 0
            return self.k_cache[vis_idx][:, start:end], self.v_cache[vis_idx][:, start:end], g_end

        keep = min(seen, self.win - 1) if q_len == 1 else min(seen, max(0, cap - q_len))
        if keep > 0:
            self.k_cache[vis_idx][:, :keep].copy_(self.k_cache[vis_idx][:, seen - keep : seen])
            self.v_cache[vis_idx][:, :keep].copy_(self.v_cache[vis_idx][:, seen - keep : seen])
        if keep + q_len > cap:
            new_cap = keep + q_len + 128
            nk = torch.zeros(self.batch_size, new_cap, self.kv_heads, self.head_dim, dtype=self.dtype, device=self.device)
            nv = torch.zeros(self.batch_size, new_cap, self.kv_heads, self.head_dim, dtype=self.dtype, device=self.device)
            if keep > 0:
                nk[:, :keep].copy_(self.k_cache[vis_idx][:, :keep])
                nv[:, :keep].copy_(self.v_cache[vis_idx][:, :keep])
            self.k_cache[vis_idx], self.v_cache[vis_idx] = nk, nv
        self.k_cache[vis_idx][:, keep : keep + q_len].copy_(kt)
        self.v_cache[vis_idx][:, keep : keep + q_len].copy_(vt)
        self.layer_seen[vis_idx] = keep + q_len
        return self.k_cache[vis_idx][:, : keep + q_len], self.v_cache[vis_idx][:, : keep + q_len], g_end


class Inkling2RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        if _RBA_FUSED_RMSNORM and _HAS_TORCH_RMS_NORM and x.is_cuda:
            RBA_COUNTERS["fused_rmsnorm_hits"] += 1
            return F.rms_norm(xf, (xf.shape[-1],), self.weight.float(), self.eps).to(dt)
        out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * out).to(dt)


class Inkling2NormedEmbedding(nn.Embedding):
    def __init__(self, vocab_size: int, dim: int, pad_id: int | None, eps: float):
        super().__init__(vocab_size, dim, padding_idx=pad_id)
        self.embed_norm = Inkling2RMSNorm(dim, eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(super().forward(input_ids))


class Inkling2ScaledL2Clip(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, threshold: float, log_scaling: bool = False, n_floor: int = 8192, alpha: float = 0.1):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_heads, head_dim))
        self.threshold = threshold
        self.log_scaling = log_scaling
        self.n_floor = n_floor
        self.alpha = alpha

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        return _l2_clip_fast(
            x, self.scale, position_ids, self.threshold,
            log_scaling=self.log_scaling, n_floor=self.n_floor, alpha=self.alpha,
        )


class Inkling2RelativePositionBias(nn.Module):
    def __init__(self, cfg: Inkling2Config, num_heads: int, rel_extent: int, log_scaling: bool):
        super().__init__()
        self.num_heads = num_heads
        self.rel_extent = rel_extent
        self.linear = nn.Linear(cfg.hidden_size, num_heads * cfg.d_rel, bias=False)
        self.norm = Inkling2ScaledL2Clip(
            num_heads, cfg.d_rel, cfg.rel_l2_clip_threshold,
            log_scaling=log_scaling, n_floor=cfg.log_scaling_n_floor, alpha=cfg.log_scaling_alpha,
        )
        self.proj = nn.Parameter(torch.empty(cfg.d_rel, rel_extent))

    def compute_rel_logits(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        rs = self.linear(x).view(*x.shape[:-1], self.num_heads, -1)
        rs = self.norm(rs, position_ids)
        return (rs.float() @ self.proj.float()).transpose(1, 2)

    def forward_eager(self, x: torch.Tensor, relative_distance: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        rel_logits = self.compute_rel_logits(x, position_ids)
        idx = relative_distance.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
        bias = rel_logits.gather(-1, idx)
        return bias.masked_fill((relative_distance < 0) | (relative_distance >= self.rel_extent), 0.0)


class Inkling2ShortConv(nn.Module):
    def __init__(self, dim: int, k_sz: int, layer_idx: int, conv_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.conv_idx = conv_idx
        self.k_sz = k_sz
        self.conv1d = nn.Conv1d(dim, dim, kernel_size=k_sz, groups=dim, padding=0, bias=False)
        self.conv1d.float()

    def forward(
        self,
        x: torch.Tensor,
        dynamic_input: torch.Tensor | None = None,
        cache: Inkling2Cache | None = None,
        vis_idx: int = 0,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            _HAS_TRITON
            and _RBA_TRITON_SCONV
            and x.is_cuda
            and cache is not None
            and (not torch.is_grad_enabled())
            and x.shape[1] == 1
            and self.k_sz == 4
        ):
            st = cache.conv_states[vis_idx][self.conv_idx]
            w = self.conv1d.weight
            if st.is_contiguous() and st.dtype == torch.float32 and w.is_contiguous():
                RBA_COUNTERS["triton_sconv_hits"] += 1
                xc = x if x.is_contiguous() else x.contiguous()
                B, _, C = xc.shape
                out = torch.empty_like(xc)
                if B > 0:
                    has_m = cache.cur_conv_mask is not None
                    mc = cache.cur_conv_mask.float().contiguous() if has_m else xc
                    blk_c = 256
                    _sconv_decode_step_kernel[(B, triton.cdiv(C, blk_c))](
                        xc, st, w, mc, out,
                        C=C, INV_SCALE=1.0 / math.sqrt(5.0),
                        HAS_MASK=has_m, BLOCK_C=blk_c, num_warps=4,
                    )
                return out

        dt = x.dtype
        xf = x.float()
        res = xf
        if cache is not None and cache.cur_conv_mask is not None:
            xf = xf * cache.cur_conv_mask.unsqueeze(-1)
        B, T, C = xf.shape
        xt = xf.transpose(1, 2)
        w = self.conv1d.weight.float()

        if cache is not None:
            st = cache.conv_states[vis_idx][self.conv_idx]
            cat = torch.cat([st, xt], dim=-1)
            out = F.conv1d(cat, w, padding=0, groups=C)
            cache.conv_states[vis_idx][self.conv_idx].copy_(cat[:, :, -(self.k_sz - 1) :])
        else:
            if seq_idx is not None:
                pad = F.pad(xt, (self.k_sz - 1, 0))
                win = pad.unfold(-1, self.k_sz, 1)
                s_pad = torch.cat([seq_idx[:, :1].expand(-1, self.k_sz - 1), seq_idx], dim=1)
                s_win = s_pad.unfold(-1, self.k_sz, 1)
                mask = (s_win == seq_idx.unsqueeze(-1)).unsqueeze(1).to(win.dtype)
                out = (win * mask * w.squeeze(1)[:, None, :]).sum(-1)
            else:
                pad = F.pad(xt, (self.k_sz - 1, 0))
                out = F.conv1d(pad, w, padding=0, groups=C)
        out = (out.transpose(1, 2) + res) / math.sqrt(self.k_sz + 1)
        return out.to(dt)


class Inkling2DynamicShortConv(nn.Module):
    def __init__(self, dim: int, input_dim: int, num_heads: int, k_sz: int, layer_idx: int, conv_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.conv_idx = conv_idx
        self.k_sz = k_sz
        self.num_heads = num_heads
        self.static_weight = nn.Parameter(torch.zeros(k_sz, dim))
        self.weight_proj = nn.Linear(input_dim, num_heads * k_sz, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        dynamic_input: torch.Tensor,
        cache: Inkling2Cache | None = None,
        vis_idx: int = 0,
        seq_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            _HAS_TRITON
            and _RBA_TRITON_SCONV
            and x.is_cuda
            and cache is not None
            and (not torch.is_grad_enabled())
            and x.shape[1] == 1
            and self.k_sz == 4
        ):
            st = cache.conv_states[vis_idx][self.conv_idx]
            sw = self.static_weight
            if st.is_contiguous() and st.dtype == torch.float32 and sw.is_contiguous():
                RBA_COUNTERS["triton_sconv_hits"] += 1
                xc = x if x.is_contiguous() else x.contiguous()
                B, _, C = xc.shape
                dw_raw = self.weight_proj(dynamic_input)
                dwc = dw_raw if dw_raw.is_contiguous() else dw_raw.contiguous()
                out = torch.empty_like(xc)
                if B > 0:
                    has_m = cache.cur_conv_mask is not None
                    mc = cache.cur_conv_mask.float().contiguous() if has_m else xc
                    blk_c = 256
                    _dyn_sconv_decode_step_kernel[(B, triton.cdiv(C, blk_c))](
                        xc, st, sw, dwc, mc, out,
                        C=C, H=self.num_heads, D_H=C // self.num_heads,
                        INV_SCALE=1.0 / 3.0, HAS_MASK=has_m, BLOCK_C=blk_c, num_warps=4,
                    )
                return out

        dt = x.dtype
        B, T, C = x.shape
        dw = self.weight_proj(dynamic_input).float().view(B, T, self.num_heads, 1, self.k_sz)
        w = self.static_weight.float().T.view(self.num_heads, -1, self.k_sz) + dw

        xf = x.float()
        res = xf
        if cache is not None and cache.cur_conv_mask is not None:
            xf = xf * cache.cur_conv_mask.unsqueeze(-1)
        xt = xf.transpose(1, 2)
        if cache is not None:
            st = cache.conv_states[vis_idx][self.conv_idx]
            cat = torch.cat([st, xt], dim=-1)
            cache.conv_states[vis_idx][self.conv_idx].copy_(cat[:, :, -(self.k_sz - 1) :])
            if T == 1:
                win = cat.flip(-1).view(B, 1, self.num_heads, -1, self.k_sz)
                out = (win * w).sum(-1).reshape(B, 1, C)
                return ((out + res) / math.sqrt(2 * self.k_sz + 1)).to(dt)
        else:
            cat = F.pad(xt, (self.k_sz - 1, 0))

        win = cat.unfold(-1, self.k_sz, 1).flip(-1).transpose(1, 2).reshape(B, T, self.num_heads, -1, self.k_sz)
        if seq_idx is not None and cache is None:
            s_pad = torch.cat([seq_idx[:, :1].expand(-1, self.k_sz - 1), seq_idx], dim=1)
            s_win = s_pad.unfold(-1, self.k_sz, 1).flip(-1)
            win = win * (s_win == seq_idx.unsqueeze(-1))[:, :, None, None, :]
        out = (win * w).sum(-1).reshape(B, T, C)
        out = (out + res) / math.sqrt(2 * self.k_sz + 1)
        return out.to(dt)


class Inkling2QueryProj(nn.Module):
    def __init__(self, cfg: Inkling2Config, num_heads: int, head_dim: int, log_scaling: bool):
        super().__init__()
        self.head_dim = head_dim
        self.linear = nn.Linear(cfg.hidden_size, num_heads * head_dim, bias=False)
        self.norm = Inkling2ScaledL2Clip(
            num_heads, head_dim, cfg.qk_l2_clip_threshold,
            log_scaling=log_scaling, n_floor=cfg.log_scaling_n_floor, alpha=cfg.log_scaling_alpha,
        )

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        s = self.linear(x).view(*x.shape[:-1], -1, self.head_dim)
        return self.norm(s, position_ids).transpose(1, 2)


class Inkling2KVProj(nn.Module):
    def __init__(self, cfg: Inkling2Config, num_heads: int, head_dim: int, layer_idx: int, conv_idx: int, is_key: bool, dynamic: bool):
        super().__init__()
        self.head_dim = head_dim
        self.is_key = is_key
        self.threshold = cfg.qk_l2_clip_threshold
        self.eps = cfg.rms_norm_eps
        self.linear = nn.Linear(cfg.hidden_size, num_heads * head_dim, bias=False)
        self.sconv = (
            Inkling2DynamicShortConv(num_heads * head_dim, cfg.hidden_size, num_heads, cfg.sconv_kernel_size, layer_idx, conv_idx)
            if dynamic
            else Inkling2ShortConv(num_heads * head_dim, cfg.sconv_kernel_size, layer_idx, conv_idx)
        )

    def forward(self, x: torch.Tensor, cache: Inkling2Cache | None, vis_idx: int, seq_idx: torch.Tensor | None) -> torch.Tensor:
        s = self.linear(x)
        s = self.sconv(s, x, cache=cache, vis_idx=vis_idx, seq_idx=seq_idx)
        s = s.view(*s.shape[:-1], -1, self.head_dim)
        if self.is_key:
            s = _l2_clip_fast(s, None, None, self.threshold, log_scaling=False)
        else:
            s = rmsnorm_unweighted(s, self.eps)
        return s.transpose(1, 2)


class Inkling2GatedOutProj(nn.Module):
    def __init__(self, cfg: Inkling2Config, num_heads: int, head_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, num_heads * head_dim, bias=False)
        self.linear = nn.Linear(num_heads * head_dim, cfg.hidden_size, bias=False)

    def forward(self, attn_out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate_proj(x).float())
        return self.linear((attn_out.float() * g).to(attn_out.dtype))


class Inkling2Attention(nn.Module):
    def __init__(self, cfg: Inkling2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = cfg.is_sliding_layer(layer_idx)
        self.num_heads = cfg.swa_num_attention_heads if self.is_sliding else cfg.num_attention_heads
        self.num_kv_heads = cfg.swa_num_key_value_heads if self.is_sliding else cfg.num_key_value_heads
        self.head_dim = cfg.swa_head_dim if self.is_sliding else cfg.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads
        self.rel_extent = cfg.sliding_window_size if self.is_sliding else cfg.rel_extent
        self.scaling = self.head_dim ** -0.5

        self.q_proj = Inkling2QueryProj(cfg, self.num_heads, self.head_dim, log_scaling=not self.is_sliding)
        self.k_proj = Inkling2KVProj(cfg, self.num_kv_heads, self.head_dim, layer_idx, 0, is_key=True, dynamic=not self.is_sliding)
        self.v_proj = Inkling2KVProj(cfg, self.num_kv_heads, self.head_dim, layer_idx, 1, is_key=False, dynamic=not self.is_sliding)
        self.o_proj = Inkling2GatedOutProj(cfg, self.num_heads, self.head_dim)
        self.sink_proj = nn.Linear(cfg.hidden_size, self.num_heads, bias=False)
        self.relative_position_bias = Inkling2RelativePositionBias(cfg, self.num_heads, self.rel_extent, log_scaling=not self.is_sliding)

    def _decode_step_attn(
        self,
        q: torch.Tensor,
        q_in: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Inkling2Cache,
        vis_idx: int,
        k_seq: torch.Tensor,
        v_seq: torch.Tensor,
        g_end: int,
    ) -> torch.Tensor:
        """Exact zero-copy GQA + split-KV FlashDecoding for `T == 1` with attention sinks.

        For sliding layers (`kv_len <= rel_extent = 1024`) and short prefixes, computes GQA
        directly on `(B, kv_len, kv_heads, head_dim)` without `_repeat_kv` copies or `gather`.
        For global layers with `kv_len > rel_extent` (`position_bias == 0` identically on
        `0 .. kv_len - rel_extent - 1`), evaluates the bias-free prefix with `flash_attn_with_kvcache`
        and merges `(Prefix, 1024-Tail, Sink)` via exact float32 online log-sum-exp.
        """
        B = q.shape[0]
        H, H_kv, G, D = self.num_heads, self.num_kv_heads, self.n_rep, self.head_dim
        kv_len = k_seq.shape[1]
        tail_len = min(kv_len, self.rel_extent)
        pre_end = kv_len - tail_len

        rel_logits = self.relative_position_bias.compute_rel_logits(q_in, position_ids)
        tail_bias = rel_logits[:, :, 0, :tail_len].flip(-1)  # (B, H, tail_len) float32
        q_gqa = q[:, :, 0, :].view(B, H_kv, G, D)
        k_tail_t = k_seq[:, pre_end:, :, :].permute(0, 2, 3, 1)  # (B, H_kv, D, tail_len)
        tail_scores = torch.matmul(q_gqa, k_tail_t).reshape(B, H, tail_len).float() * self.scaling + tail_bias
        if cache.pad_lens is not None:
            tail_g_start = g_end - tail_len
            kv_g_tail = torch.arange(tail_g_start, g_end, device=q.device)
            valid_tail = kv_g_tail[None, :] >= cache.pad_lens[:, None]
            tail_scores = tail_scores.masked_fill(~valid_tail[:, None, :], float("-inf"))

        sinks = self.sink_proj(q_in[:, 0, :]).float()  # (B, H)
        v_tail = v_seq[:, pre_end:, :, :].permute(0, 2, 1, 3)  # (B, H_kv, tail_len, D)

        if pre_end == 0:
            comb = torch.cat([tail_scores, sinks.unsqueeze(-1)], dim=-1)
            probs = F.softmax(comb, dim=-1)[..., :-1].to(q.dtype)
            return torch.matmul(probs.view(B, H_kv, G, tail_len), v_tail).reshape(B, 1, H, D)

        if q.is_cuda and _HAS_FA_KVCACHE and q.dtype in (torch.float16, torch.bfloat16):
            q_fa = q.transpose(1, 2)  # (B, 1, H, D)
            pre_seqlens = torch.full((B,), pre_end, dtype=torch.int32, device=q.device)
            leftpad_i32 = cache.pad_lens_i32.clamp(max=pre_end) if cache.pad_lens_i32 is not None else None
            out_pre_bf16, lse_pre_raw = _flash_attn_with_kvcache(
                q_fa,
                cache.k_cache[vis_idx],
                cache.v_cache[vis_idx],
                cache_seqlens=pre_seqlens,
                cache_leftpad=leftpad_i32,
                softmax_scale=self.scaling,
                causal=False,
                return_softmax_lse=True,
            )
            if cache.pad_lens is not None:
                has_pre = (cache.pad_lens < pre_end).unsqueeze(1)
                lse_pre = torch.where(has_pre, lse_pre_raw.squeeze(-1), float("-inf"))
                out_pre = torch.where(has_pre.unsqueeze(-1), out_pre_bf16[:, 0].float(), 0.0)
            else:
                lse_pre = lse_pre_raw.squeeze(-1)
                out_pre = out_pre_bf16[:, 0].float()
        else:
            k_pre_t = k_seq[:, :pre_end, :, :].permute(0, 2, 3, 1)
            pre_scores = torch.matmul(q_gqa, k_pre_t).reshape(B, H, pre_end).float() * self.scaling
            if cache.pad_lens is not None:
                kv_g_pre = torch.arange(0, pre_end, device=q.device)
                valid_pre = kv_g_pre[None, :] >= cache.pad_lens[:, None]
                pre_scores = pre_scores.masked_fill(~valid_pre[:, None, :], float("-inf"))
            lse_pre = torch.logsumexp(pre_scores, dim=-1)
            has_pre_f = torch.isfinite(lse_pre)
            p_pre = torch.where(has_pre_f.unsqueeze(-1), torch.exp(pre_scores - lse_pre.clamp(min=-1e30).unsqueeze(-1)), 0.0).to(q.dtype)
            v_pre = v_seq[:, :pre_end, :, :].permute(0, 2, 1, 3)
            out_pre = torch.matmul(p_pre.view(B, H_kv, G, pre_end), v_pre).reshape(B, H, D).float()

        lse_tail = torch.logsumexp(tail_scores, dim=-1)
        m = torch.maximum(torch.maximum(lse_pre, lse_tail), sinks)
        denom = torch.exp(lse_pre - m) + torch.exp(lse_tail - m) + torch.exp(sinks - m)
        w_pre = (torch.exp(lse_pre - m) / denom).unsqueeze(-1)
        probs_tail = (torch.exp(tail_scores - m.unsqueeze(-1)) / denom.unsqueeze(-1)).to(q.dtype)
        out_tail = torch.matmul(probs_tail.view(B, H_kv, G, tail_len), v_tail).reshape(B, H, D).float()
        return (w_pre * out_pre + out_tail).to(q.dtype).unsqueeze(1)

    def _decode_graph_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_in: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Inkling2Cache,
        vis_idx: int,
    ) -> torch.Tensor:
        """100% static-shape `CUDAGraph`-capturable `T == 1` ring-buffer + split-KV FlashDecoding."""
        B = q.shape[0]
        H, H_kv, G, D = self.num_heads, self.num_kv_heads, self.n_rep, self.head_dim
        L_t = self.rel_extent
        kt = k[:, :, 0, :]
        vt = v[:, :, 0, :]
        t_idx = cache.graph_cur_idx
        k_buf = cache.k_cache[vis_idx]
        v_buf = cache.v_cache[vis_idx]

        write_slot = t_idx.remainder(L_t) if self.is_sliding else t_idx
        if self.is_sliding and getattr(cache, "ring_bhsd", False) and _RBA_ZERO_COPY_RING and _RBA_BHSD_RING:
            RBA_COUNTERS["zero_copy_ring_hits"] += 1
            RBA_COUNTERS["bhsd_ring_hits"] += 1
            w_idx = write_slot.view(1, 1, 1, 1).expand(B, H_kv, 1, D)
            k_buf.scatter_(2, w_idx, k)
            v_buf.scatter_(2, w_idx, v)
            dist = (t_idx - cache.ring_iota).remainder(L_t)
            g_pos = t_idx - dist
            valid_ring = g_pos.unsqueeze(0) >= cache.eff_pad_lens.unsqueeze(1)
            rel_logits = self.relative_position_bias.compute_rel_logits(q_in, position_ids)
            ring_bias = rel_logits[:, :, 0, :].index_select(-1, dist)
            q_gqa = q[:, :, 0, :].reshape(B * H_kv, G, D)
            k_flat = k_buf.view(B * H_kv, L_t, D).transpose(1, 2)
            ring_scores = torch.bmm(q_gqa, k_flat).view(B, H, L_t).float() * self.scaling + ring_bias
            ring_scores = ring_scores.masked_fill(~valid_ring[:, None, :], float("-inf"))
            sinks = self.sink_proj(q_in[:, 0, :]).float()
            comb = torch.cat([ring_scores, sinks.unsqueeze(-1)], dim=-1)
            probs = F.softmax(comb, dim=-1)[..., :-1].to(q.dtype)
            v_flat = v_buf.view(B * H_kv, L_t, D)
            return torch.bmm(probs.reshape(B * H_kv, G, L_t), v_flat).view(B, 1, H, D)

        w_idx = write_slot.view(1, 1, 1, 1).expand(B, 1, H_kv, D)
        k_buf.scatter_(1, w_idx, kt.unsqueeze(1))
        v_buf.scatter_(1, w_idx, vt.unsqueeze(1))

        if self.is_sliding and _RBA_ZERO_COPY_RING:
            RBA_COUNTERS["zero_copy_ring_hits"] += 1
            dist = (t_idx - cache.ring_iota).remainder(L_t)
            g_pos = t_idx - dist
            valid_ring = g_pos.unsqueeze(0) >= cache.eff_pad_lens.unsqueeze(1)
            rel_logits = self.relative_position_bias.compute_rel_logits(q_in, position_ids)
            ring_bias = rel_logits[:, :, 0, :].index_select(-1, dist)
            q_gqa = q[:, :, 0, :].view(B, H_kv, G, D)
            ring_scores = torch.matmul(q_gqa, k_buf.permute(0, 2, 3, 1)).reshape(B, H, L_t).float() * self.scaling + ring_bias
            ring_scores = ring_scores.masked_fill(~valid_ring[:, None, :], float("-inf"))
            sinks = self.sink_proj(q_in[:, 0, :]).float()
            comb = torch.cat([ring_scores, sinks.unsqueeze(-1)], dim=-1)
            probs = F.softmax(comb, dim=-1)[..., :-1].to(q.dtype)
            return torch.matmul(probs.view(B, H_kv, G, L_t), v_buf.permute(0, 2, 1, 3)).reshape(B, 1, H, D)

        g_pos = t_idx - cache.tail_offsets
        valid_tail = g_pos.unsqueeze(0) >= cache.eff_pad_lens.unsqueeze(1)
        slot_idx = g_pos.remainder(L_t) if self.is_sliding else g_pos.clamp(min=0)
        k_tail = k_buf.index_select(1, slot_idx)
        v_tail = v_buf.index_select(1, slot_idx).permute(0, 2, 1, 3)

        rel_logits = self.relative_position_bias.compute_rel_logits(q_in, position_ids)
        tail_bias = rel_logits[:, :, 0, :].flip(-1)
        q_gqa = q[:, :, 0, :].view(B, H_kv, G, D)
        tail_scores = torch.matmul(q_gqa, k_tail.permute(0, 2, 3, 1)).reshape(B, H, L_t).float() * self.scaling + tail_bias
        tail_scores = tail_scores.masked_fill(~valid_tail[:, None, :], float("-inf"))
        sinks = self.sink_proj(q_in[:, 0, :]).float()

        if self.is_sliding:
            comb = torch.cat([tail_scores, sinks.unsqueeze(-1)], dim=-1)
            probs = F.softmax(comb, dim=-1)[..., :-1].to(q.dtype)
            return torch.matmul(probs.view(B, H_kv, G, L_t), v_tail).reshape(B, 1, H, D)

        pre_end = (t_idx + 1 - L_t).clamp(min=0).to(torch.int32).expand(B).contiguous()
        lp_i32 = torch.minimum(cache.eff_pad_lens_i32, pre_end)
        out_pre_bf16, lse_pre_raw = _flash_attn_with_kvcache(
            q.transpose(1, 2),
            k_buf,
            v_buf,
            cache_seqlens=pre_end,
            cache_leftpad=lp_i32,
            softmax_scale=self.scaling,
            causal=False,
            return_softmax_lse=True,
        )
        has_pre = (cache.eff_pad_lens_i32 < pre_end).unsqueeze(1)
        lse_pre = torch.where(has_pre, lse_pre_raw.squeeze(-1), float("-inf"))
        out_pre = torch.where(has_pre.unsqueeze(-1), out_pre_bf16[:, 0].float(), 0.0)

        lse_tail = torch.logsumexp(tail_scores, dim=-1)
        m_val = torch.maximum(torch.maximum(lse_pre, lse_tail), sinks)
        denom = torch.exp(lse_pre - m_val) + torch.exp(lse_tail - m_val) + torch.exp(sinks - m_val)
        w_pre = (torch.exp(lse_pre - m_val) / denom).unsqueeze(-1)
        probs_tail = (torch.exp(tail_scores - m_val.unsqueeze(-1)) / denom.unsqueeze(-1)).to(q.dtype)
        out_tail = torch.matmul(probs_tail.view(B, H_kv, G, L_t), v_tail).reshape(B, H, D).float()
        return (w_pre * out_pre + out_tail).to(q.dtype).unsqueeze(1)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Inkling2Cache | None,
        vis_idx: int,
        seq_idx: torch.Tensor | None,
        attn_backend: str,
        eager_mask: torch.Tensor | None,
        rel_dist: torch.Tensor | None,
        block_mask: Any,
    ) -> torch.Tensor:
        B, T, _ = q_in.shape
        q = self.q_proj(q_in, position_ids)
        k = self.k_proj(k_in, cache=cache, vis_idx=vis_idx, seq_idx=seq_idx)
        v = self.v_proj(v_in, cache=cache, vis_idx=vis_idx, seq_idx=seq_idx)

        if cache is not None and cache.graph_mode and T == 1 and attn_backend != "eager_ref":
            ao = self._decode_graph_attn(q, k, v, q_in, position_ids, cache, vis_idx)
            return self.o_proj(ao.reshape(B, 1, -1), q_in)

        if cache is not None:
            k_seq, v_seq, g_end = cache.update_kv(vis_idx, k, v)
            if T == 1 and attn_backend != "eager_ref":
                ao = self._decode_step_attn(q, q_in, position_ids, cache, vis_idx, k_seq, v_seq, g_end)
            else:
                k_t = k_seq.transpose(1, 2)
                v_t = v_seq.transpose(1, 2)
                kv_len = k_t.shape[2]
                q_g = torch.arange(g_end - T, g_end, device=q.device)
                kv_g = torch.arange(g_end - kv_len, g_end, device=q.device)
                rel_dist_eff = q_g[:, None] - kv_g[None, :]
                valid_c = ((rel_dist_eff >= 0) & ((not self.is_sliding) | (rel_dist_eff < self.rel_extent))) if T > 1 else None
                if cache.pad_lens is not None:
                    valid_kv = kv_g[None, :] >= cache.pad_lens[:, None]
                    valid_all = (valid_c[None, None, :, :] & valid_kv[:, None, None, :]) if valid_c is not None else valid_kv[:, None, None, :]
                    c_mask = torch.where(valid_all, 0.0, float("-inf")).to(q.dtype)
                elif valid_c is not None:
                    c_mask = torch.where(valid_c, 0.0, float("-inf")).to(q.dtype)[None, None]
                else:
                    c_mask = None
                pos_bias = self.relative_position_bias.forward_eager(q_in, rel_dist_eff, position_ids)
                sinks = self.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)
                ao = _eager_attn_with_sinks(q, k_t, v_t, pos_bias, sinks, c_mask, self.scaling, self.n_rep)
        elif attn_backend == "flex" and _HAS_FLEX and block_mask is not None:
            rel_logits = self.relative_position_bias.compute_rel_logits(q_in, position_ids)
            sinks = self.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)
            ao = _flex_attn_with_sinks(q, k, v, rel_logits, sinks, block_mask, self.scaling, self.rel_extent)
        else:
            assert rel_dist is not None
            pos_bias = self.relative_position_bias.forward_eager(q_in, rel_dist, position_ids)
            sinks = self.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)
            ao = _eager_attn_with_sinks(q, k, v, pos_bias, sinks, eager_mask, self.scaling, self.n_rep)

        return self.o_proj(ao.reshape(B, T, -1), q_in)


class Inkling2TopKRouter(nn.Module):
    def __init__(self, cfg: Inkling2Config):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.num_experts = cfg.n_routed_experts
        self.route_scale = cfg.route_scale
        self.weight = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.hidden_size, dtype=torch.float32))
        self.register_buffer("e_score_correction_bias", torch.zeros(cfg.n_routed_experts, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        idx = torch.topk(scores + self.e_score_correction_bias.float(), self.top_k, dim=-1, sorted=False).indices
        w = scores.gather(1, idx)
        w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * self.route_scale
        return w, idx


class Inkling2Experts(nn.Module):
    def __init__(self, cfg: Inkling2Config):
        super().__init__()
        self.num_experts = cfg.n_routed_experts
        self.gate_cap = cfg.mlp_gate_softcap
        self.up_cap = cfg.mlp_up_softcap
        self.gate_up_proj = nn.Parameter(torch.empty(cfg.n_routed_experts, 2 * cfg.intermediate_size, cfg.hidden_size))
        self.down_proj = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size))

    def forward(self, x: torch.Tensor, top_k_idx: torch.Tensor, top_k_w: torch.Tensor) -> torch.Tensor:
        N, D = x.shape
        K = top_k_idx.shape[1]
        if N == 0:
            return x

        is_capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
        swiglu_fn = _softcap_swiglu_fast

        if x.is_cuda and N <= 2 and (not self.training):
            fe = top_k_idx.reshape(-1)
            w13_s = self.gate_up_proj.index_select(0, fe).to(x.dtype)
            w2_s = self.down_proj.index_select(0, fe).to(x.dtype)
            xr = x.unsqueeze(1).expand(N, K, D).reshape(N * K, D, 1)
            gu = torch.bmm(w13_s, xr).squeeze(-1)
            act = swiglu_fn(gu, self.gate_cap, self.up_cap)
            y = torch.bmm(w2_s, act.unsqueeze(-1)).squeeze(-1)
            return (y.view(N, K, D).float() * top_k_w.unsqueeze(-1)).sum(dim=1).to(x.dtype)

        flat_exp = top_k_idx.reshape(-1)
        flat_tok = torch.arange(N, device=x.device).unsqueeze(1).expand(N, K).reshape(-1)
        flat_w = top_k_w.reshape(-1)

        if x.is_cuda and hasattr(torch, "_grouped_mm"):
            order = torch.argsort(flat_exp)
            s_exp = flat_exp[order]
            s_tok = flat_tok[order]
            s_w = flat_w[order]

            if is_capturing or (not self.training):
                exp_grid = torch.arange(self.num_experts, device=x.device).unsqueeze(1)
                counts = (s_exp.unsqueeze(0) == exp_grid).sum(dim=1, dtype=torch.int32)
                offs = counts.cumsum(0, dtype=torch.int32)
            else:
                counts = torch.bincount(s_exp, minlength=self.num_experts)
                offs = counts.cumsum(0, dtype=torch.int32)
            xs = x[s_tok]
            w13 = self.gate_up_proj.to(xs.dtype)
            w2 = self.down_proj.to(xs.dtype)

            gu = torch._grouped_mm(xs, w13.transpose(1, 2), offs=offs)
            act = swiglu_fn(gu, self.gate_cap, self.up_cap)
            y = torch._grouped_mm(act, w2.transpose(1, 2), offs=offs).float() * s_w.unsqueeze(-1)

            out = torch.zeros(N, D, dtype=torch.float32, device=x.device)
            out.index_add_(0, s_tok, y)
            return out.to(x.dtype)

        # Portable CPU/fallback reference for unit testing
        out = torch.zeros(N, D, dtype=torch.float32, device=x.device)
        w13 = self.gate_up_proj.to(x.dtype)
        w2 = self.down_proj.to(x.dtype)
        for e in range(self.num_experts):
            mask = flat_exp == e
            if not bool(mask.any()):
                continue
            toks = flat_tok[mask]
            ws = flat_w[mask]
            gu = F.linear(x[toks], w13[e])
            g, u = gu.chunk(2, dim=-1)
            gf, uf = g.float(), u.float()
            act = (_softcap(gf, self.gate_cap) * torch.sigmoid(gf) * _softcap(uf, self.up_cap)).to(x.dtype)
            y = F.linear(act, w2[e]).float() * ws.unsqueeze(-1)
            out.index_add_(0, toks, y)
        return out.to(x.dtype)


class Inkling2SparseMoeBlock(nn.Module):
    def __init__(self, cfg: Inkling2Config):
        super().__init__()
        self.gate = Inkling2TopKRouter(cfg)
        self.experts = Inkling2Experts(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        w, idx = self.gate(flat)
        return self.experts(flat, idx, w).reshape(B, T, D)


class Inkling2BlockAttnRes(nn.Module):
    def __init__(self, dim: int, num_queries: int = 1, eps: float = 1e-6):
        super().__init__()
        shape = (dim,) if num_queries == 1 else (num_queries, dim)
        self.query = nn.Parameter(torch.zeros(*shape, dtype=torch.float32))
        self.eps = eps
        self.center_ref = True

    def forward(
        self,
        block_states: torch.Tensor,
        partial: torch.Tensor,
        h_carry: torch.Tensor | None = None,
        gamma_h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if (
            _HAS_TRITON
            and _RBA_TRITON_ATTNRES
            and partial.is_cuda
            and (not torch.is_grad_enabled())
            and partial.shape[-1] <= 4096
            and block_states.shape[-2] <= 15
        ):
            RBA_COUNTERS["triton_attnres_hits"] += 1
            q = self.query.view(-1, partial.shape[-1])
            out = _attnres_2d_triton_fwd(
                q, block_states, partial, h_carry, gamma_h,
                eps=self.eps, center_ref=self.center_ref,
            )
            return out.unbind(-2)
        stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2)
        q = self.query.float().view(-1, stacked.shape[-1])
        out = attnres_2d_pool(q, stacked, h_carry, gamma_h, eps=self.eps, center_ref=self.center_ref)
        return out.unbind(-2)


class Inkling2MessageAttnRes(nn.Module):
    def __init__(self, num_loop_layers: int, dim: int, eps: float = 1e-6):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(num_loop_layers, 4, dim, dtype=torch.float32))
        self.eps = eps
        self.center_ref = True

    def forward(
        self,
        block_states: torch.Tensor,
        partial: torch.Tensor,
        loop_layer_idx: int,
        h_carry: torch.Tensor | None = None,
        gamma_h: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            _HAS_TRITON
            and _RBA_TRITON_ATTNRES
            and partial.is_cuda
            and (not torch.is_grad_enabled())
            and partial.shape[-1] <= 4096
            and block_states.shape[-2] <= 15
        ):
            RBA_COUNTERS["triton_attnres_hits"] += 1
            return _attnres_2d_triton_fwd(
                self.query[loop_layer_idx], block_states, partial, h_carry, gamma_h,
                eps=self.eps, center_ref=self.center_ref,
            )
        stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2)
        q = self.query[loop_layer_idx].float()
        return attnres_2d_pool(q, stacked, h_carry, gamma_h, eps=self.eps, center_ref=self.center_ref)


class Inkling2MessageGate(nn.Module):
    def __init__(self, dim: int, rank: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * dim, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, dim, bias=False, dtype=torch.float32)
        self.message_gate_proj = nn.Linear(rank, dim, bias=False, dtype=torch.float32)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        hf, mf = h.float(), msg.float()
        cat = torch.cat([rmsnorm_unweighted(hf, self.eps), rmsnorm_unweighted(mf, self.eps)], dim=-1)
        g = self.down_proj(cat.to(self.down_proj.weight.dtype)).float()
        fg = torch.tanh(F.linear(g, self.forget_gate_proj.weight.float()))
        mg = torch.tanh(F.linear(g, self.message_gate_proj.weight.float()))
        return (1.0 - fg) * hf + mg * mf


class Inkling2DecoderLayer(nn.Module):
    def __init__(self, cfg: Inkling2Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = cfg.is_sliding_layer(layer_idx)
        self.is_loop = cfg.loop_layer_index_start <= layer_idx < cfg.loop_layer_index_end
        self.is_block_boundary = (layer_idx % cfg.n_layers_per_attn_res_block) == 0

        if layer_idx > 0:
            self.attention_input = Inkling2BlockAttnRes(cfg.hidden_size, num_queries=(1 if self.is_sliding else 3), eps=cfg.rms_norm_eps)
        else:
            self.attention_input = None
        self.mlp_input = Inkling2BlockAttnRes(cfg.hidden_size, num_queries=1, eps=cfg.rms_norm_eps)

        self.self_attn = Inkling2Attention(cfg, layer_idx)
        self.mlp = Inkling2SparseMoeBlock(cfg)

        if self.is_sliding:
            self.input_layernorm = Inkling2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        else:
            self.q_input_layernorm = Inkling2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.k_input_layernorm = Inkling2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.v_input_layernorm = Inkling2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = Inkling2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

        self.post_attention_convolution = Inkling2ShortConv(cfg.hidden_size, cfg.sconv_kernel_size, layer_idx, 2)
        self.post_mlp_convolution = Inkling2ShortConv(cfg.hidden_size, cfg.sconv_kernel_size, layer_idx, 3)

        if self.is_loop:
            self.q_message_gate = Inkling2MessageGate(cfg.hidden_size, cfg.loop_gate_rank, cfg.rms_norm_eps)
            self.k_message_gate = Inkling2MessageGate(cfg.hidden_size, cfg.loop_gate_rank, cfg.rms_norm_eps)
            self.v_message_gate = Inkling2MessageGate(cfg.hidden_size, cfg.loop_gate_rank, cfg.rms_norm_eps)
            self.mlp_message_gate = Inkling2MessageGate(cfg.hidden_size, cfg.loop_gate_rank, cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        position_ids: torch.Tensor,
        messages: torch.Tensor | None = None,
        ws_messages: torch.Tensor | None = None,
        gamma_ws: torch.Tensor | None = None,
        cache: Inkling2Cache | None = None,
        vis_idx: int = 0,
        seq_idx: torch.Tensor | None = None,
        attn_backend: str = "eager",
        eager_mask: torch.Tensor | None = None,
        rel_dist: torch.Tensor | None = None,
        block_mask: Any = None,
        h_carry: torch.Tensor | None = None,
        g_h_att: torch.Tensor | None = None,
        g_h_mlp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dt = hidden_states.dtype
        block_res = hidden_states

        use_ws = (messages is None) and (ws_messages is not None) and (gamma_ws is not None) and self.is_loop
        if use_ws:
            ws_valid = (ws_messages.float().square().mean(dim=(-1, -2)) > 1e-12).float().unsqueeze(-1)
            gq0, gk0, gv0, gm0 = torch.tanh(gamma_ws.float()).unbind(0)
            gq, gk, gv, gm = gq0 * ws_valid, gk0 * ws_valid, gv0 * ws_valid, gm0 * ws_valid
        else:
            gq = gk = gv = gm = None

        if self.is_sliding:
            h_in = (
                self.attention_input(block_states, hidden_states, h_carry=h_carry, gamma_h=g_h_att)[0]
                if self.attention_input is not None
                else hidden_states
            )
            if messages is None and not use_ws:
                qh = kh = vh = self.input_layernorm(h_in).to(dt)
            elif use_ws:
                qm, km, vm, _ = ws_messages.unbind(-2)
                hf = h_in.float()
                qh = self.input_layernorm(hf + gq * (self.q_message_gate(h_in, qm) - hf)).to(dt)
                kh = self.input_layernorm(hf + gk * (self.k_message_gate(h_in, km) - hf)).to(dt)
                vh = self.input_layernorm(hf + gv * (self.v_message_gate(h_in, vm) - hf)).to(dt)
            else:
                qm, km, vm, _ = messages.unbind(-2)
                qh = self.input_layernorm(self.q_message_gate(h_in, qm)).to(dt)
                kh = self.input_layernorm(self.k_message_gate(h_in, km)).to(dt)
                vh = self.input_layernorm(self.v_message_gate(h_in, vm)).to(dt)
        else:
            if self.attention_input is None:
                qh0 = kh0 = vh0 = hidden_states
            else:
                qh0, kh0, vh0 = self.attention_input(block_states, hidden_states, h_carry=h_carry, gamma_h=g_h_att)
            if messages is not None:
                qm, km, vm, _ = messages.unbind(-2)
                qh0 = self.q_message_gate(qh0, qm)
                kh0 = self.k_message_gate(kh0, km)
                vh0 = self.v_message_gate(vh0, vm)
            elif use_ws:
                qm, km, vm, _ = ws_messages.unbind(-2)
                qf, kf, vf = qh0.float(), kh0.float(), vh0.float()
                qh0 = qf + gq * (self.q_message_gate(qh0, qm) - qf)
                kh0 = kf + gk * (self.k_message_gate(kh0, km) - kf)
                vh0 = vf + gv * (self.v_message_gate(vh0, vm) - vf)
            qh = self.q_input_layernorm(qh0).to(dt)
            kh = self.k_input_layernorm(kh0).to(dt)
            vh = self.v_input_layernorm(vh0).to(dt)

        y_att = self.self_attn(
            qh, kh, vh, position_ids=position_ids, cache=cache, vis_idx=vis_idx, seq_idx=seq_idx,
            attn_backend=attn_backend, eager_mask=eager_mask, rel_dist=rel_dist, block_mask=block_mask,
        )
        y_att = self.post_attention_convolution(y_att, cache=cache, vis_idx=vis_idx, seq_idx=seq_idx)

        res = y_att.float()
        if self.is_block_boundary:
            block_states = torch.cat([block_states, block_res.unsqueeze(-2)], dim=-2)
        else:
            res = block_res.float() + res

        m_in = self.mlp_input(block_states, res, h_carry=h_carry, gamma_h=g_h_mlp)[0]
        if messages is not None:
            m_in = self.mlp_message_gate(m_in, messages[..., 3, :])
        elif use_ws:
            mf = m_in.float()
            m_in = mf + gm * (self.mlp_message_gate(m_in, ws_messages[..., 3, :]) - mf)
        y_mlp = self.mlp(self.post_attention_layernorm(m_in).to(dt))
        y_mlp = self.post_mlp_convolution(y_mlp, cache=cache, vis_idx=vis_idx, seq_idx=seq_idx)
        return (res + y_mlp.float()).to(dt)


class Inkling2TextModel(nn.Module):
    def __init__(self, cfg: Inkling2Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = Inkling2NormedEmbedding(cfg.vocab_size, cfg.hidden_size, cfg.pad_token_id, cfg.rms_norm_eps)
        self.layers = nn.ModuleList([Inkling2DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = Inkling2RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.final_input = Inkling2BlockAttnRes(cfg.hidden_size, num_queries=1, eps=cfg.rms_norm_eps)
        self.message_input = Inkling2MessageAttnRes(cfg.loop_layer_index_end - cfg.loop_layer_index_start, cfg.hidden_size, cfg.rms_norm_eps)


class AttnRes2DLoopedMoE(nn.Module):
    """26.4B Looped MoE (`TML-d24-varloop-research`) retrofitted with Unified 2D-AttnRes.

    Modes:
      - `"std"`: Stock TML-d24-varloop (0 added params, P = 1..5 vertical passes).
      - `"attnres_2d_minimal"`: Core-Only `[L/4, 3L/4]` Half-Model Jacobi + 0-parameter fixed
        multi-timescale buffer `λ = linspace(0.25, 0.95, D)` + single `1×D` carry `H_t`
        (24–36 scalars = 96–144 B at P=2,3 with `core_att_only=True`; 60–72 scalars = 240–288 B
        at P=1 with `keep_ws=True`; +0 B KV).
      - `"attnres_2d"` / `"loop_2d"`: Unified 2D-AttnRes Pool + 1-Line Contractive Gate λ at `3L/4`
        (2,448 scalars = 9.8 KB fp32 at P=1; 2,520 scalars = 10.1 KB at P=2; +0 B KV).
      - `"attnres_2d_grid"`: Pass-aligned 2D-AttnRes Pool + per-pass Contractive Gate λ at `3L/4`
        (4,728 scalars = 18.9 KB at P=2; 7,104 scalars = 28.4 KB fp32 at P=3; +0 B KV).
    """

    VALID_MODES = (
        "std",
        "loop_2d",
        "attnres_2d",
        "attnres_2d_grid",
        "attnres_2d_minimal",
    )
    EXTRA_PREFIXES = ("g_h_", "theta_lambda")

    def __init__(
        self,
        cfg: Inkling2Config,
        mode: str = "attnres_2d",
        msg0_pool_init: float = 0.35,
        grad_checkpoint: bool = False,
        attn_backend: str = "flex",
        core_only_jacobi: bool | None = None,
        fixed_lambda: bool | None = None,
        const_lambda: float | None = None,
        core_att_only: bool = False,
        keep_ws: bool = False,
    ):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {self.VALID_MODES}")
        if mode == "loop_2d":
            mode = "attnres_2d_grid" if cfg.loop_num_passes >= 3 else "attnres_2d"
        self.cfg = cfg
        self.mode = mode
        self.is_minimal = mode == "attnres_2d_minimal"
        self.keep_ws = bool(keep_ws)
        self.has_carry = mode != "std"
        self.has_ws = bool(mode == "attnres_2d" or (self.is_minimal and self.keep_ws))
        self.is_grid = mode == "attnres_2d_grid"
        self.core_only_jacobi = bool(self.is_minimal if core_only_jacobi is None else core_only_jacobi)
        self.fixed_lambda = bool(self.is_minimal if fixed_lambda is None else fixed_lambda)
        self.const_lambda = float(const_lambda) if const_lambda is not None else None
        self.core_att_only = bool(core_att_only)
        self._cached_fixed_lam: torch.Tensor | None = None
        self.msg0_pool_init = float(msg0_pool_init)
        self.grad_checkpoint = grad_checkpoint
        self.attn_backend = (
            "eager_ref"
            if attn_backend == "eager_ref"
            else ("flex" if (attn_backend == "flex" and _HAS_FLEX) else "eager")
        )

        self.model = Inkling2TextModel(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.unpadded_vocab_size, bias=False)

        self.loop_start = cfg.loop_layer_index_start      # 6
        self.loop_end = cfg.loop_layer_index_end          # 18 == 3L/4
        self.core_len = self.loop_end - self.loop_start   # 12
        self.post_len = cfg.num_hidden_layers - self.loop_end  # 6
        self.loop_passes = cfg.loop_num_passes

        if self.has_carry:
            dim = cfg.hidden_size
            if self.is_minimal:
                # Minimal Core-Only [L/4, 3L/4]: Prelude, Postlude, and cross-pass msg_pool are all None.
                self.register_parameter("g_h_pre_att", None)
                self.register_parameter("g_h_pre_mlp", None)
                self.g_h_core_att = nn.Parameter(torch.zeros(self.core_len, self.loop_passes, dtype=torch.float32))
                if self.core_att_only:
                    self.register_parameter("g_h_core_mlp", None)
                else:
                    self.g_h_core_mlp = nn.Parameter(torch.zeros(self.core_len, self.loop_passes, dtype=torch.float32))
                self.register_parameter("g_h_post_att", None)
                self.register_parameter("g_h_post_mlp", None)
                self.register_parameter("g_h_final", None)
                if self.has_ws:
                    self.g_h_msg0 = nn.Parameter(torch.zeros(self.core_len, 4, dtype=torch.float32))
                else:
                    self.register_parameter("g_h_msg0", None)
                self.register_parameter("g_h_msg0_pool", None)
                self.register_parameter("g_h_msg_pool", None)
            else:
                # Zero-initialized scalar gates into every native BlockAttnRes & MessageAttnRes pool
                self.g_h_pre_att = nn.Parameter(torch.zeros(self.loop_start - 1, dtype=torch.float32))
                self.g_h_pre_mlp = nn.Parameter(torch.zeros(self.loop_start, dtype=torch.float32))
                self.g_h_core_att = nn.Parameter(torch.zeros(self.core_len, self.loop_passes, dtype=torch.float32))
                self.g_h_core_mlp = nn.Parameter(torch.zeros(self.core_len, self.loop_passes, dtype=torch.float32))
                self.g_h_post_att = nn.Parameter(torch.zeros(self.post_len, dtype=torch.float32))
                self.g_h_post_mlp = nn.Parameter(torch.zeros(self.post_len, dtype=torch.float32))
                self.g_h_final = nn.Parameter(torch.zeros((), dtype=torch.float32))

                if self.has_ws:
                    # Pass-0 MessageGate cross-token read
                    self.g_h_msg0 = nn.Parameter(torch.zeros(self.core_len, 4, dtype=torch.float32))
                    self.g_h_msg0_pool = nn.Parameter(torch.full((self.core_len, 4), self.msg0_pool_init, dtype=torch.float32))
                else:
                    self.register_parameter("g_h_msg0", None)
                    self.register_parameter("g_h_msg0_pool", None)
                if self.loop_passes > 1:
                    self.g_h_msg_pool = nn.Parameter(torch.zeros(self.core_len, self.loop_passes - 1, 4, dtype=torch.float32))
                else:
                    self.register_parameter("g_h_msg_pool", None)

            if self.fixed_lambda:
                self.register_parameter("theta_lambda", None)
            else:
                lam_init = (
                    torch.full((dim,), math.log(self.const_lambda / (1.0 - self.const_lambda)), dtype=torch.float32)
                    if self.const_lambda is not None
                    else init_multiscale_lambda_logits(dim, 0.25, 0.95)
                )
                if self.is_grid:
                    lam_init = lam_init.unsqueeze(0).repeat(self.loop_passes, 1)
                self.theta_lambda = nn.Parameter(lam_init)
        else:
            for pname in (
                "g_h_pre_att", "g_h_pre_mlp", "g_h_core_att", "g_h_core_mlp",
                "g_h_post_att", "g_h_post_mlp", "g_h_final",
                "g_h_msg0", "g_h_msg0_pool", "g_h_msg_pool", "theta_lambda",
            ):
                self.register_parameter(pname, None)

    def count_added_params(self) -> int:
        if not self.has_carry:
            return 0
        return int(sum(p.numel() for n, p in self.named_parameters() if n.startswith(self.EXTRA_PREFIXES) and p.requires_grad))

    def _zero_carry(self, B: int, T: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if self.is_grid:
            return torch.zeros(B, T, self.loop_passes, self.cfg.hidden_size, dtype=dtype, device=device)
        return torch.zeros(B, T, self.cfg.hidden_size, dtype=dtype, device=device)

    @staticmethod
    def _adapt_extra_state(st: dict[str, torch.Tensor], inst: "AttnRes2DLoopedMoE") -> dict[str, torch.Tensor]:
        """Adapt `g_h_core_*`, `g_h_msg_pool`, and `theta_lambda` across elastic `VarLoop` depths (`P = 1..5`)."""
        adapted: dict[str, torch.Tensor] = {}
        target_p = inst.loop_passes
        for k, v in st.items():
            if not inst.has_ws and k in ("g_h_msg0", "g_h_msg0_pool"):
                continue
            if k == "theta_lambda":
                if inst.theta_lambda is None:
                    continue
                if inst.is_grid:
                    if v.ndim == 1:
                        adapted[k] = v.unsqueeze(0).expand(target_p, -1).contiguous()
                    elif v.shape[0] == target_p:
                        adapted[k] = v
                    elif v.shape[0] > target_p:
                        adapted[k] = v[:target_p].contiguous()
                    else:
                        pad_r = v[-1:].expand(target_p - v.shape[0], -1)
                        adapted[k] = torch.cat([v, pad_r], dim=0).contiguous()
                else:
                    adapted[k] = v[-1].contiguous() if v.ndim == 2 else v
                continue
            if k in ("g_h_core_att", "g_h_core_mlp") and v.ndim == 2:
                src_p = v.shape[1]
                if src_p == target_p:
                    adapted[k] = v
                elif src_p > target_p:
                    adapted[k] = v[:, :target_p].contiguous()
                else:
                    pad_cols = v[:, -1:].expand(-1, target_p - src_p)
                    adapted[k] = torch.cat([v, pad_cols], dim=1).contiguous()
            elif k == "g_h_msg_pool":
                if target_p <= 1 or inst.g_h_msg_pool is None:
                    continue
                need_m = target_p - 1
                src_m = v.shape[1]
                if src_m == need_m:
                    adapted[k] = v
                elif src_m > need_m:
                    adapted[k] = v[:, :need_m, :].contiguous()
                else:
                    pad_m = v[:, -1:, :].expand(-1, need_m - src_m, -1)
                    adapted[k] = torch.cat([v, pad_m], dim=1).contiguous()
            else:
                adapted[k] = v
        return {k: v for k, v in adapted.items() if getattr(inst, k, None) is not None}

    @classmethod
    def from_bf16_dir(
        cls,
        ckpt_dir: Path,
        mode: str = "attnres_2d",
        loop_num_passes: int | None = None,
        extra_path: Path | None = None,
        msg0_pool_init: float = 0.35,
        grad_checkpoint: bool = False,
        attn_backend: str = "flex",
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
        core_only_jacobi: bool | None = None,
        fixed_lambda: bool | None = None,
        const_lambda: float | None = None,
        core_att_only: bool | None = None,
        keep_ws: bool | None = None,
    ) -> "AttnRes2DLoopedMoE":
        cfg = Inkling2Config.from_json(ckpt_dir / "config.json", loop_num_passes=loop_num_passes)
        extra_p = extra_path if extra_path is not None else (ckpt_dir / "attnres_2d_extra.pt")
        extra_meta = torch.load(extra_p, map_location="cpu", weights_only=False) if extra_p.exists() else None
        fp32_sub = (
            "e_score_correction_bias", "mlp.gate.weight", "post_attention_convolution",
            "post_mlp_convolution", "sconv.conv1d", "attention_input", "mlp_input",
            "final_input", "message_input", "message_gate_proj", "forget_gate_proj",
            "theta_lambda", "g_h_",
        )
        eff_core_att_only = (
            bool(extra_meta.get("core_att_only", False))
            if (core_att_only is None and extra_meta is not None)
            else bool(core_att_only)
        )
        eff_const_lam = (
            extra_meta.get("const_lambda")
            if (const_lambda is None and extra_meta is not None and extra_meta.get("const_lambda") is not None)
            else const_lambda
        )
        eff_keep_ws = (
            bool(extra_meta.get("keep_ws", False))
            if (keep_ws is None and extra_meta is not None)
            else bool(keep_ws)
        )
        with torch.device("meta"):
            inst = cls(
                cfg, mode=mode, msg0_pool_init=msg0_pool_init,
                grad_checkpoint=grad_checkpoint, attn_backend=attn_backend,
                core_only_jacobi=core_only_jacobi, fixed_lambda=fixed_lambda,
                const_lambda=eff_const_lam, core_att_only=eff_core_att_only, keep_ws=eff_keep_ws,
            )
        for name, p in inst.named_parameters():
            p.data = p.data.to(torch.float32 if any(s in name for s in fp32_sub) else dtype)
        for _, b in inst.named_buffers():
            b.data = b.data.float()
        inst.to_empty(device=device)

        if inst.has_carry:
            with torch.no_grad():
                for g_name in (
                    "g_h_pre_att", "g_h_pre_mlp", "g_h_core_att", "g_h_core_mlp",
                    "g_h_post_att", "g_h_post_mlp", "g_h_final", "g_h_msg0", "g_h_msg_pool",
                ):
                    gp = getattr(inst, g_name, None)
                    if gp is not None:
                        gp.zero_()
                if inst.g_h_msg0_pool is not None:
                    inst.g_h_msg0_pool.fill_(msg0_pool_init)
                if inst.theta_lambda is not None:
                    lam_1d = init_multiscale_lambda_logits(cfg.hidden_size, 0.25, 0.95).to(device)
                    if inst.is_grid:
                        inst.theta_lambda.copy_(lam_1d.unsqueeze(0).expand(inst.loop_passes, -1))
                    else:
                        inst.theta_lambda.copy_(lam_1d)

        idx = json.loads((ckpt_dir / "model.safetensors.index.json").read_text())
        shard_files = sorted(set(idx["weight_map"].values()))
        dev_str = str(device)
        expected_keys = {k for k in inst.state_dict().keys() if not k.startswith(cls.EXTRA_PREFIXES)}
        loaded_keys: set[str] = set()
        for sf in shard_files:
            sd = load_file(str(ckpt_dir / sf), device=dev_str)
            loaded_keys.update(sd.keys())
            _, unexpected = inst.load_state_dict(sd, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected keys in {sf}: {unexpected[:10]}")
            del sd
        missing = sorted(expected_keys - loaded_keys)
        if missing:
            raise RuntimeError(f"Missing keys in {ckpt_dir}: {missing[:10]}")

        if inst.has_carry and extra_meta is not None:
            raw_st = extra_meta.get("attnres_2d_state") or {}
            inst.load_state_dict(cls._adapt_extra_state(raw_st, inst), strict=False)
        return inst

    def _build_masks(
        self,
        B: int,
        T: int,
        device: torch.device,
        dtype: torch.dtype,
        doc_start_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Any, Any, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if doc_start_mask is not None:
            starts = doc_start_mask.bool().clone()
            starts[:, 0] = True
            seq_idx = starts.long().cumsum(dim=1) - 1
            pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
            doc_base = torch.where(starts, pos, torch.zeros_like(pos)).cummax(dim=1).values
            position_ids = pos - doc_base
        else:
            seq_idx = None
            position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)

        if self.attn_backend == "flex" and _HAS_FLEX and create_block_mask is not None:
            win = self.cfg.sliding_window_size
            if seq_idx is not None:
                s_id = seq_idx
                def full_mod(b, h, q_i, kv_i):
                    return (q_i >= kv_i) & (s_id[b, q_i] == s_id[b, kv_i])
                def swa_mod(b, h, q_i, kv_i):
                    return (q_i >= kv_i) & ((q_i - kv_i) < win) & (s_id[b, q_i] == s_id[b, kv_i])
            else:
                def full_mod(b, h, q_i, kv_i):
                    return q_i >= kv_i
                def swa_mod(b, h, q_i, kv_i):
                    return (q_i >= kv_i) & ((q_i - kv_i) < win)
            bm_full = create_block_mask(full_mod, B=B if seq_idx is not None else None, H=None, Q_LEN=T, KV_LEN=T, device=device)
            bm_swa = create_block_mask(swa_mod, B=B if seq_idx is not None else None, H=None, Q_LEN=T, KV_LEN=T, device=device)
            return position_ids, seq_idx, bm_full, bm_swa, None, None, None

        p_idx = torch.arange(T, device=device)
        rel_dist = p_idx[:, None] - p_idx[None, :]
        causal = rel_dist >= 0
        swa = causal & (rel_dist < self.cfg.sliding_window_size)
        if seq_idx is not None:
            same_doc = seq_idx[:, None, :, None] == seq_idx[:, None, None, :]
            m_full = torch.where(causal[None, None] & same_doc, 0.0, float("-inf")).to(dtype)
            m_swa = torch.where(swa[None, None] & same_doc, 0.0, float("-inf")).to(dtype)
        else:
            m_full = torch.where(causal, 0.0, float("-inf")).to(dtype)[None, None]
            m_swa = torch.where(swa, 0.0, float("-inf")).to(dtype)[None, None]
        return position_ids, seq_idx, None, None, m_full, m_swa, rel_dist

    def _run_layer(
        self,
        layer: Inkling2DecoderLayer,
        h: torch.Tensor,
        bs: torch.Tensor,
        position_ids: torch.Tensor,
        messages: torch.Tensor | None,
        cache: Inkling2Cache | None,
        vis_idx: int,
        seq_idx: torch.Tensor | None,
        bm_full: Any,
        bm_swa: Any,
        m_full: torch.Tensor | None,
        m_swa: torch.Tensor | None,
        rel_dist: torch.Tensor | None,
        ws_messages: torch.Tensor | None = None,
        gamma_ws: torch.Tensor | None = None,
        h_carry: torch.Tensor | None = None,
        g_h_att: torch.Tensor | None = None,
        g_h_mlp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bm = bm_swa if layer.is_sliding else bm_full
        em = m_swa if layer.is_sliding else m_full
        if self.grad_checkpoint and self.training and cache is None:
            return checkpoint(
                layer, h, bs, position_ids, messages, ws_messages, gamma_ws,
                None, vis_idx, seq_idx, self.attn_backend, em, rel_dist, bm,
                h_carry, g_h_att, g_h_mlp,
                use_reentrant=False,
            )
        return layer(
            h, bs, position_ids, messages=messages, ws_messages=ws_messages, gamma_ws=gamma_ws,
            cache=cache, vis_idx=vis_idx, seq_idx=seq_idx, attn_backend=self.attn_backend,
            eager_mask=em, rel_dist=rel_dist, block_mask=bm,
            h_carry=h_carry, g_h_att=g_h_att, g_h_mlp=g_h_mlp,
        )

    def _get_lambda_logits(self, device: torch.device) -> torch.Tensor:
        if self.theta_lambda is not None:
            return self.theta_lambda
        buf = self._cached_fixed_lam
        if buf is None or buf.device != device or buf.is_meta:
            dim = self.cfg.hidden_size
            base_1d = (
                torch.full((dim,), math.log(self.const_lambda / (1.0 - self.const_lambda)), dtype=torch.float32, device=device)
                if self.const_lambda is not None
                else init_multiscale_lambda_logits(dim, 0.25, 0.95).to(device=device)
            )
            buf = base_1d.unsqueeze(0).repeat(self.loop_passes, 1) if self.is_grid else base_1d
            self._cached_fixed_lam = buf
        return buf

    def export_extra_state_dict(self, learned_map: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Build canonical `attnres_2d_extra.pt` dict (zero-filling omitted gates so Day-0 vLLM works out-of-the-box)."""
        if not self.has_carry:
            return {}
        out: dict[str, torch.Tensor] = {
            "g_h_pre_att": learned_map.get("g_h_pre_att", torch.zeros(self.loop_start - 1, dtype=torch.float32)),
            "g_h_pre_mlp": learned_map.get("g_h_pre_mlp", torch.zeros(self.loop_start, dtype=torch.float32)),
            "g_h_core_att": learned_map.get("g_h_core_att", torch.zeros(self.core_len, self.loop_passes, dtype=torch.float32)),
            "g_h_core_mlp": learned_map.get("g_h_core_mlp", torch.zeros(self.core_len, self.loop_passes, dtype=torch.float32)),
            "g_h_post_att": learned_map.get("g_h_post_att", torch.zeros(self.post_len, dtype=torch.float32)),
            "g_h_post_mlp": learned_map.get("g_h_post_mlp", torch.zeros(self.post_len, dtype=torch.float32)),
            "g_h_final": learned_map.get("g_h_final", torch.zeros((), dtype=torch.float32)),
        }
        if "theta_lambda" in learned_map:
            out["theta_lambda"] = learned_map["theta_lambda"]
        else:
            out["theta_lambda"] = self._get_lambda_logits(torch.device("cpu")).detach().float().cpu().contiguous()
        if self.has_ws and "g_h_msg0" in learned_map and "g_h_msg0_pool" not in learned_map:
            out["g_h_msg0_pool"] = torch.zeros(self.core_len, 4, dtype=torch.float32)
        for k, v in learned_map.items():
            if k not in out:
                out[k] = v
        return out

    def _update_carry(
        self,
        h_prev: torch.Tensor,
        write_signal: torch.Tensor,
        doc_start_mask: torch.Tensor | None = None,
        is_step: bool = False,
    ) -> torch.Tensor:
        lam_logits = self._get_lambda_logits(h_prev.device)
        return update_contractive_carry(h_prev, write_signal, lam_logits, eps=self.cfg.rms_norm_eps)

    def _forward_prelude(
        self,
        input_ids: torch.LongTensor,
        pool_pre: torch.Tensor | None,
        position_ids: torch.Tensor,
        seq_idx: torch.Tensor | None,
        bm_full: Any,
        bm_swa: Any,
        m_full: torch.Tensor | None,
        m_swa: torch.Tensor | None,
        rel_dist: torch.Tensor | None,
        cache: Inkling2Cache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.model.embed_tokens(input_ids)
        bs = h.new_zeros(*h.shape[:-1], 0, h.shape[-1])
        has_pre_c = (pool_pre is not None) and (self.g_h_pre_att is not None or self.g_h_pre_mlp is not None)
        p_pre = pool_pre if has_pre_c else None
        for l_idx in range(self.loop_start):
            layer = self.model.layers[l_idx]
            gh_att = self.g_h_pre_att[l_idx - 1] if (p_pre is not None and self.g_h_pre_att is not None and l_idx > 0) else None
            gh_mlp = self.g_h_pre_mlp[l_idx] if (p_pre is not None and self.g_h_pre_mlp is not None) else None
            new_h = self._run_layer(
                layer, h, bs, position_ids, None, cache, l_idx, seq_idx,
                bm_full, bm_swa, m_full, m_swa, rel_dist,
                h_carry=p_pre, g_h_att=gh_att, g_h_mlp=gh_mlp,
            )
            if layer.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = new_h
        return h, bs

    def _forward_core_postlude(
        self,
        pre_h: torch.Tensor,
        pre_bs: torch.Tensor,
        h_carry: torch.Tensor | None,
        position_ids: torch.Tensor,
        seq_idx: torch.Tensor | None,
        bm_full: Any,
        bm_swa: Any,
        m_full: torch.Tensor | None,
        m_swa: torch.Tensor | None,
        rel_dist: torch.Tensor | None,
        need_postlude: bool,
        cache: Inkling2Cache | None = None,
        ws_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        doc_start_mask: torch.Tensor | None = None,
        is_step: bool = False,
        active_loop_passes: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        eff_passes = int(active_loop_passes) if active_loop_passes is not None else self.loop_passes
        has_c = self.has_carry and (h_carry is not None)
        h, bs = pre_h, pre_bs
        num_pre_blocks = pre_bs.shape[-2]
        grid_next_list: list[torch.Tensor] = []

        # 2. Looped Core: layers 6..17 repeated eff_passes times (elastic P = 1..5)
        for p_idx in range(eff_passes):
            if p_idx == 0:
                prev_bs = prev_h = None
            else:
                prev_bs = bs[..., num_pre_blocks + 1 :, :]
                prev_h = h
                h, bs = pre_h, pre_bs

            p_gate_idx = min(p_idx, self.loop_passes - 1)
            pool_p = (h_carry[:, :, p_gate_idx, :] if self.is_grid else h_carry) if has_c else None
            for local_idx in range(self.core_len):
                l_idx = self.loop_start + local_idx
                layer = self.model.layers[l_idx]
                vis_idx = l_idx if p_idx == 0 else (self.cfg.num_hidden_layers + (p_idx - 1) * self.core_len + local_idx)

                if p_idx > 0:
                    gm_pool = (
                        self.g_h_msg_pool[local_idx, min(p_idx - 1, self.g_h_msg_pool.shape[1] - 1)]
                        if (self.has_carry and self.g_h_msg_pool is not None and pool_p is not None)
                        else None
                    )
                    msgs = self.model.message_input(prev_bs, prev_h, local_idx, h_carry=pool_p, gamma_h=gm_pool)
                else:
                    msgs = None

                ws_msgs = None
                g_ws = None
                if self.has_ws and p_idx == 0 and ws_state is not None and self.g_h_msg0 is not None:
                    gm0p = self.g_h_msg0_pool[local_idx] if (pool_p is not None and self.g_h_msg0_pool is not None) else None
                    ws_msgs = self.model.message_input(ws_state[0], ws_state[1], local_idx, h_carry=pool_p, gamma_h=gm0p)
                    g_ws = self.g_h_msg0[local_idx]

                gh_att = self.g_h_core_att[local_idx, p_gate_idx] if (pool_p is not None and self.g_h_core_att is not None) else None
                gh_mlp = self.g_h_core_mlp[local_idx, p_gate_idx] if (pool_p is not None and self.g_h_core_mlp is not None) else None
                new_h = self._run_layer(
                    layer, h, bs, position_ids, msgs, cache, vis_idx, seq_idx,
                    bm_full, bm_swa, m_full, m_swa, rel_dist,
                    ws_messages=ws_msgs, gamma_ws=g_ws,
                    h_carry=pool_p, g_h_att=gh_att, g_h_mlp=gh_mlp,
                )
                if layer.is_block_boundary:
                    bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
                h = new_h

            if self.is_grid and has_c:
                assert h_carry is not None
                lam_grid = self._get_lambda_logits(h_carry.device)
                grid_next_list.append(
                    update_contractive_carry(
                        h_carry[:, :, p_gate_idx, :],
                        h.float() - pre_h.float(),
                        lam_grid[p_gate_idx],
                        eps=self.cfg.rms_norm_eps,
                    )
                )

        # Carry Update strictly at Core exit (layer 18 == 3L/4)!
        if getattr(self, "_want_core_delta", False):
            self._last_core_delta = h - pre_h
        h_next: torch.Tensor | None = None
        ws_next: tuple[torch.Tensor, torch.Tensor] | None = None
        if has_c and h_carry is not None:
            if self.is_grid:
                while len(grid_next_list) < self.loop_passes:
                    grid_next_list.append(grid_next_list[-1])
                h_next = torch.stack(grid_next_list[: self.loop_passes], dim=2)
            else:
                h_next = self._update_carry(h_carry, h.float() - pre_h.float(), doc_start_mask=doc_start_mask, is_step=is_step)
            ws_next = (bs[..., num_pre_blocks + 1 :, :], h) if self.has_ws else None

        if not need_postlude:
            return None, h_next, ws_next

        has_post_c = has_c and (
            self.g_h_post_att is not None or self.g_h_post_mlp is not None or self.g_h_final is not None
        )
        pool_post = (
            (h_carry[:, :, min(eff_passes, self.loop_passes) - 1, :] if self.is_grid else h_carry)
            if has_post_c
            else None
        )
        # 3. Postlude (Readout Zone): layers 18..23 (ZERO carry writes!)
        for post_i in range(self.post_len):
            l_idx = self.loop_end + post_i
            layer = self.model.layers[l_idx]
            gh_att = self.g_h_post_att[post_i] if (pool_post is not None and self.g_h_post_att is not None) else None
            gh_mlp = self.g_h_post_mlp[post_i] if (pool_post is not None and self.g_h_post_mlp is not None) else None
            new_h = self._run_layer(
                layer, h, bs, position_ids, None, cache, l_idx, seq_idx,
                bm_full, bm_swa, m_full, m_swa, rel_dist,
                h_carry=pool_post, g_h_att=gh_att, g_h_mlp=gh_mlp,
            )
            if layer.is_block_boundary:
                bs = torch.cat([bs, h.unsqueeze(-2)], dim=-2)
            h = new_h

        gh_fin = self.g_h_final if (pool_post is not None and self.g_h_final is not None) else None
        h = self.model.final_input(bs, h, h_carry=pool_post, gamma_h=gh_fin)[0]
        h = self.model.norm(h).to(self.lm_head.weight.dtype)
        return h, h_next, ws_next

    def _forward_one_pass(
        self,
        input_ids: torch.LongTensor,
        h_carry: torch.Tensor | None,
        position_ids: torch.Tensor,
        seq_idx: torch.Tensor | None,
        bm_full: Any,
        bm_swa: Any,
        m_full: torch.Tensor | None,
        m_swa: torch.Tensor | None,
        rel_dist: torch.Tensor | None,
        need_postlude: bool,
        cache: Inkling2Cache | None = None,
        ws_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        doc_start_mask: torch.Tensor | None = None,
        is_step: bool = False,
        active_loop_passes: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run one pass through Prelude -> Looped Core -> (optional) Postlude."""
        has_c = self.has_carry and (h_carry is not None)
        pool_pre = (h_carry[:, :, 0, :] if self.is_grid else h_carry) if has_c else None
        pre_h, pre_bs = self._forward_prelude(
            input_ids, pool_pre, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist, cache=cache,
        )
        return self._forward_core_postlude(
            pre_h, pre_bs, h_carry, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist,
            need_postlude=need_postlude, cache=cache, ws_state=ws_state, doc_start_mask=doc_start_mask,
            is_step=is_step, active_loop_passes=active_loop_passes,
        )

    def compute_logits(self, h: torch.Tensor) -> torch.Tensor:
        return _softcap(self.lm_head(h).float(), self.cfg.final_logit_softcapping)

    def _can_use_core_only(self) -> bool:
        return bool(
            self.core_only_jacobi
            or (self.g_h_pre_att is None and self.g_h_pre_mlp is None)
        )

    def forward_multipass(
        self,
        input_ids: torch.LongTensor,
        passes: int = 4,
        backprop_last: int = 2,
        doc_start_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
        active_loop_passes: int | None = None,
        return_core_delta: bool = False,
        force_no_carry: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Exact sub-readout (or Core-Only `[L/4, 3L/4]`) K-pass Jacobi parallel forward."""
        B, T = input_ids.shape
        device = input_ids.device
        dtype = self.lm_head.weight.dtype
        position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist = self._build_masks(B, T, device, dtype, doc_start_mask)

        if force_no_carry or (not self.has_carry):
            self._want_core_delta = return_core_delta
            try:
                h, _, _ = self._forward_one_pass(
                    input_ids, None, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist,
                    need_postlude=True, active_loop_passes=active_loop_passes,
                )
            finally:
                self._want_core_delta = False
            assert h is not None
            out_d: dict[str, torch.Tensor] = {"hidden": h} if return_hidden else {"logits": self.compute_logits(h)}
            if return_core_delta and getattr(self, "_last_core_delta", None) is not None:
                out_d["core_delta"] = self._last_core_delta
                self._last_core_delta = None
            return out_d

        h_carry = self._zero_carry(B, T, dtype, device)
        ws_in: tuple[torch.Tensor, torch.Tensor] | None = None
        no_grad_passes = max(0, passes - backprop_last)
        h_final: torch.Tensor | None = None

        use_core_only = self._can_use_core_only()
        pre_h: torch.Tensor | None = None
        pre_bs: torch.Tensor | None = None
        pre_h_ng: torch.Tensor | None = None
        pre_bs_ng: torch.Tensor | None = None
        if use_core_only:
            if backprop_last > 0 and torch.is_grad_enabled():
                pre_h, pre_bs = self._forward_prelude(
                    input_ids, None, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist,
                )
                pre_h_ng, pre_bs_ng = pre_h.detach(), pre_bs.detach()
            else:
                with torch.no_grad():
                    pre_h_ng, pre_bs_ng = self._forward_prelude(
                        input_ids, None, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist,
                    )
                pre_h, pre_bs = pre_h_ng, pre_bs_ng

        # ResearchBoost-Agent (train-opt-fsdp-multi-forward Sec. 1): hold FSDP2 shards across no_grad Jacobi passes
        eff_lp = int(active_loop_passes) if active_loop_passes is not None else self.loop_passes
        hold_layers: list[Any] = []
        hold_start = self.loop_start if use_core_only else 0
        if _RBA_FSDP_HOLD and no_grad_passes > 0 and (no_grad_passes > 1 or eff_lp > 1):
            for l_i in range(hold_start, self.loop_end):
                lyr = self.model.layers[l_i]
                if hasattr(lyr, "set_reshard_after_forward") and hasattr(lyr, "reshard"):
                    if not getattr(lyr, "_rba_perm_hold", False):
                        lyr.set_reshard_after_forward(False)
                        hold_layers.append(lyr)

        try:
            for p in range(passes):
                is_last = (p == passes - 1)
                if p < no_grad_passes:
                    with torch.no_grad():
                        if use_core_only:
                            assert pre_h_ng is not None and pre_bs_ng is not None
                            _, h_out, ws_out = self._forward_core_postlude(
                                pre_h_ng, pre_bs_ng, h_carry, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist,
                                need_postlude=False, ws_state=ws_in, doc_start_mask=doc_start_mask, is_step=False,
                                active_loop_passes=active_loop_passes,
                            )
                        else:
                            _, h_out, ws_out = self._forward_one_pass(
                                input_ids, h_carry, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist,
                                need_postlude=False, ws_state=ws_in, doc_start_mask=doc_start_mask, is_step=False,
                                active_loop_passes=active_loop_passes,
                            )
                    if hold_layers and p > 0:
                        RBA_COUNTERS["fsdp_hold_unshard_saved"] += len(hold_layers)
                    assert h_out is not None
                    h_carry = shift_carry(h_out, doc_start_mask).detach()
                    ws_s = shift_state_pair(ws_out, doc_start_mask)
                    ws_in = (ws_s[0].detach(), ws_s[1].detach()) if ws_s is not None else None
                    if p == no_grad_passes - 1 and hold_layers:
                        for lyr in hold_layers:
                            lyr.set_reshard_after_forward(True)
                            lyr.reshard()
                        hold_layers.clear()
                else:
                    self._want_core_delta = bool(return_core_delta and is_last)
                    try:
                        if use_core_only:
                            assert pre_h is not None and pre_bs is not None
                            h_final, h_out, ws_out = self._forward_core_postlude(
                                pre_h, pre_bs, h_carry, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist,
                                need_postlude=is_last, ws_state=ws_in, doc_start_mask=doc_start_mask, is_step=False,
                                active_loop_passes=active_loop_passes,
                            )
                        else:
                            h_final, h_out, ws_out = self._forward_one_pass(
                                input_ids, h_carry, position_ids, seq_idx, bm_full, bm_swa, m_full, m_swa, rel_dist,
                                need_postlude=is_last, ws_state=ws_in, doc_start_mask=doc_start_mask, is_step=False,
                                active_loop_passes=active_loop_passes,
                            )
                    finally:
                        self._want_core_delta = False
                    if not is_last:
                        assert h_out is not None
                        h_carry = shift_carry(h_out, doc_start_mask)
                        ws_in = shift_state_pair(ws_out, doc_start_mask)
        finally:
            for lyr in hold_layers:
                lyr.set_reshard_after_forward(True)
                lyr.reshard()
        assert h_final is not None
        out_res: dict[str, torch.Tensor] = {"hidden": h_final} if return_hidden else {"logits": self.compute_logits(h_final)}
        if return_core_delta and getattr(self, "_last_core_delta", None) is not None:
            out_res["core_delta"] = self._last_core_delta
            self._last_core_delta = None
        return out_res

    @torch.no_grad()
    def forward_exact_sequential(
        self,
        input_ids: torch.LongTensor,
        carry_cut: bool = False,
    ) -> torch.Tensor:
        """Exact token-by-token sequential recurrence using Inkling2Cache."""
        B, T = input_ids.shape
        device = input_ids.device
        dtype = self.lm_head.weight.dtype
        cache = Inkling2Cache(self.cfg, B, init_cap=max(2048, T + 8), max_len=T + 8, device=device, dtype=dtype)
        use_carry = self.has_carry and (not carry_cut)
        h_carry = self._zero_carry(B, 1, dtype, device) if use_carry else None
        ws_in: tuple[torch.Tensor, torch.Tensor] | None = None

        logits_list = []
        for t in range(T):
            tok = input_ids[:, t : t + 1]
            pos = torch.full((B, 1), t, dtype=torch.long, device=device)
            h, h_next, ws_next = self._forward_one_pass(
                tok, h_carry, pos, None, None, None, None, None, None,
                need_postlude=True, cache=cache, ws_state=ws_in, is_step=True,
            )
            assert h is not None
            logits_list.append(self.compute_logits(h))
            if use_carry and h_next is not None:
                h_carry = h_next
                ws_in = ws_next
        return torch.cat(logits_list, dim=1)

    def get_param_groups(
        self,
        lr_base: float = 5e-6,
        lr_attnres_q: float = 0.0,
        lr_lambda: float = 3e-4,
        lr_scalar: float = 1e-2,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Return standard AdamW parameter groups (no custom optimizer required)."""
        attnres_q_sub = ("attention_input.query", "mlp_input.query", "final_input.query", "message_input.query")
        base_decay, base_nodecay, attnres_q_p, lambda_p, scalar_p = [], [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("g_h_"):
                scalar_p.append(p)
            elif name == "theta_lambda":
                lambda_p.append(p)
            elif lr_attnres_q > 0.0 and any(s in name for s in attnres_q_sub):
                attnres_q_p.append(p)
            elif p.ndim >= 2 and "norm" not in name and "embed" not in name:
                base_decay.append(p)
            else:
                base_nodecay.append(p)
        groups = []
        if base_decay:
            groups.append({"params": base_decay, "lr": lr_base, "weight_decay": weight_decay, "group_name": "base_decay"})
        if base_nodecay:
            groups.append({"params": base_nodecay, "lr": lr_base, "weight_decay": 0.0, "group_name": "base_nodecay"})
        if attnres_q_p:
            groups.append({"params": attnres_q_p, "lr": lr_attnres_q, "weight_decay": 0.0, "group_name": "attnres_q"})
        if lambda_p:
            groups.append({"params": lambda_p, "lr": lr_lambda, "weight_decay": 0.0, "group_name": "lambda"})
        if scalar_p:
            groups.append({"params": scalar_p, "lr": lr_scalar, "weight_decay": 0.0, "group_name": "scalars"})
        return groups

    def collect_telemetry(self) -> dict[str, Any]:
        if not self.has_carry:
            return {}
        tel: dict[str, Any] = {
            "core_only_jacobi": bool(self.core_only_jacobi),
            "fixed_lambda": bool(self.fixed_lambda),
            "core_att_only": bool(self.core_att_only),
            "added_params": self.count_added_params(),
            "g_h_pre_att": [round(float(x), 4) for x in self.g_h_pre_att.detach().float().cpu().tolist()] if self.g_h_pre_att is not None else [],
            "g_h_pre_mlp": [round(float(x), 4) for x in self.g_h_pre_mlp.detach().float().cpu().tolist()] if self.g_h_pre_mlp is not None else [],
            "g_h_core_att_by_pass": [round(float(x), 4) for x in self.g_h_core_att.detach().float().abs().mean(dim=0).cpu().tolist()] if self.g_h_core_att is not None else [],
            "g_h_core_mlp_by_pass": [round(float(x), 4) for x in self.g_h_core_mlp.detach().float().abs().mean(dim=0).cpu().tolist()] if self.g_h_core_mlp is not None else [],
            "g_h_post_att_max": round(float(self.g_h_post_att.detach().float().abs().max().item()), 4) if self.g_h_post_att is not None else 0.0,
            "g_h_post_mlp_max": round(float(self.g_h_post_mlp.detach().float().abs().max().item()), 4) if self.g_h_post_mlp is not None else 0.0,
            "g_h_final": round(float(self.g_h_final.detach().float().item()), 4) if self.g_h_final is not None else 0.0,
        }
        if self.g_h_msg0 is not None:
            gm0 = torch.tanh(self.g_h_msg0.detach().float().cpu())
            tel["g_h_msg0_mean"] = round(float(gm0.abs().mean().item()), 4)
            tel["g_h_msg0_max"] = round(float(gm0.abs().max().item()), 4)
            tel["g_h_msg0_qkv_mlp"] = [round(float(x), 4) for x in gm0.abs().mean(dim=0).tolist()]
        if self.theta_lambda is not None:
            lams = torch.sigmoid(self.theta_lambda.detach().float().cpu())
            tel["lambda_mean"] = round(float(lams.mean().item()), 4)
            tel["lambda_p10_p90"] = [round(float(lams.quantile(0.1).item()), 4), round(float(lams.quantile(0.9).item()), 4)]
            if self.is_grid and lams.ndim == 2:
                tel["lambda_mean_by_pass"] = [round(float(x), 4) for x in lams.mean(dim=-1).tolist()]
        if self.g_h_msg_pool is not None:
            gmp = self.g_h_msg_pool.detach().float().cpu()
            tel["g_h_msg_pool_mean"] = round(float(gmp.abs().mean().item()), 4)
            tel["g_h_msg_pool_max"] = round(float(gmp.abs().max().item()), 4)
        return tel


class _LoopedMoECUDAGraphRunner:
    """Zero-corruption `CUDAGraph` single-token decode runner with snapshot/restore capture."""

    def __init__(
        self,
        model: AttnRes2DLoopedMoE,
        cache: Inkling2Cache,
        use_carry: bool,
        eff_lp: int,
        cur_step_idx: int,
    ):
        self.model = model
        self.cache = cache
        self.use_carry = use_carry
        self.eff_lp = eff_lp
        self.cur_step_idx = cur_step_idx
        self.cache.enable_graph_mode(cur_step_idx)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.captured_B: int = -1
        self.captured_cap: int = -1
        self.tok_buf: torch.Tensor | None = None
        self.pos_buf: torch.Tensor | None = None
        self.hc_buf: torch.Tensor | None = None
        self.ws0_buf: torch.Tensor | None = None
        self.ws1_buf: torch.Tensor | None = None
        self.logits_buf: torch.Tensor | None = None

    @torch.no_grad()
    def _capture(
        self,
        cur_pos: torch.Tensor,
        h_carry: torch.Tensor | None,
        ws_cur: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> None:
        B = self.cache.batch_size
        dev = self.cache.device
        base_idx = self.cur_step_idx
        self.cache.ensure_full_cap(base_idx + 4)

        self.tok_buf = torch.zeros(B, 1, dtype=torch.long, device=dev)
        self.pos_buf = cur_pos.clone()
        self.logits_buf = torch.empty(B, self.model.cfg.unpadded_vocab_size, dtype=torch.float32, device=dev)
        if self.use_carry:
            assert h_carry is not None
            self.hc_buf = h_carry.clone()
            if self.model.has_ws:
                assert ws_cur is not None
                self.ws0_buf = ws_cur[0].clone()
                self.ws1_buf = ws_cur[1].clone()
            else:
                self.ws0_buf = None
                self.ws1_buf = None
        else:
            self.hc_buf = None
            self.ws0_buf = None
            self.ws1_buf = None

        saved_conv = [[cs.clone() for cs in lcs] for lcs in self.cache.conv_states]
        w_slots = torch.tensor([(base_idx + d) % self.cache.win for d in (0, 1, 2)], dtype=torch.long, device=dev)
        ring_dim = 2 if getattr(self.cache, "ring_bhsd", False) else 1
        saved_ring = [
            (
                self.cache.k_cache[i].index_select(ring_dim, w_slots).clone(),
                self.cache.v_cache[i].index_select(ring_dim, w_slots).clone(),
            )
            if is_sl else None
            for i, is_sl in enumerate(self.cache.is_sliding_vis)
        ]
        saved_pos = self.pos_buf.clone()
        saved_hc = self.hc_buf.clone() if self.hc_buf is not None else None
        saved_ws0 = self.ws0_buf.clone() if self.ws0_buf is not None else None
        saved_ws1 = self.ws1_buf.clone() if self.ws1_buf is not None else None

        def _step() -> None:
            ws_in = (self.ws0_buf, self.ws1_buf) if (self.ws0_buf is not None and self.ws1_buf is not None) else None
            ht, hn, wn = self.model._forward_one_pass(
                self.tok_buf, self.hc_buf, self.pos_buf, None, None, None, None, None, None,
                need_postlude=True, cache=self.cache, ws_state=ws_in, is_step=True,
                active_loop_passes=self.eff_lp,
            )
            assert ht is not None
            self.logits_buf.copy_(self.model.compute_logits(ht[:, 0, :]))
            if self.use_carry and hn is not None:
                self.hc_buf.copy_(hn)
                if wn is not None and self.ws0_buf is not None and self.ws1_buf is not None:
                    self.ws0_buf.copy_(wn[0])
                    self.ws1_buf.copy_(wn[1])
            self.pos_buf.add_(1)
            self.cache.graph_cur_idx.add_(1)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                _step()
        torch.cuda.current_stream(dev).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            _step()
        torch.cuda.current_stream(dev).wait_stream(s)

        for i, lcs in enumerate(saved_conv):
            for c_i, cs_t in enumerate(lcs):
                self.cache.conv_states[i][c_i].copy_(cs_t)
        for i, sr in enumerate(saved_ring):
            if sr is not None:
                if getattr(self.cache, "ring_bhsd", False):
                    self.cache.k_cache[i][:, :, w_slots] = sr[0]
                    self.cache.v_cache[i][:, :, w_slots] = sr[1]
                else:
                    self.cache.k_cache[i][:, w_slots] = sr[0]
                    self.cache.v_cache[i][:, w_slots] = sr[1]
            else:
                self.cache.k_cache[i][:, base_idx : base_idx + 3].zero_()
                self.cache.v_cache[i][:, base_idx : base_idx + 3].zero_()
        self.cache.graph_cur_idx.fill_(base_idx)
        self.pos_buf.copy_(saved_pos)
        if self.hc_buf is not None and saved_hc is not None:
            self.hc_buf.copy_(saved_hc)
        if self.ws0_buf is not None and saved_ws0 is not None and saved_ws1 is not None:
            self.ws0_buf.copy_(saved_ws0)
            self.ws1_buf.copy_(saved_ws1)

        self.graph = g
        self.captured_B = B
        self.captured_cap = self.cache.full_cap

    @torch.no_grad()
    def step(
        self,
        next_tok: torch.Tensor,
        cur_pos: torch.Tensor,
        h_carry: torch.Tensor | None,
        ws_cur: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
        if (self.use_carry and self.model.has_ws and ws_cur is None) or (self.use_carry and h_carry is None) or (self.cur_step_idx + 4 > self.cache.max_len):
            self.cache.ensure_full_cap(self.cur_step_idx + 1)
            self.cache.graph_cur_idx.fill_(self.cur_step_idx)
            ht, hn, wn = self.model._forward_one_pass(
                next_tok.view(self.cache.batch_size, 1), h_carry, cur_pos, None, None, None, None, None, None,
                need_postlude=True, cache=self.cache, ws_state=ws_cur, is_step=True, active_loop_passes=self.eff_lp,
            )
            assert ht is not None
            cur_pos.add_(1)
            self.cur_step_idx += 1
            for i, is_sl in enumerate(self.cache.is_sliding_vis):
                self.cache.layer_seen[i] = min(self.cur_step_idx, self.cache.win) if is_sl else self.cur_step_idx
            return self.model.compute_logits(ht[:, 0, :]), (hn if self.use_carry else None), (wn if self.use_carry else None)

        if self.cur_step_idx + 1 > self.cache.full_cap:
            self.cache.ensure_full_cap(min(self.cache.max_len, max(self.cur_step_idx + 4096, self.cache.full_cap + 8192)))
        if (
            self.graph is None
            or self.captured_B != self.cache.batch_size
            or self.captured_cap != self.cache.full_cap
        ):
            self._capture(cur_pos, h_carry, ws_cur)

        assert self.graph is not None and self.tok_buf is not None and self.logits_buf is not None
        self.tok_buf.copy_(next_tok.view(self.cache.batch_size, 1))
        self.graph.replay()
        self.cur_step_idx += 1
        cur_pos.copy_(self.pos_buf)
        for i, is_sl in enumerate(self.cache.is_sliding_vis):
            self.cache.layer_seen[i] = min(self.cur_step_idx, self.cache.win) if is_sl else self.cur_step_idx
        if self.use_carry:
            assert self.hc_buf is not None
            ws_ret = (self.ws0_buf, self.ws1_buf) if (self.ws0_buf is not None and self.ws1_buf is not None) else None
            return self.logits_buf, self.hc_buf, ws_ret
        return self.logits_buf, None, None


@torch.no_grad()
def generate_batch_looped_moe(
    model: AttnRes2DLoopedMoE,
    prompt_token_lists: list[list[int]],
    eos_ids: set[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.95,
    presence_penalty: float = 0.0,
    carry_cut: bool = False,
    prefill_passes: int = 4,
    active_loop_passes: int | None = None,
    use_cuda_graph: bool = True,
    device: torch.device | None = None,
) -> tuple[list[list[int]], list[bool]]:
    """Fast exact left-padded batched autoregressive generation with active-slot compaction."""
    if device is None:
        device = next(model.parameters()).device
    dtype = model.lm_head.weight.dtype
    eff_lp = int(active_loop_passes) if active_loop_passes is not None else model.loop_passes
    B = len(prompt_token_lists)
    p_lens = [len(p) for p in prompt_token_lists]
    max_p = max(p_lens)
    pad_lens = [max_p - l for l in p_lens]
    max_len = max_p + max_new_tokens + 8

    cache = Inkling2Cache(
        model.cfg, B, init_cap=min(max_len, max(2048, max_p + 512)),
        max_len=max_len, device=device, dtype=dtype, loop_passes=eff_lp,
    )
    if any(pl > 0 for pl in pad_lens):
        cache.pad_lens = torch.tensor(pad_lens, dtype=torch.long, device=device)

    pad_id = model.cfg.pad_token_id
    p_ids = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
    for i, p in enumerate(prompt_token_lists):
        p_ids[i, pad_lens[i] :] = torch.tensor(p, dtype=torch.long, device=device)

    t_grid = torch.arange(max_p, device=device).unsqueeze(0).expand(B, max_p)
    pad_t = torch.tensor(pad_lens, dtype=torch.long, device=device).unsqueeze(1)
    pos_p = (t_grid - pad_t).clamp(min=0)
    valid_p = (t_grid >= pad_t).float()

    use_carry = model.has_carry and (not carry_cut)
    dim = model.cfg.hidden_size
    h_carry = model._zero_carry(B, 1, dtype, device) if use_carry else None
    ws_cur: tuple[torch.Tensor, torch.Tensor] | None = None

    # 1. Prompt Prefill
    if not use_carry:
        cache.cur_conv_mask = valid_p if cache.pad_lens is not None else None
        h_p, _, _ = model._forward_one_pass(
            p_ids, None, pos_p, None, None, None, None, None, None,
            need_postlude=True, cache=cache, active_loop_passes=eff_lp,
        )
        cache.cur_conv_mask = None
        assert h_p is not None
        last_logits = model.compute_logits(h_p[:, -1, :])
    elif prefill_passes >= 1:
        doc_start_p = torch.zeros(B, max_p, dtype=torch.bool, device=device)
        for i, pl in enumerate(pad_lens):
            doc_start_p[i, pl] = True
        pos_m, seq_m, bm_full, bm_swa, m_full, m_swa, rel_dist = model._build_masks(B, max_p, device, dtype, doc_start_p)
        h_seq = model._zero_carry(B, max_p, dtype, device)
        ws_seq: tuple[torch.Tensor, torch.Tensor] | None = None
        v_mask = valid_p.unsqueeze(-1).to(dtype)
        v_mask_c = valid_p[:, :, None, None].to(dtype) if model.is_grid else v_mask
        use_co = model._can_use_core_only()
        if prefill_passes > 1 and use_co:
            pre_h_pf, pre_bs_pf = model._forward_prelude(
                p_ids, None, pos_m, seq_m, bm_full, bm_swa, m_full, m_swa, rel_dist, cache=None,
            )
            for _ in range(prefill_passes - 1):
                _, h_out, ws_out = model._forward_core_postlude(
                    pre_h_pf, pre_bs_pf, h_seq, pos_m, seq_m, bm_full, bm_swa, m_full, m_swa, rel_dist,
                    need_postlude=False, cache=None, ws_state=ws_seq, doc_start_mask=doc_start_p, is_step=False,
                    active_loop_passes=eff_lp,
                )
                assert h_out is not None
                h_seq = shift_carry(h_out, doc_start_p) * v_mask_c
                ws_s = shift_state_pair(ws_out, doc_start_p)
                ws_seq = (ws_s[0] * v_mask.unsqueeze(-2), ws_s[1] * v_mask) if ws_s is not None else None
        else:
            for _ in range(prefill_passes - 1):
                _, h_out, ws_out = model._forward_one_pass(
                    p_ids, h_seq, pos_m, seq_m, bm_full, bm_swa, m_full, m_swa, rel_dist,
                    need_postlude=False, cache=None, ws_state=ws_seq, doc_start_mask=doc_start_p, is_step=False,
                    active_loop_passes=eff_lp,
                )
                assert h_out is not None
                h_seq = shift_carry(h_out, doc_start_p) * v_mask_c
                ws_s = shift_state_pair(ws_out, doc_start_p)
                ws_seq = (ws_s[0] * v_mask.unsqueeze(-2), ws_s[1] * v_mask) if ws_s is not None else None
        cache.cur_conv_mask = valid_p if cache.pad_lens is not None else None
        h_p, h_next_seq, ws_next_seq = model._forward_one_pass(
            p_ids, h_seq, pos_p, None, None, None, None, None, None,
            need_postlude=True, cache=cache, ws_state=ws_seq, doc_start_mask=doc_start_p, is_step=False,
            active_loop_passes=eff_lp,
        )
        cache.cur_conv_mask = None
        assert h_p is not None and h_next_seq is not None
        last_logits = model.compute_logits(h_p[:, -1, :])
        h_carry = h_next_seq[:, -1:]
        ws_cur = (ws_next_seq[0][:, -1:, :, :], ws_next_seq[1][:, -1:, :]) if ws_next_seq is not None else None
    else:
        assert h_carry is not None
        last_logits = None
        for t in range(max_p):
            v_t = valid_p[:, t : t + 1]
            cache.cur_conv_mask = v_t if cache.pad_lens is not None else None
            h_t, h_next, ws_next = model._forward_one_pass(
                p_ids[:, t : t + 1], h_carry, pos_p[:, t : t + 1],
                None, None, None, None, None, None,
                need_postlude=True, cache=cache, ws_state=ws_cur, is_step=True,
                active_loop_passes=eff_lp,
            )
            assert h_next is not None
            vm_t = v_t.unsqueeze(-1).to(dtype)
            vm_t_c = v_t[:, :, None, None].to(dtype) if model.is_grid else vm_t
            h_carry = h_next * vm_t_c
            if ws_next is not None:
                ws_cur = (ws_next[0] * vm_t.unsqueeze(-2), ws_next[1] * vm_t)
            if t == max_p - 1:
                assert h_t is not None
                last_logits = model.compute_logits(h_t[:, 0, :])
        cache.cur_conv_mask = None
        assert last_logits is not None

    # 2. Batched Decode with active-slot compaction
    vocab = last_logits.shape[-1]
    use_pp = (presence_penalty != 0.0)
    seen_mask = torch.zeros(B, vocab, dtype=torch.bool, device=device)
    gen_tokens: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B
    active_orig = list(range(B))

    next_tok = sample_next_token(last_logits, seen_mask, temperature, top_k, top_p, presence_penalty)
    for r, orig_i in enumerate(active_orig):
        tid = int(next_tok[r].item())
        gen_tokens[orig_i].append(tid)
        if use_pp:
            seen_mask[r, tid] = True
        if tid in eos_ids:
            finished[orig_i] = True

    cur_pos = (max_p - pad_t).clone()
    can_graph = (
        use_cuda_graph
        and device.type == "cuda"
        and _HAS_FA_KVCACHE
        and dtype in (torch.float16, torch.bfloat16)
        and model.attn_backend != "eager_ref"
    )
    graph_runner = _LoopedMoECUDAGraphRunner(model, cache, use_carry, eff_lp, max_p) if can_graph else None

    for _ in range(1, max_new_tokens):
        keep_rows = [r for r, orig_i in enumerate(active_orig) if not finished[orig_i]]
        if not keep_rows:
            break
        cur_B = len(active_orig)
        if (cur_B - len(keep_rows)) >= max(1, cur_B // 4):
            keep_t = torch.tensor(keep_rows, dtype=torch.long, device=device)
            cache.compact(keep_t)
            next_tok = next_tok.index_select(0, keep_t)
            cur_pos = cur_pos.index_select(0, keep_t)
            seen_mask = seen_mask.index_select(0, keep_t)
            if h_carry is not None:
                h_carry = h_carry.index_select(0, keep_t)
            if ws_cur is not None:
                ws_cur = (ws_cur[0].index_select(0, keep_t), ws_cur[1].index_select(0, keep_t))
            active_orig = [active_orig[r] for r in keep_rows]
            cur_B = len(active_orig)

        if graph_runner is not None:
            logits_t, h_carry, ws_cur = graph_runner.step(next_tok, cur_pos, h_carry, ws_cur)
        else:
            h_t, h_next, ws_next = model._forward_one_pass(
                next_tok.view(cur_B, 1), h_carry, cur_pos, None, None, None, None, None, None,
                need_postlude=True, cache=cache, ws_state=ws_cur, is_step=True, active_loop_passes=eff_lp,
            )
            assert h_t is not None
            if use_carry and h_next is not None:
                h_carry = h_next
                ws_cur = ws_next
            cur_pos.add_(1)
            logits_t = model.compute_logits(h_t[:, 0, :])
        next_tok = sample_next_token(logits_t, seen_mask, temperature, top_k, top_p, presence_penalty)
        for r, orig_i in enumerate(active_orig):
            if not finished[orig_i]:
                tid = int(next_tok[r].item())
                gen_tokens[orig_i].append(tid)
                if use_pp:
                    seen_mask[r, tid] = True
                if tid in eos_ids:
                    finished[orig_i] = True

    del graph_runner, cache
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return gen_tokens, finished


@torch.no_grad()
def generate_stream_looped_moe(
    model: AttnRes2DLoopedMoE,
    prompt_ids: list[int],
    eos_ids: set[int],
    max_new_tokens: int,
    temperature: float = 0.6,
    top_k: int = 0,
    top_p: float = 0.95,
    presence_penalty: float = 0.0,
    carry_cut: bool = False,
    prefill_passes: int = 4,
    active_loop_passes: int | None = None,
    device: torch.device | None = None,
) -> Iterator[tuple[int, dict[str, float | int]]]:
    """Single-sequence streaming generator yielding `(token_id, live_telemetry)` with elastic `VarLoop` depth."""
    if device is None:
        device = next(model.parameters()).device
    dtype = model.lm_head.weight.dtype
    eff_lp = int(active_loop_passes) if active_loop_passes is not None else model.loop_passes
    P_len = len(prompt_ids)
    max_len = P_len + max_new_tokens + 8

    cache = Inkling2Cache(
        model.cfg, 1, init_cap=min(max_len, max(2048, P_len + 512)),
        max_len=max_len, device=device, dtype=dtype, loop_passes=eff_lp,
    )
    p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    pos_p = torch.arange(P_len, dtype=torch.long, device=device).unsqueeze(0)

    use_carry = model.has_carry and (not carry_cut)
    h_carry = model._zero_carry(1, 1, dtype, device) if use_carry else None
    ws_cur: tuple[torch.Tensor, torch.Tensor] | None = None

    t_prefill0 = time.perf_counter()
    if not use_carry:
        h_p, _, _ = model._forward_one_pass(
            p_tensor, None, pos_p, None, None, None, None, None, None,
            need_postlude=True, cache=cache, active_loop_passes=eff_lp,
        )
        assert h_p is not None
        last_logits = model.compute_logits(h_p[:, -1, :])
    else:
        doc_start_p = torch.zeros(1, P_len, dtype=torch.bool, device=device)
        doc_start_p[0, 0] = True
        pos_m, seq_m, bm_full, bm_swa, m_full, m_swa, rel_dist = model._build_masks(1, P_len, device, dtype, doc_start_p)
        h_seq = model._zero_carry(1, P_len, dtype, device)
        ws_seq: tuple[torch.Tensor, torch.Tensor] | None = None
        for _ in range(max(0, prefill_passes - 1)):
            _, h_out, ws_out = model._forward_one_pass(
                p_tensor, h_seq, pos_m, seq_m, bm_full, bm_swa, m_full, m_swa, rel_dist,
                need_postlude=False, cache=None, ws_state=ws_seq, doc_start_mask=doc_start_p, is_step=False,
                active_loop_passes=eff_lp,
            )
            assert h_out is not None
            h_seq = shift_carry(h_out, doc_start_p)
            ws_seq = shift_state_pair(ws_out, doc_start_p)
        h_p, h_next_seq, ws_next_seq = model._forward_one_pass(
            p_tensor, h_seq, pos_p, None, None, None, None, None, None,
            need_postlude=True, cache=cache, ws_state=ws_seq, doc_start_mask=doc_start_p, is_step=False,
            active_loop_passes=eff_lp,
        )
        assert h_p is not None and h_next_seq is not None
        last_logits = model.compute_logits(h_p[:, -1, :])
        h_carry = h_next_seq[:, -1:]
        ws_cur = (ws_next_seq[0][:, -1:, :, :], ws_next_seq[1][:, -1:, :]) if ws_next_seq is not None else None

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_s = time.perf_counter() - t_prefill0

    vocab = last_logits.shape[-1]
    seen_mask = torch.zeros(1, vocab, dtype=torch.bool, device=device)
    use_pp = (presence_penalty != 0.0)
    next_tok = sample_next_token(last_logits, seen_mask, temperature, top_k, top_p, presence_penalty)
    tid = int(next_tok[0].item())
    if use_pp:
        seen_mask[0, tid] = True

    def _stats(n_gen: int, dec_elapsed: float) -> dict[str, float | int]:
        kv_b = sum(
            cache.layer_seen[i] * cache.kv_heads * cache.head_dim * 2 * cache.k_cache[i].element_size()
            for i in range(cache.n_vis)
        )
        c_rms = float(h_carry.float().square().mean().sqrt().item()) if h_carry is not None else 0.0
        return {
            "gen_tokens": n_gen,
            "loop_passes": eff_lp,
            "carry_cut": int(bool(carry_cut or not model.has_carry)),
            "prefill_s": round(prefill_s, 3),
            "decode_tok_per_s": round(max(1, n_gen - 1) / max(1e-6, dec_elapsed), 2) if n_gen > 1 else 0.0,
            "kv_cache_gib": round(kv_b / (1024 ** 3), 4),
            "carry_rms": round(c_rms, 4),
        }

    t_dec0 = time.perf_counter()
    yield tid, _stats(1, 0.0)
    if tid in eos_ids:
        del cache
        return

    cur_pos = torch.tensor([[P_len]], dtype=torch.long, device=device)
    can_graph = (
        device.type == "cuda"
        and _HAS_FA_KVCACHE
        and dtype in (torch.float16, torch.bfloat16)
        and model.attn_backend != "eager_ref"
    )
    graph_runner = _LoopedMoECUDAGraphRunner(model, cache, use_carry, eff_lp, P_len) if can_graph else None

    for step_i in range(2, max_new_tokens + 1):
        if graph_runner is not None:
            logits_t, h_carry, ws_cur = graph_runner.step(next_tok, cur_pos, h_carry, ws_cur)
            if step_i == 2:
                # Exclude one-time 80ms graph capture from steady-state decode tok/s
                t_dec0 = time.perf_counter()
        else:
            h_t, h_next, ws_next = model._forward_one_pass(
                next_tok.view(1, 1), h_carry, cur_pos, None, None, None, None, None, None,
                need_postlude=True, cache=cache, ws_state=ws_cur, is_step=True, active_loop_passes=eff_lp,
            )
            assert h_t is not None
            if use_carry and h_next is not None:
                h_carry = h_next
                ws_cur = ws_next
            cur_pos.add_(1)
            logits_t = model.compute_logits(h_t[:, 0, :])
        next_tok = sample_next_token(logits_t, seen_mask, temperature, top_k, top_p, presence_penalty)
        tid = int(next_tok[0].item())
        if use_pp:
            seen_mask[0, tid] = True
        dec_tokens = (step_i - 2) if (graph_runner is not None and step_i > 2) else (step_i - 1)
        dec_elapsed = time.perf_counter() - t_dec0
        st_out = _stats(step_i, dec_elapsed)
        if graph_runner is not None and dec_tokens >= 1:
            st_out["decode_tok_per_s"] = round(dec_tokens / max(1e-6, dec_elapsed), 2)
        yield tid, st_out
        if tid in eos_ids:
            break

    del graph_runner, cache
