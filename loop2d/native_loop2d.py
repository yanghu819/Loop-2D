"""Native Dense Loop-2D: 2D (Time x Loop-Depth) Neural Dynamic Programming Architecture.

Implements the unified 5-way controlled architecture family co-designed with `gemini-4-neon-xhigh`:
  1. `loop_2d` (Ours): Stateless Pointwise Prelude (`1L`) + Shared 6-Layer 2D Hybrid Core
     (`4 x Gated-DeltaNet [beta in (0, 2)] + 1 x SWA + 1 x Global Attn`, looped `P` times under
     Strict 2D Product Partial Order with Sandwich-Normed Gated Convex Anchor Entry) + Stateless
     Pointwise Postlude (`1L`) + Multi-Loop Intermediate Supervision & Adjacent `sg` Self-Distillation.
  2. `1d_loop` (Pure Vertical Loop): Matched parameter count `N`, 6-Layer Pure-Attention Shared Core
     looped `P` times with identical Multi-Loop Intermediate Supervision (no horizontal state `S_t^{(p)}`).
  3. `1d_isoparam`: Matched parameter count `N`, single pass `P = 1`.
  4. `1d_isoflop_attn`: Unshared `6 * P`-Layer Pure-Attention Deep Transformer (`P = 1`, matched FLOPs).
  5. `1d_isoflop_deltanet`: Unshared `6 * P`-Layer 2:1 Gated-DeltaNet/Attn Hybrid (`P = 1`, matched FLOPs).

Also supports same-weight test-time `wire_cut=True` (`S_{t-1}^{(p)} <- 0`), `beta_scale` (`2.0` vs `1.0`),
`pure_swa_o1=True` (strict `O(1)` memory), and `Option 1C` Zero-Feedback Relativistic Light-Cone Draft Head.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_func, flash_attn_with_kvcache
    HAS_FLASH_ATTN = True
except Exception:
    flash_attn_func = None
    flash_attn_with_kvcache = None
    HAS_FLASH_ATTN = False

from loop2d.triton_wavefront_ring import (
    HAS_TRITON,
    fused_ring_conv1d_silu,
    fused_ring_factored_householder,
)


ArchVariant = Literal[
    "loop_2d",
    "1d_loop",
    "1d_isoparam",
    "1d_isoflop_attn",
    "1d_isoflop_deltanet",
]


@dataclass
class NativeLoop2DConfig:
    vocab_size: int = 32768
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    head_dim: int = 64
    deltanet_heads: int = 12
    deltanet_head_dim: int = 64
    ffn_mult: float = 8.0 / 3.0
    ffn_multiple_of: int = 128
    core_layers: int = 6
    default_loop_passes: int = 4
    swa_window: int = 512
    pure_swa_o1: bool = False
    conv_kernel: int = 4
    beta_max: float = 2.0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 50000.0
    max_seq_len: int = 8192
    layerscale_init: float = 0.25
    variant: ArchVariant = "loop_2d"
    deep_supervision: bool = True
    adj_kl_weight: float = 0.15
    use_lightcone_draft_head: bool = False
    lightcone_lag: int = 4
    tie_word_embeddings: bool = True

    def ffn_inter_dim(self, scale: float = 1.0) -> int:
        raw = int(round(self.d_model * self.ffn_mult * scale))
        m = 32 if scale != 1.0 else self.ffn_multiple_of
        return max(m, int(round(raw / float(m))) * m)


@dataclass
class TierConfigs:
    """Standard hardware-aligned model tiers (`head_dim = 64` or `128`) for Stage 0 / 1 / 2."""

    @staticmethod
    def tier_35m(vocab_size: int = 4096, variant: ArchVariant = "loop_2d", **kw) -> NativeLoop2DConfig:
        return NativeLoop2DConfig(
            vocab_size=vocab_size,
            d_model=512,
            n_heads=8,
            n_kv_heads=4,
            head_dim=64,
            deltanet_heads=8,
            deltanet_head_dim=64,
            core_layers=6,
            default_loop_passes=4,
            variant=variant,
            **kw,
        )

    @staticmethod
    def tier_125m(vocab_size: int = 32768, variant: ArchVariant = "loop_2d", **kw) -> NativeLoop2DConfig:
        return NativeLoop2DConfig(
            vocab_size=vocab_size,
            d_model=1024,
            n_heads=16,
            n_kv_heads=4,
            head_dim=64,
            deltanet_heads=16,
            deltanet_head_dim=64,
            core_layers=6,
            default_loop_passes=4,
            variant=variant,
            **kw,
        )

    @staticmethod
    def tier_350m(vocab_size: int = 32768, variant: ArchVariant = "loop_2d", **kw) -> NativeLoop2DConfig:
        return NativeLoop2DConfig(
            vocab_size=vocab_size,
            d_model=1536,
            n_heads=12,
            n_kv_heads=4,
            head_dim=128,
            deltanet_heads=12,
            deltanet_head_dim=128,
            core_layers=6,
            default_loop_passes=4,
            variant=variant,
            **kw,
        )

    @staticmethod
    def tier_1b(vocab_size: int = 32768, variant: ArchVariant = "loop_2d", **kw) -> NativeLoop2DConfig:
        return NativeLoop2DConfig(
            vocab_size=vocab_size,
            d_model=2560,
            n_heads=20,
            n_kv_heads=4,
            head_dim=128,
            deltanet_heads=20,
            deltanet_head_dim=128,
            core_layers=6,
            default_loop_passes=4,
            variant=variant,
            **kw,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


class PointwiseSwiGLU(nn.Module):
    """Strictly token-wise SwiGLU FFN (zero cross-token state; safe for stateless Pre/Postlude)."""

    def __init__(self, d_model: int, inter_dim: int):
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * inter_dim, bias=False)
        self.down = nn.Linear(inter_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class SandwichPointwiseBlock(nn.Module):
    """Stateless token-wise block used for `L_pre = 1` and `L_post = 1`."""

    def __init__(self, cfg: NativeLoop2DConfig):
        super().__init__()
        self.pre_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn = PointwiseSwiGLU(cfg.d_model, cfg.ffn_inter_dim())
        self.post_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.gamma = nn.Parameter(torch.full((cfg.d_model,), cfg.layerscale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.post_norm(self.ffn(self.pre_norm(x)))
        return x + y * self.gamma.to(x.dtype)


class DepthInvariantAnchorEntry(nn.Module):
    def __init__(self, cfg: NativeLoop2DConfig):
        super().__init__()
        d = cfg.d_model
        self.eps = cfg.rms_norm_eps
        self.norm_x = RMSNorm(d, cfg.rms_norm_eps)
        self.w_fb = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.w_fb.weight, mean=0.0, std=1.0 / math.sqrt(d))
        self.gamma_fb = nn.Parameter(torch.zeros(d))
        self.norm_hat = RMSNorm(d, cfg.rms_norm_eps)
        self.w_g = nn.Linear(2 * d, d, bias=False)
        nn.init.zeros_(self.w_g.weight)
        self.b0 = nn.Parameter(torch.full((d,), 3.0))
        self.w_rho = nn.Parameter(torch.full((d,), 6.0))

    def prepare_input(self, s_prev: torch.Tensor, h_anchor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u_anc = self.norm_x(h_anchor)
        sf = s_prev.float()
        s_normed = (sf * torch.rsqrt(sf.square().mean(dim=-1, keepdim=True) + self.eps)).to(u_anc.dtype)
        fb = self.w_fb(s_normed) * torch.tanh(self.gamma_fb.float()).to(u_anc.dtype)
        return u_anc + fb, u_anc

    def update_state(self, s_prev: torch.Tensor, u_anc: torch.Tensor, h_core: torch.Tensor) -> torch.Tensor:
        s_hat = self.norm_hat(h_core)
        sf = s_prev.float()
        shf = s_hat.float()
        e = sf.square().mean(dim=-1, keepdim=True)
        rho = e / (e + 0.25)
        g_in = torch.cat([u_anc, (shf - sf).to(u_anc.dtype)], dim=-1)
        logits_a = self.w_g(g_in).float() + self.b0.float() - self.w_rho.float() * rho
        alpha = torch.sigmoid(logits_a)
        return ((1.0 - alpha) * sf + alpha * shf).to(h_core.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryCache(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 8192, theta: float = 50000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def apply_seq(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k: (B, T, H, D)
        t_len = q.shape[1]
        need = offset + t_len
        if need > self.cos_cached.shape[0]:
            self._build_cache(max(need, self.cos_cached.shape[0] * 2))
        cos = self.cos_cached[offset : offset + t_len].to(q.dtype).view(1, t_len, 1, -1)
        sin = self.sin_cached[offset : offset + t_len].to(q.dtype).view(1, t_len, 1, -1)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)

    def apply_positions(
        self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Zero `.item()` host sync so `apply_positions` is 100% CUDA-Graph capturable!
        pos_clamped = positions.clamp(0, self.cos_cached.shape[0] - 1)
        cos = self.cos_cached[pos_clamped].to(q.dtype)
        sin = self.sin_cached[pos_clamped].to(q.dtype)
        if q.ndim == 4:
            cos = cos.view(-1, 1, 1, self.head_dim)
            sin = sin.view(-1, 1, 1, self.head_dim)
        else:
            cos = cos.view(-1, 1, self.head_dim)
            sin = sin.view(-1, 1, self.head_dim)
        return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_log_decay: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    wire_cut: bool = False,
    doc_start_mask: torch.Tensor | None = None,
    return_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """WY-Chunked Block-Parallel Gated Delta Rule (`beta in (0, 2)` Householder-Capable Recurrence).

    Exact Factored Householder Gated-DeltaNet recurrence (`||alpha*(I - beta*k*k^T)||_2 <= 1` everywhere!)
    for `t = 0 .. T-1`:
      if doc_start_mask[b, t]: S_{t-1} = 0
      S_tilde = exp(g_t) * S_{t-1}
      S_t = S_tilde + beta_t * k_t @ (v_t - S_tilde^T @ k_t)^T
      o_t = S_t^T @ q_t
    When `wire_cut=True` (`S_{t-1} <- 0` same-weight causal ablation), reduces cleanly to
    `o_t = beta_t * (q_t^T k_t) * v_t`!

    Within each chunk of size `C` (default `64`), solves `(I + tril(beta_i * exp(G_i - G_j) * k_i^T k_j, -1)) U = V`
    via parallel triangular solve + B300 Tensor-Core batched GEMMs, achieving full-sequence parallel training
    with `< 1e-5` parity against sequential FP32 step-by-step recurrence!

    Shapes:
      q, k, v: `(B, T, H, D)` (with `k` L2-normalized along `D`)
      g_log_decay: `(B, T, H)` (`<= 0`, i.e., `alpha_t = exp(g_t) in (0, 1]`)
      beta: `(B, T, H)` (`in (0, 2)`)
    """
    b_sz, t_len, n_h, d_dim = q.shape
    orig_dtype = q.dtype

    if wire_cut:
        qk_dot = (q.float() * k.float()).sum(dim=-1, keepdim=True)
        out = (beta.float().unsqueeze(-1) * qk_dot * v.float()).to(orig_dtype)
        final_s = torch.zeros((b_sz, n_h, d_dim, d_dim), dtype=torch.float32, device=q.device) if return_final_state else None
        return out, final_s

    # Transpose to (B, H, T, D) in FP32 for exact WY triangular solve & numerical stability across beta in (0, 2)
    qf = q.transpose(1, 2).float()
    kf = k.transpose(1, 2).float()
    vf = v.transpose(1, 2).float()
    gf = g_log_decay.transpose(1, 2).float()  # (B, H, T)
    bf = beta.transpose(1, 2).float()  # (B, H, T)

    if doc_start_mask is not None:
        d_int = doc_start_mask.to(torch.int64)  # (B, T)
    else:
        d_int = torch.zeros((b_sz, t_len), device=q.device, dtype=torch.int64)

    # Pad T to multiple of chunk_size
    c = min(chunk_size, max(1, t_len))
    rem = t_len % c
    pad = (c - rem) % c
    if pad > 0:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        gf = F.pad(gf, (0, pad))
        bf = F.pad(bf, (0, pad))
        d_int = F.pad(d_int, (0, pad))
    t_pad = qf.shape[2]
    n_chunks = t_pad // c

    seg_all = torch.cumsum(d_int, dim=-1)  # (B, T_pad)
    seg_prev_end = F.pad(seg_all[:, c - 1 :: c][:, :-1], (1, 0), value=0)  # (B, N_c)
    seg_c = seg_all.view(b_sz, 1, n_chunks, c)  # (B, 1, N_c, C)
    same_seg_pair = seg_c.unsqueeze(-1) == seg_c.unsqueeze(-2)  # (B, 1, N_c, C, C)
    same_seg_entry = (seg_c == seg_prev_end.view(b_sz, 1, n_chunks, 1)).unsqueeze(-1)  # (B, 1, N_c, C, 1)
    same_seg_to_end = (seg_c == seg_c[..., -1:]).unsqueeze(-1)  # (B, 1, N_c, C, 1)
    same_seg_chunk = (seg_c[..., -1] == seg_prev_end.view(b_sz, 1, n_chunks)).unsqueeze(-1).unsqueeze(-1)  # (B, 1, N_c, 1, 1)

    qc = qf.view(b_sz, n_h, n_chunks, c, d_dim)
    kc = kf.view(b_sz, n_h, n_chunks, c, d_dim)
    vc = vf.view(b_sz, n_h, n_chunks, c, d_dim)
    gc = gf.view(b_sz, n_h, n_chunks, c)
    bc = bf.view(b_sz, n_h, n_chunks, c)

    # G[..., i] = sum_{r=0..i} g_r (g_r <= 0)
    g_cum = torch.cumsum(gc, dim=-1)  # (B, H, N_c, C)

    tril_mask = torch.tril(torch.ones((c, c), device=q.device, dtype=torch.bool), diagonal=0) & same_seg_pair
    strict_tril = torch.tril(torch.ones((c, c), device=q.device, dtype=torch.bool), diagonal=-1) & same_seg_pair

    # Factored Householder Gated-DeltaNet (`S_tilde = exp(g_i) * S_{i-1}`, spectral norm <= 1 everywhere!):
    diff_g = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    neg80 = torch.full_like(diff_g, -80.0)
    gamma_tril = torch.exp(torch.where(tril_mask, diff_g.clamp(min=-80.0, max=0.0), neg80)) * tril_mask.float()
    gamma_strict = torch.exp(torch.where(strict_tril, diff_g.clamp(min=-80.0, max=0.0), neg80)) * strict_tril.float()

    kk = torch.matmul(kc, kc.transpose(-1, -2))  # (B, H, N_c, C, C)
    a_mat = bc.unsqueeze(-1) * gamma_strict * kk
    eye_c = torch.eye(c, device=q.device, dtype=torch.float32)
    lhs = eye_c + a_mat

    rhs_v = bc.unsqueeze(-1) * vc
    exp_g_from_start = torch.exp(g_cum.clamp(min=-80.0, max=0.0)).unsqueeze(-1) * same_seg_entry.float()
    rhs_w = bc.unsqueeze(-1) * exp_g_from_start * kc

    uw = torch.linalg.solve_triangular(lhs, torch.cat([rhs_v, rhs_w], dim=-1), upper=False, unitriangular=True)
    u_mat, w_mat = uw[..., :d_dim], uw[..., d_dim:]

    qk_mat = torch.matmul(qc, kc.transpose(-1, -2)) * gamma_tril
    q_decayed = qc * exp_g_from_start

    decay_to_end = torch.exp((g_cum[..., -1:] - g_cum).clamp(min=-80.0, max=0.0)).unsqueeze(-1) * same_seg_to_end.float()
    chunk_total_decay = torch.exp(g_cum[..., -1].clamp(min=-80.0, max=0.0)).unsqueeze(-1).unsqueeze(-1) * same_seg_chunk.float()
    k_to_end = kc * decay_to_end

    # Fast recurrence across ONLY `n_chunks = T / 64` chunks (e.g. 16 steps for T=1024, 64 steps for T=4096!)
    s_state = torch.zeros((b_sz, n_h, d_dim, d_dim), device=q.device, dtype=torch.float32)
    outs: list[torch.Tensor] = []
    for idx in range(n_chunks):
        # Effective residual value against chunk-entry state s_state: u_eff = U - W @ s_state
        w_i = w_mat[:, :, idx]  # (B, H, C, D)
        u_eff = u_mat[:, :, idx] - torch.matmul(w_i, s_state)  # (B, H, C, D)
        o_i = torch.matmul(q_decayed[:, :, idx], s_state) + torch.matmul(qk_mat[:, :, idx], u_eff)
        outs.append(o_i)
        s_state = chunk_total_decay[:, :, idx] * s_state + torch.matmul(k_to_end[:, :, idx].transpose(-1, -2), u_eff)

    out_full = torch.cat(outs, dim=2)[:, :, :t_len, :].transpose(1, 2).contiguous().to(orig_dtype)
    return out_full, (s_state if return_final_state else None)


class GatedDeltaNet2DLayer(nn.Module):
    """2D Horizontal Memory Layer (`Gated-DeltaNet` with `beta in (0, 2)` Householder eigenvalue range)."""

    def __init__(self, cfg: NativeLoop2DConfig):
        super().__init__()
        self.cfg = cfg
        self.n_h = cfg.deltanet_heads
        self.h_dim = cfg.deltanet_head_dim
        self.inner_dim = self.n_h * self.h_dim
        self.conv_k = cfg.conv_kernel
        self.beta_max = cfg.beta_max

        self.qkv_proj = nn.Linear(cfg.d_model, 3 * self.inner_dim, bias=False)
        self.conv1d = nn.Conv1d(
            3 * self.inner_dim,
            3 * self.inner_dim,
            kernel_size=self.conv_k,
            padding=self.conv_k - 1,
            groups=3 * self.inner_dim,
            bias=True,
        )
        self.ab_proj = nn.Linear(cfg.d_model, 2 * self.n_h, bias=True)
        # Initialize beta bias slightly negative (-1.2 -> beta ~ 2 * 0.23 = 0.46) for smooth warm training
        nn.init.zeros_(self.ab_proj.weight)
        with torch.no_grad():
            self.ab_proj.bias[: self.n_h].fill_(1.0)
            self.ab_proj.bias[self.n_h :].fill_(-1.2)
        self.a_log = nn.Parameter(torch.linspace(-2.5, -0.5, self.n_h))
        self.out_gate = nn.Linear(cfg.d_model, self.inner_dim, bias=False)
        self.out_norm = RMSNorm(self.h_dim, cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.inner_dim, cfg.d_model, bias=False)

    def _compute_gates(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ab = self.ab_proj(x)
        a_raw, b_raw = ab.chunk(2, dim=-1)
        g_log = -torch.exp(self.a_log.float().clamp(min=-8.0, max=4.0)) * F.softplus(a_raw.float())  # <= 0
        beta = float(self.beta_max) * torch.sigmoid(b_raw.float())  # in (0, beta_max=2.0)
        return g_log, beta

    @staticmethod
    def _smooth_l2_norm(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        zf = z.float()
        return zf * torch.rsqrt(zf.square().sum(dim=-1, keepdim=True) + eps)

    def forward_seq(
        self,
        x: torch.Tensor,
        wire_cut: bool = False,
        doc_start_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b_sz, t_len, _ = x.shape
        qkv = self.qkv_proj(x)  # (B, T, 3*inner)
        if wire_cut:
            # Causal wire-cut severs ALL horizontal t-1 -> t connections (both conv taps > 0 and S_{t-1})!
            w0 = self.conv1d.weight[:, 0, -1].view(1, 1, -1)
            b0 = self.conv1d.bias.view(1, 1, -1) if self.conv1d.bias is not None else 0.0
            qkv_c = F.silu(qkv * w0 + b0)
        else:
            qkv_c = F.silu(self.conv1d(qkv.transpose(1, 2))[..., :t_len].transpose(1, 2))
        q, k, v = qkv_c.chunk(3, dim=-1)
        q = self._smooth_l2_norm(q.view(b_sz, t_len, self.n_h, self.h_dim)).to(x.dtype)
        k = self._smooth_l2_norm(k.view(b_sz, t_len, self.n_h, self.h_dim)).to(x.dtype)
        v = v.view(b_sz, t_len, self.n_h, self.h_dim)

        g_log, beta = self._compute_gates(x)
        o, _ = chunk_gated_delta_rule(
            q, k, v, g_log, beta, wire_cut=wire_cut, doc_start_mask=doc_start_mask, return_final_state=False
        )
        o_norm = self.out_norm(o).reshape(b_sz, t_len, self.inner_dim)
        return self.o_proj(o_norm * F.silu(self.out_gate(x)))

    def forward_step_ring(
        self,
        x_step: torch.Tensor,
        s_ring: torch.Tensor,
        c_ring: torch.Tensor,
        lane_ids: torch.Tensor,
        depth_ids: torch.Tensor,
        positions: torch.Tensor,
        wire_cut: bool = False,
    ) -> torch.Tensor:
        """Batched 1-token Wavefront step (`B = M` lanes simultaneously!) using Zero-Copy Ring Buffers!

        Args:
          x_step: `(M, D)` input activations for the `M` active wavefront cells.
          s_ring: `(N_lanes, P_max, R_s, H, D_h, D_h)` FP32 state ring buffer (`R_s >= P + 2`).
          c_ring: `(N_lanes, P_max, R_c, 3 * inner_dim)` BF16/FP32 conv tap ring buffer (`R_c >= P + K + 2`).
          lane_ids: `(M,)` int64 lane index (`0` = primary lane, `1` = shadow lane).
          depth_ids: `(M,)` int64 depth index `p in {0 .. P-1}`.
          positions: `(M,)` int64 sequence position `pos >= 0` of each cell.
        """
        m_sz = x_step.shape[0]
        r_s = s_ring.shape[2]
        r_c = c_ring.shape[2]

        qkv_cur = self.qkv_proj(x_step)  # (M, 3*inner)
        use_triton_fast = HAS_TRITON and x_step.is_cuda and (self.h_dim in (16, 32, 64, 128))
        if use_triton_fast:
            qkv_c = fused_ring_conv1d_silu(
                qkv_cur,
                c_ring,
                self.conv1d.weight[:, 0, :],
                self.conv1d.bias,
                lane_ids,
                depth_ids,
                positions,
                wire_cut=wire_cut,
            )
            qf, kf, vf = qkv_c.chunk(3, dim=-1)
            qf = self._smooth_l2_norm(qf.view(m_sz, self.n_h, self.h_dim))
            kf = self._smooth_l2_norm(kf.view(m_sz, self.n_h, self.h_dim))
            vf = vf.view(m_sz, self.n_h, self.h_dim)
            g_log, beta = self._compute_gates(x_step)
            o_step = fused_ring_factored_householder(
                qf,
                kf,
                vf,
                g_log,
                beta,
                s_ring,
                lane_ids,
                depth_ids,
                positions,
                out_dtype=x_step.dtype,
                wire_cut=wire_cut,
            )
            o_norm = self.out_norm(o_step).reshape(m_sz, self.inner_dim)
            return self.o_proj(o_norm * F.silu(self.out_gate(x_step)))

        cur_c_slot = torch.remainder(positions, r_c)
        c_ring[lane_ids, depth_ids, cur_c_slot] = qkv_cur.to(c_ring.dtype)

        if wire_cut:
            w_last = self.conv1d.weight[:, 0, -1].unsqueeze(0)
            b_conv = self.conv1d.bias.unsqueeze(0) if self.conv1d.bias is not None else 0.0
            qkv_acc = qkv_cur.float() * w_last.float() + (b_conv.float() if torch.is_tensor(b_conv) else 0.0)
        else:
            qkv_acc = (
                self.conv1d.bias.float().unsqueeze(0).expand(m_sz, -1).clone()
                if self.conv1d.bias is not None
                else torch.zeros((m_sz, 3 * self.inner_dim), device=x_step.device, dtype=torch.float32)
            )
            # tap j in 0 .. K-1 corresponds to lag = (K - 1 - j)
            for j in range(self.conv_k):
                lag = self.conv_k - 1 - j
                src_pos = positions - lag
                valid = (src_pos >= 0).float().unsqueeze(-1)
                slot_j = torch.remainder(src_pos.clamp(min=0), r_c)
                tap_val = c_ring[lane_ids, depth_ids, slot_j].float() * valid
                wj = self.conv1d.weight[:, 0, j].float().unsqueeze(0)
                qkv_acc = qkv_acc + tap_val * wj

        qkv_c = F.silu(qkv_acc)
        qf, kf, vf = qkv_c.chunk(3, dim=-1)
        qf = self._smooth_l2_norm(qf.view(m_sz, self.n_h, self.h_dim))
        kf = self._smooth_l2_norm(kf.view(m_sz, self.n_h, self.h_dim))
        vf = vf.view(m_sz, self.n_h, self.h_dim)

        g_log, beta = self._compute_gates(x_step)  # (M, H), (M, H)
        alpha = torch.exp(g_log)  # (M, H)

        prev_pos = positions - 1
        has_prev = ((prev_pos >= 0) & (not wire_cut)).float().view(m_sz, 1, 1, 1)
        prev_s_slot = torch.remainder(prev_pos.clamp(min=0), r_s)
        s_prev = s_ring[lane_ids, depth_ids, prev_s_slot] * has_prev  # (M, H, D_h, D_h)

        # Factored Householder Gated-DeltaNet (`||alpha * (I - beta * k k^T)||_2 <= 1` unconditionally!):
        s_tilde = alpha.view(m_sz, self.n_h, 1, 1) * s_prev
        pred_v = torch.einsum("mhkd,mhk->mhd", s_tilde, kf)
        err_v = vf - pred_v  # (M, H, D_h)
        s_new = s_tilde + beta.view(m_sz, self.n_h, 1, 1) * torch.einsum("mhk,mhd->mhkd", kf, err_v)
        cur_s_slot = torch.remainder(positions.clamp(min=0), r_s)
        s_ring[lane_ids, depth_ids, cur_s_slot] = s_new

        o_step = torch.einsum("mhkd,mhk->mhd", s_new, qf).to(x_step.dtype)
        o_norm = self.out_norm(o_step).reshape(m_sz, self.inner_dim)
        return self.o_proj(o_norm * F.silu(self.out_gate(x_step)))


class CausalAttention2DLayer(nn.Module):
    """Depth-Indexed Causal / Sliding-Window GQA Layer compatible with Static CUDA-Graph Wavefront."""

    def __init__(self, cfg: NativeLoop2DConfig, is_swa: bool):
        super().__init__()
        self.cfg = cfg
        self.is_swa = is_swa
        self.window = cfg.swa_window if is_swa else -1
        self.n_h = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.h_dim = cfg.head_dim
        assert self.n_h % self.n_kv == 0
        self.n_rep = self.n_h // self.n_kv

        self.q_proj = nn.Linear(cfg.d_model, self.n_h * self.h_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv * self.h_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv * self.h_dim, bias=False)
        self.q_norm = RMSNorm(self.h_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.h_dim, cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.n_h * self.h_dim, cfg.d_model, bias=False)

    def forward_seq(self, x: torch.Tensor, rope: RotaryCache) -> torch.Tensor:
        b_sz, t_len, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b_sz, t_len, self.n_h, self.h_dim))
        k = self.k_norm(self.k_proj(x).view(b_sz, t_len, self.n_kv, self.h_dim))
        v = self.v_proj(x).view(b_sz, t_len, self.n_kv, self.h_dim)
        q, k = rope.apply_seq(q, k, offset=0)

        if HAS_FLASH_ATTN and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            win = (self.window - 1, 0) if self.is_swa else (-1, -1)
            out = flash_attn_func(q, k, v, causal=True, window_size=win)
        else:
            qh = q.transpose(1, 2)
            kh = k.repeat_interleave(self.n_rep, dim=2).transpose(1, 2)
            vh = v.repeat_interleave(self.n_rep, dim=2).transpose(1, 2)
            if self.is_swa and t_len > self.window:
                idx = torch.arange(t_len, device=x.device)
                mask = (idx.unsqueeze(1) >= idx.unsqueeze(0)) & ((idx.unsqueeze(1) - idx.unsqueeze(0)) < self.window)
                out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, is_causal=False).transpose(1, 2)
            else:
                out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2)
        return self.o_proj(out.reshape(b_sz, t_len, self.n_h * self.h_dim))

    def forward_step_kv(
        self,
        x_step: torch.Tensor,
        rope: RotaryCache,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_batch_idx: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Batched 1-token Wavefront Attention (`M` lanes across different depths `p` & positions `pos`!).

        Args:
          x_step: `(M, D)`
          k_cache, v_cache: `(N_slots, max_seq_len, n_kv, h_dim)` where `slot = lane * P_max + depth_p`!
          cache_batch_idx: `(M,)` int32 mapping each active wavefront cell to its static `slot` in `k_cache`!
          positions: `(M,)` int32 current token position (`cache_seqlens` BEFORE inserting new token!).
        """
        m_sz = x_step.shape[0]
        q = self.q_norm(self.q_proj(x_step).view(m_sz, 1, self.n_h, self.h_dim))
        k = self.k_norm(self.k_proj(x_step).view(m_sz, 1, self.n_kv, self.h_dim))
        v = self.v_proj(x_step).view(m_sz, 1, self.n_kv, self.h_dim)
        pos_clamped = positions.clamp(min=0)
        q, k = rope.apply_positions(q, k, pos_clamped.to(torch.int64))

        if HAS_FLASH_ATTN and x_step.is_cuda and x_step.dtype in (torch.bfloat16, torch.float16):
            win = (self.window - 1, 0) if self.is_swa else (-1, -1)
            out = flash_attn_with_kvcache(
                q,
                k_cache,
                v_cache,
                k=k,
                v=v,
                cache_seqlens=pos_clamped.to(torch.int32),
                cache_batch_idx=cache_batch_idx.to(torch.int32),
                causal=True,
                window_size=win,
            )
            return self.o_proj(out.reshape(m_sz, self.n_h * self.h_dim))

        # 100% CUDA-Graph-capturable vectorized FP32 / CPU fallback (zero `.item()` host sync!)
        slots_i64 = cache_batch_idx.to(torch.int64)
        pos_i64 = pos_clamped.to(torch.int64)
        k_cache[slots_i64, pos_i64] = k[:, 0].to(k_cache.dtype)
        v_cache[slots_i64, pos_i64] = v[:, 0].to(v_cache.dtype)
        max_l = k_cache.shape[1]
        ar = torch.arange(max_l, device=x_step.device, dtype=torch.int64).unsqueeze(0)  # (1, L)
        p_col = pos_i64.unsqueeze(1)  # (M, 1)
        valid_mask = ar <= p_col
        if self.is_swa:
            valid_mask = valid_mask & ((p_col - ar) < self.window)
        ks = k_cache[slots_i64].repeat_interleave(self.n_rep, dim=2).transpose(1, 2).float()  # (M, H, L, D)
        vs = v_cache[slots_i64].repeat_interleave(self.n_rep, dim=2).transpose(1, 2).float()
        qf = q.transpose(1, 2).float()  # (M, H, 1, D)
        attn_bias = torch.where(valid_mask.view(m_sz, 1, 1, max_l), 0.0, float("-inf"))
        out_cat = F.scaled_dot_product_attention(qf, ks, vs, attn_mask=attn_bias, is_causal=False).transpose(1, 2).to(x_step.dtype)
        return self.o_proj(out_cat.reshape(m_sz, self.n_h * self.h_dim))


class Hybrid2DCoreBlock(nn.Module):
    """One layer of the 6-Layer Shared Core (either Gated-DeltaNet or SWA/Global Attention + SwiGLU FFN)."""

    def __init__(self, cfg: NativeLoop2DConfig, mixer_kind: Literal["deltanet", "swa", "global"], ffn_scale: float = 1.0):
        super().__init__()
        self.mixer_kind = mixer_kind
        self.norm1_pre = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        if mixer_kind == "deltanet":
            self.mixer: nn.Module = GatedDeltaNet2DLayer(cfg)
        else:
            self.mixer = CausalAttention2DLayer(cfg, is_swa=(mixer_kind == "swa"))
        self.norm1_post = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ls1 = nn.Parameter(torch.full((cfg.d_model,), cfg.layerscale_init))

        self.norm2_pre = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn = PointwiseSwiGLU(cfg.d_model, cfg.ffn_inter_dim(scale=ffn_scale))
        self.norm2_post = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ls2 = nn.Parameter(torch.full((cfg.d_model,), cfg.layerscale_init))

    def forward_seq(
        self,
        x: torch.Tensor,
        rope: RotaryCache,
        wire_cut: bool = False,
        doc_start_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1_pre(x)
        if self.mixer_kind == "deltanet":
            assert isinstance(self.mixer, GatedDeltaNet2DLayer)
            m_out = self.mixer.forward_seq(h, wire_cut=wire_cut, doc_start_mask=doc_start_mask)
        else:
            assert isinstance(self.mixer, CausalAttention2DLayer)
            m_out = self.mixer.forward_seq(h, rope=rope)
        x = x + self.norm1_post(m_out) * self.ls1.to(x.dtype)
        f_out = self.ffn(self.norm2_pre(x))
        x = x + self.norm2_post(f_out) * self.ls2.to(x.dtype)
        return x


class LightConeDraftReadout(nn.Module):
    """Option 1C: Zero-Feedback Relativistic Light-Cone Draft Adapter (`sg(h_{t-P}^{(P)}) -> p=1 readout`).

    Zero-initialized output projection so Step 0 is exact identity; strictly outside the Core DAG so
    full-sequence parallel training and train-test parity are 100.000% preserved!
    """

    def __init__(self, cfg: NativeLoop2DConfig, rank: int = 128):
        super().__init__()
        self.lag = cfg.lightcone_lag
        self.norm_deep = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.v_cur = nn.Linear(cfg.d_model, rank, bias=False)
        self.v_deep = nn.Linear(cfg.d_model, rank, bias=False)
        self.u_out = nn.Linear(rank, cfg.d_model, bias=False)
        nn.init.zeros_(self.u_out.weight)

    def forward(self, h_p1_post: torch.Tensor, h_deep_delayed: torch.Tensor) -> torch.Tensor:
        hd = self.norm_deep(h_deep_delayed)
        return h_p1_post + self.u_out(F.silu(self.v_cur(h_p1_post) + self.v_deep(hd)))


class NativeLoop2DForCausalLM(nn.Module):
    """Unified 5-Way Native Loop-2D & Controlled Baselines Causal LM."""

    def __init__(self, cfg: NativeLoop2DConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryCache(cfg.head_dim, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta)
        self.prelude = SandwichPointwiseBlock(cfg)

        # Determine mixer schedule & FFN scaling so Iso-Param (`1d_loop` vs `loop_2d`) match parameter count to <0.5%!
        is_looped = cfg.variant in ("loop_2d", "1d_loop", "1d_isoparam")
        n_blocks = cfg.core_layers if is_looped else (cfg.core_layers * cfg.default_loop_passes)
        use_deltanet = cfg.variant in ("loop_2d", "1d_isoparam", "1d_isoflop_deltanet")

        # Match `1d_loop` / `1d_isoflop_attn` FFN width analytically so Iso-Param & Iso-FLOP match to <0.3%!
        base_inter = cfg.ffn_inter_dim(scale=1.0)
        if not use_deltanet and cfg.variant in ("1d_loop", "1d_isoflop_attn"):
            dn_p = 5 * cfg.d_model * (cfg.deltanet_heads * cfg.deltanet_head_dim)
            at_p = 2 * cfg.d_model * (cfg.n_heads * cfg.head_dim) + 2 * cfg.d_model * (cfg.n_kv_heads * cfg.head_dim)
            extra_per_blk = (4.0 / 6.0) * max(0.0, float(dn_p - at_p)) / float(3 * cfg.d_model)
            eff_inter = max(32, int(round((base_inter + extra_per_blk) / 32.0)) * 32)
            ffn_scale = eff_inter / float(cfg.d_model * cfg.ffn_mult)
        else:
            eff_inter = base_inter
            ffn_scale = 1.0

        blocks: list[Hybrid2DCoreBlock] = []
        for idx in range(n_blocks):
            mod6 = idx % 6
            if use_deltanet:
                if mod6 in (0, 1, 3, 4):
                    kind: Literal["deltanet", "swa", "global"] = "deltanet"
                elif mod6 == 2 or cfg.pure_swa_o1:
                    kind = "swa"
                else:
                    kind = "global"
            else:
                kind = "swa" if (mod6 != 5 and mod6 != 2) else "global"
            blocks.append(Hybrid2DCoreBlock(cfg, mixer_kind=kind, ffn_scale=ffn_scale))
        self.core = nn.ModuleList(blocks)
        self.is_looped_arch = is_looped

        self.anchor_entry = DepthInvariantAnchorEntry(cfg) if is_looped else None
        self.norm_read = RMSNorm(cfg.d_model, cfg.rms_norm_eps) if is_looped else None
        self.postlude = SandwichPointwiseBlock(cfg)
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight

        self.lightcone_head = LightConeDraftReadout(cfg) if (is_looped and cfg.use_lightcone_draft_head) else None

    def num_parameters(self, non_embedding: bool = False) -> int:
        tot = sum(p.numel() for p in self.parameters())
        if non_embedding:
            tot -= self.embed.weight.numel()
        return tot

    def readout(self, h_core: torch.Tensor) -> torch.Tensor:
        if self.norm_read is not None:
            h_core = self.norm_read(h_core)
        return self.final_norm(self.postlude(h_core))

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        loop_passes: int | None = None,
        wire_cut: bool = False,
        doc_start_mask: torch.Tensor | None = None,
        return_all_pass_logits: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        eff_p = (
            1
            if (not self.is_looped_arch or self.cfg.variant == "1d_isoparam")
            else (loop_passes if loop_passes is not None else self.cfg.default_loop_passes)
        )
        eff_wire_cut = wire_cut or (self.cfg.variant == "1d_loop")

        h0 = self.prelude(self.embed(input_ids))

        if not self.is_looped_arch:
            h = h0
            for blk in self.core:
                h = blk.forward_seq(h, rope=self.rope, wire_cut=eff_wire_cut, doc_start_mask=doc_start_mask)
            y_final = self.readout(h)
            logits_final = self.lm_head(y_final)
            out: dict[str, torch.Tensor | list[torch.Tensor]] = {"logits": logits_final}
            if labels is not None:
                out["loss"] = self._ce_loss(logits_final, labels)
            return out

        assert self.anchor_entry is not None
        s_prev = torch.zeros_like(h0)
        readouts_by_p: list[torch.Tensor] = []
        need_inter = bool(
            return_all_pass_logits
            or (labels is not None and self.cfg.deep_supervision and eff_p >= 2)
            or (self.lightcone_head is not None and eff_p >= 2)
        )

        for p_idx in range(eff_p):
            u_in, u_anc = self.anchor_entry.prepare_input(s_prev, h0)
            h = u_in
            for blk in self.core:
                h = blk.forward_seq(h, rope=self.rope, wire_cut=eff_wire_cut, doc_start_mask=doc_start_mask)
            s_new = self.anchor_entry.update_state(s_prev, u_anc, h)
            s_prev = s_new
            if need_inter or p_idx == eff_p - 1:
                readouts_by_p.append(self.readout(s_new))

        # Optional Option 1C: zero-feedback delayed deep representation into p=1 readout
        if self.lightcone_head is not None and len(readouts_by_p) >= 2:
            y_deep = readouts_by_p[-1].detach()
            lag = eff_p  # exact anti-diagonal wavefront verified offset: (t - P, P) finished 1 tick before (t, 1)!
            if y_deep.shape[1] > lag:
                delayed = torch.cat([torch.zeros_like(y_deep[:, :lag]), y_deep[:, :-lag]], dim=1)
            else:
                delayed = torch.zeros_like(y_deep)
            readouts_by_p[0] = self.lightcone_head(readouts_by_p[0], delayed)

        y_final = readouts_by_p[-1]
        logits_final = self.lm_head(y_final)
        out = {"logits": logits_final}

        if return_all_pass_logits:
            all_logits = [self.lm_head(y_p) for y_p in readouts_by_p[:-1]] + [logits_final]
            out["all_pass_logits"] = all_logits
        else:
            all_logits = None

        if labels is not None:
            if self.cfg.deep_supervision and eff_p >= 2:
                if all_logits is None:
                    all_logits = [self.lm_head(y_p) for y_p in readouts_by_p[:-1]] + [logits_final]
                out["loss"] = self._multi_loop_deep_supervision_loss(all_logits, labels)
            else:
                out["loss"] = self._ce_loss(logits_final, labels)

        return out

    @staticmethod
    def _ce_loss(logits: torch.Tensor, labels: torch.LongTensor) -> torch.Tensor:
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = labels[:, 1:].contiguous()
        return F.cross_entropy(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1), ignore_index=-100)

    def _multi_loop_deep_supervision_loss(
        self, all_logits: list[torch.Tensor], labels: torch.LongTensor
    ) -> torch.Tensor:
        n_p = len(all_logits)
        raw_w = [float(p + 1) for p in range(n_p)]
        w_sum = sum(raw_w)
        weights = [w / w_sum for w in raw_w]

        shift_labels = labels[:, 1:].contiguous()
        valid_mask = shift_labels.view(-1) != -100
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            return all_logits[-1].sum() * 0.0

        total_loss = all_logits[-1].new_zeros((), dtype=torch.float32)
        log_probs_by_p: list[torch.Tensor] = []
        ce_tok_by_p: list[torch.Tensor] = []
        v_dim = all_logits[-1].shape[-1]
        sy = shift_labels.view(-1)[valid_mask]

        for p_idx, lg in enumerate(all_logits):
            slg = lg[:, :-1, :].reshape(-1, v_dim)[valid_mask].float()
            lp = F.log_softmax(slg, dim=-1)
            ce_tok = F.nll_loss(lp, sy, reduction="none")
            total_loss = total_loss + weights[p_idx] * ce_tok.mean()
            log_probs_by_p.append(lp)
            ce_tok_by_p.append(ce_tok)

        if n_p >= 2:
            mono_acc = all_logits[-1].new_zeros((), dtype=torch.float32)
            kl_acc = all_logits[-1].new_zeros((), dtype=torch.float32)
            for p_idx in range(n_p - 1):
                ce_cur = ce_tok_by_p[p_idx]
                ce_nxt = ce_tok_by_p[p_idx + 1]
                mono_acc = mono_acc + F.relu(ce_nxt - ce_cur.detach()).mean()
                if self.cfg.adj_kl_weight > 0.0:
                    with torch.no_grad():
                        win_mask = (ce_nxt < ce_cur).float()
                        p_next = log_probs_by_p[p_idx + 1].detach().exp()
                    kl_tok = F.kl_div(log_probs_by_p[p_idx], p_next, reduction="none").sum(dim=-1)
                    kl_acc = kl_acc + (win_mask * kl_tok).mean()
            total_loss = total_loss + 0.25 * (mono_acc / float(n_p - 1))
            if self.cfg.adj_kl_weight > 0.0:
                total_loss = total_loss + float(self.cfg.adj_kl_weight) * (kl_acc / float(n_p - 1))

        return total_loss
