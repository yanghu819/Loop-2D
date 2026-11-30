"""Core mathematical primitives for 2D-AttnRes (Matrix-Free Unified 2D Residual Pool).

Everything in 2D-AttnRes reduces to two clean operations at zero extra KV cache (+0 B KV),
zero D×D projection matrices, and 100% standard AdamW optimization:

1. **Unified 2D-AttnRes Read** (`attnres_2d_pool` / `attnres_2d_anchored_pool` / `attnres_2d_simple_pool`):
   Every sublayer attends via one shared RMSNorm-key softmax over:
       [vertical depth blocks of token t]  ∪  [H_{t-1} from 3L/4 of token t-1]
   with a zero-initialized scalar gate guaranteeing exact 0.00e+00 bit-identity at step 0
   and O(1) non-vanishing gradients from the very first backward pass.

2. **1-Line Contractive Write at 3L/4** (`update_contractive_carry` / `update_lerp_carry_*`):
   - Static multi-timescale gate λ:
       H_t = RMSNorm(sigmoid(theta_lambda) * H_{t-1} + RMSNorm(u_{3L/4}(t)))
   - Content-gated 1-gate convex Lerp scan:
       H_t = (1 - beta_t) * H_{t-1} + beta_t * RMSNorm(u_{3L/4}(t))
   Strict spectral contraction (< 1) guarantees dead-flat K=4 -> K=8 -> K=inf fixed-point
   convergence during parallel Jacobi training and unbounded autoregressive decoding.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

_RBA_FUSED_RMSNORM = os.environ.get("RBA_FUSED_RMSNORM", "1").strip() != "0"
_HAS_TORCH_RMS_NORM = hasattr(F, "rms_norm")


def rmsnorm_unweighted(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Unit-RMS normalization computed in fp32 and cast back to input dtype."""
    dt = x.dtype
    xf = x.float()
    if _RBA_FUSED_RMSNORM and _HAS_TORCH_RMS_NORM and x.is_cuda:
        return F.rms_norm(xf, (xf.shape[-1],), None, eps).to(dt)
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(dt)


def exact_parallel_vector_scan(
    log_a: torch.Tensor,
    b: torch.Tensor,
    doc_start_mask: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Exact 2-level vectorized parallel associative scan for `h_t = a_t * h_{t-1} + b_t` in fp32.

    Args:
        log_a: Log retention gates `(B, T, H) <= 0`.
        b: Scaled write inputs `(B, T, H, D_v)`.
        doc_start_mask: Optional `(B, T)` boolean mask resetting carry `h_{t-1} <- 0` at doc starts.
        chunk_size: Intra-chunk vectorization width (default 128).

    Returns:
        Exact scanned states `(B, T, H, D_v)` in fp32.
    """
    B, T, H, Dv = b.shape
    bf = b.float()
    if doc_start_mask is not None:
        rst = doc_start_mask.bool().clone()
        rst[:, 0] = True
    else:
        rst = torch.zeros(B, T, dtype=torch.bool, device=b.device)
        rst[:, 0] = True

    # Zero log_a at reset positions so cumsum only sums finite O(1) floats (zero fp32 cancellation!)
    la = log_a.float().masked_fill(rst.unsqueeze(-1), 0.0)

    if T <= chunk_size:
        idx = torch.arange(T, device=b.device)
        seg = rst.long().cumsum(dim=1)
        valid = (idx[None, :, None] >= idx[None, None, :]) & (seg[:, :, None] == seg[:, None, :])
        p = torch.cumsum(la, dim=1)
        diff = (p.unsqueeze(2) - p.unsqueeze(1)).masked_fill(~valid.unsqueeze(-1), -1e30).clamp(min=-80.0, max=0.0)
        w = torch.exp(diff).masked_fill(~valid.unsqueeze(-1), 0.0)
        return torch.einsum("btsh,bshv->bthv", w, bf)

    rem = T % chunk_size
    pad = (chunk_size - rem) if rem != 0 else 0
    if pad > 0:
        la_p = F.pad(la, (0, 0, 0, pad), value=0.0)
        bf_p = F.pad(bf, (0, 0, 0, 0, 0, pad), value=0.0)
        rst_p = F.pad(rst, (0, pad), value=False)
    else:
        la_p, bf_p, rst_p = la, bf, rst

    Tp = la_p.shape[1]
    nc = Tp // chunk_size
    la_c = la_p.view(B, nc, chunk_size, H)
    bf_c = bf_p.view(B, nc, chunk_size, H, Dv)
    rst_c = rst_p.view(B, nc, chunk_size)

    idx = torch.arange(chunk_size, device=b.device)
    seg_c = rst_c.long().cumsum(dim=2)
    valid = (idx[None, None, :, None] >= idx[None, None, None, :]) & (seg_c[:, :, :, None] == seg_c[:, :, None, :])
    p_c = torch.cumsum(la_c, dim=2)
    diff = (p_c.unsqueeze(3) - p_c.unsqueeze(2)).masked_fill(~valid.unsqueeze(-1), -1e30).clamp(min=-80.0, max=0.0)
    w = torch.exp(diff).masked_fill(~valid.unsqueeze(-1), 0.0)
    local_out = torch.einsum("bnijh,bnjhv->bnihv", w, bf_c)

    chunk_log_a = p_c[:, :, -1, :]
    chunk_rst = rst_c.any(dim=2)
    chunk_b = local_out[:, :, -1, :, :]

    chunk_ends = exact_parallel_vector_scan(chunk_log_a, chunk_b, doc_start_mask=chunk_rst, chunk_size=chunk_size)

    prev_ends = torch.zeros_like(chunk_ends)
    prev_ends[:, 1:] = chunk_ends[:, :-1]

    no_rst_yet = (seg_c == 0).unsqueeze(-1)
    log_scale = p_c.masked_fill(~no_rst_yet, -1e30).clamp(min=-80.0, max=0.0)
    scale = torch.exp(log_scale).masked_fill(~no_rst_yet, 0.0)

    out_c = local_out + scale.unsqueeze(-1) * prev_ends.unsqueeze(2)
    return out_c.reshape(B, Tp, H, Dv)[:, :T]


def attnres_2d_pool(
    q: torch.Tensor,
    vertical: torch.Tensor,
    h_carry: torch.Tensor | None,
    gamma_h: torch.Tensor | None,
    eps: float = 1e-6,
    center_ref: bool = True,
) -> torch.Tensor:
    """Unified 2D-AttnRes softmax pool for models with native Attention Residuals (e.g. Looped MoE)."""
    normed = rmsnorm_unweighted(vertical.float(), eps)
    dim = normed.shape[-1]
    logits = torch.einsum("qd,btsd->btqs", q, normed) * (dim ** -0.5)
    probs = F.softmax(logits, dim=-1)
    out = torch.einsum("btqs,btsd->btqd", probs, normed)

    if h_carry is not None and gamma_h is not None:
        hf = h_carry.float()
        lse_v = torch.logsumexp(logits, dim=-1)
        ref_v = (lse_v - math.log(logits.shape[-1])) if center_ref else lse_v

        valid = (hf.square().mean(dim=-1, keepdim=True) > 1e-12).float()
        h_norm = rmsnorm_unweighted(hf, eps) * valid
        logit_h = torch.einsum("qd,btd->btq", q, h_norm) * (dim ** -0.5)
        ratio = torch.exp((logit_h - ref_v).clamp(-15.0, 15.0)) * valid

        g = gamma_h.float()
        if g.ndim == 1:
            g = g.view(1, 1, -1)
        denom = 1.0 + g.abs() * ratio
        alpha_v = 1.0 / denom
        alpha_h = (g * ratio) / denom
        out = alpha_v.unsqueeze(-1) * out + alpha_h.unsqueeze(-1) * h_norm.unsqueeze(-2)
    return out


def attnres_2d_anchored_pool(
    q: torch.Tensor,
    anchor: torch.Tensor,
    v_blocks: torch.Tensor,
    h_carry: torch.Tensor | None,
    g_v: torch.Tensor,
    g_h: torch.Tensor,
    eps: float = 1e-6,
    v_prenormed: bool = False,
) -> torch.Tensor:
    """Anchored unified 2D-AttnRes pool for dense pretrained Transformers (e.g. Qwen3)."""
    hf = anchor.float()
    dim = hf.shape[-1]
    rms_h = (hf.square().mean(dim=-1, keepdim=True) + eps).sqrt()
    h_hat = hf / rms_h
    qf = q.float()
    z_anc = torch.einsum("d,btd->bt", qf, h_hat) * (dim ** -0.5)

    num_delta = torch.zeros_like(hf)
    denom = torch.ones_like(z_anc)

    n_v = v_blocks.shape[-2]
    if n_v > 0:
        if v_prenormed:
            v_hat = v_blocks.float()
        else:
            vf = v_blocks.float()
            v_hat = vf * torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + eps)
        z_v = torch.einsum("d,btsd->bts", qf, v_hat) * (dim ** -0.5)
        ratio_v = torch.exp((z_v - z_anc.unsqueeze(-1)).clamp(-15.0, 15.0))
        gv = g_v[:n_v].float().view(1, 1, n_v)
        denom = denom + (gv.abs() * ratio_v).sum(dim=-1)
        num_delta = num_delta + torch.einsum("bts,btsd->btd", gv * ratio_v, v_hat)

    if h_carry is not None:
        bf = h_carry.float()
        valid = (bf.square().mean(dim=-1, keepdim=True) > 1e-12).float()
        b_hat = bf * torch.rsqrt(bf.square().mean(dim=-1, keepdim=True) + eps) * valid
        z_h = torch.einsum("d,btd->bt", qf, b_hat) * (dim ** -0.5)
        ratio_h = torch.exp((z_h - z_anc).clamp(-15.0, 15.0)) * valid.squeeze(-1)
        gh = g_h.float()
        denom = denom + gh.abs() * ratio_h
        num_delta = num_delta + (gh * ratio_h).unsqueeze(-1) * b_hat

    return ((hf + rms_h * num_delta) / denom.unsqueeze(-1)).to(anchor.dtype)


def attnres_2d_simple_pool(
    q: torch.Tensor,
    anchor: torch.Tensor,
    v_blocks: torch.Tensor,
    h_carry: torch.Tensor | None,
    g_read: torch.Tensor,
    eps: float = 1e-6,
    v_prenormed: bool = False,
) -> torch.Tensor:
    """Zero-Init standard softmax 2D-AttnRes read: `h + rms(h) * g * Attn(q, RMSNorm(Pool))`."""
    n_v = v_blocks.shape[-2]
    if n_v == 0 and h_carry is None:
        return anchor

    dt = anchor.dtype
    dim = anchor.shape[-1]
    hf = anchor.float()
    rms_h = (hf.square().mean(dim=-1, keepdim=True) + eps).sqrt()

    if n_v > 0:
        v_hat = v_blocks.float() if v_prenormed else rmsnorm_unweighted(v_blocks.float(), eps)
    else:
        v_hat = hf.new_empty(*hf.shape[:-1], 0, dim)

    if h_carry is not None:
        bf = h_carry.float()
        h_valid = bf.square().mean(dim=-1) > 1e-12
        h_hat = (bf * torch.rsqrt(bf.square().mean(dim=-1, keepdim=True) + eps)) * h_valid.unsqueeze(-1).float()
        keys = torch.cat([v_hat, h_hat.unsqueeze(-2)], dim=-2)
    else:
        h_valid = None
        keys = v_hat

    logits = torch.einsum("d,btsd->bts", q.float(), keys) * (dim ** -0.5)
    if h_valid is not None:
        if n_v == 0:
            probs = h_valid.unsqueeze(-1).float()
        else:
            mask_last = torch.zeros_like(logits, dtype=torch.bool)
            mask_last[..., -1] = ~h_valid
            logits = logits.masked_fill(mask_last, -1e9)
            probs = F.softmax(logits, dim=-1)
    else:
        probs = F.softmax(logits, dim=-1)

    pooled = torch.einsum("bts,btsd->btd", probs, keys)
    return (hf + rms_h * g_read.float() * pooled).to(dt)


def update_contractive_carry(
    h_prev: torch.Tensor,
    write_signal: torch.Tensor,
    theta_lambda: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """1-line contractive forgetting gate at the 3L/4 sub-readout boundary (+0 B KV)."""
    with torch.amp.autocast(device_type=h_prev.device.type, enabled=False):
        u_hat = rmsnorm_unweighted(write_signal.float(), eps)
        lam = torch.sigmoid(theta_lambda.float())
        z = lam * h_prev.float() + u_hat
        return rmsnorm_unweighted(z, eps).to(h_prev.dtype)


def init_lerp_gate_linear(dim: int, vec_heads: int = 16, low_retain: float = 0.50, high_retain: float = 0.96) -> nn.Linear:
    """Initialize 1-gate convex Lerp projection `beta_t = sigmoid(W_beta u_hat + b_beta)`."""
    proj = nn.Linear(dim, vec_heads, bias=True, dtype=torch.float32)
    nn.init.zeros_(proj.weight)
    with torch.no_grad():
        retain = torch.linspace(low_retain, high_retain, vec_heads, dtype=torch.float32)
        # 1 - beta = retain  =>  beta = 1 - retain  =>  logit(beta) = log((1 - retain) / retain)
        proj.bias.copy_(torch.log((1.0 - retain) / retain))
    return proj


def update_lerp_carry_step(
    h_prev: torch.Tensor,
    write_signal: torch.Tensor,
    w_beta: nn.Linear,
    vec_heads: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Single-token 1-gate convex Lerp update: `H_t = (1 - beta_t) * H_{t-1} + beta_t * RMSNorm(u_t)`."""
    B, T, D = write_signal.shape
    dv = D // vec_heads
    with torch.amp.autocast(device_type=write_signal.device.type, enabled=False):
        u_hat = rmsnorm_unweighted(write_signal.float(), eps)
        logits = F.linear(u_hat, w_beta.weight.float(), w_beta.bias.float())
        beta = torch.sigmoid(logits).unsqueeze(-1)
        hp = h_prev.float().view(B, T, vec_heads, dv)
        up = u_hat.view(B, T, vec_heads, dv)
        return ((1.0 - beta) * hp + beta * up).reshape(B, T, D).to(h_prev.dtype)


def update_lerp_carry_parallel(
    write_signal: torch.Tensor,
    w_beta: nn.Linear,
    vec_heads: int,
    doc_start_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Parallel exact 2-level scan for `H_t = (1 - beta_t) * H_{t-1} + beta_t * RMSNorm(u_t)`."""
    B, T, D = write_signal.shape
    dv = D // vec_heads
    dt = out_dtype if out_dtype is not None else write_signal.dtype
    with torch.amp.autocast(device_type=write_signal.device.type, enabled=False):
        u_hat = rmsnorm_unweighted(write_signal.float(), eps)
        logits = F.linear(u_hat, w_beta.weight.float(), w_beta.bias.float())
        log_retain = F.logsigmoid(-logits)
        beta = torch.sigmoid(logits).unsqueeze(-1)
        b_in = beta * u_hat.view(B, T, vec_heads, dv)
        h_scan = exact_parallel_vector_scan(log_retain, b_in, doc_start_mask=doc_start_mask)
        return h_scan.reshape(B, T, D).to(dt)


def init_multiscale_lambda_logits(
    dim: int,
    low: float = 0.25,
    high: float = 0.95,
) -> torch.Tensor:
    """Initialize per-channel forgetting gate logits across half-lives ~0.5 to ~14 tokens."""
    lams = torch.linspace(low, high, dim, dtype=torch.float32)
    return torch.log(lams / (1.0 - lams))


def shift_carry(
    h_out: torch.Tensor,
    doc_start_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shift carry right by 1 token: `h_in[:, t] = h_out[:, t-1]`, zero at `t=0` and doc starts."""
    h_in = torch.zeros_like(h_out)
    if h_out.shape[1] > 1:
        h_in[:, 1:] = h_out[:, :-1]
    if doc_start_mask is not None:
        m = doc_start_mask[:, :, None, None] if h_out.ndim == 4 else doc_start_mask.unsqueeze(-1)
        h_in = h_in.masked_fill(m, 0.0)
    return h_in


def shift_state_pair(
    ws_out: tuple[torch.Tensor, torch.Tensor] | None,
    doc_start_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Shift a `(block_states, hidden)` Core state pair right by 1 token with doc-boundary reset."""
    if ws_out is None:
        return None
    ws_bs, ws_h = ws_out
    n_bs = torch.zeros_like(ws_bs)
    n_h = torch.zeros_like(ws_h)
    if ws_h.shape[1] > 1:
        n_bs[:, 1:] = ws_bs[:, :-1]
        n_h[:, 1:] = ws_h[:, :-1]
    if doc_start_mask is not None:
        n_bs = n_bs.masked_fill(doc_start_mask[:, :, None, None], 0.0)
        n_h = n_h.masked_fill(doc_start_mask[:, :, None], 0.0)
    return (n_bs, n_h)


def docstarts_to_position_ids(doc_start_mask: torch.Tensor) -> torch.LongTensor:
    """Convert `(B, T)` boolean `doc_start_mask` into per-document 0-indexed `position_ids`."""
    bsz, seq_len = doc_start_mask.shape
    idx = torch.arange(seq_len, device=doc_start_mask.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
    starts = doc_start_mask.bool().clone()
    starts[:, 0] = True
    doc_anchor = torch.where(starts, idx, torch.zeros_like(idx)).cummax(dim=1).values
    return idx - doc_anchor


def sample_next_token(
    logits: torch.Tensor,
    seen_mask: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    presence_penalty: float = 0.0,
) -> torch.Tensor:
    """Vectorized sampling with exact presence penalty, top-k, and nucleus (top-p) filtering."""
    logits = logits.float()
    if presence_penalty > 0.0:
        logits = logits - presence_penalty * seen_mask.float()
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k > 0 and top_k < logits.shape[-1]:
        topv, _ = torch.topk(logits, top_k, dim=-1)
        min_v = topv[:, -1:].contiguous()
        logits = torch.where(logits < min_v, torch.full_like(logits, -float("inf")), logits)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
        logits = torch.empty_like(logits).scatter_(-1, sorted_idx, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
