"""2D-AttnRes wrapper for dense pretrained Transformers (e.g. Qwen3-4B-Base).

Best-practice architecture: Matrix-Free Unified 2D-AttnRes Pool + Contractive Write at 3L/4.
  - Zero extra KV cache (+0 B KV).
  - Zero D×D projection matrices (~0.0047% added params on 4.02B Qwen3-4B).
  - 100% standard AdamW optimization.
  - Pre-normalized block caching (`v_hat_blocks` computed once per block boundary, not per sublayer).
  - Exact 0.00e+00 bit-identity with the pretrained backbone at step 0.
  - Exact sub-readout K-pass Jacobi parallel training (passes 1..K-1 stop at L_out = 3L/4,
    skipping the top L/4 readout layers and LM head with zero approximation error).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from loop2d.pool import (
    attnres_2d_anchored_pool,
    attnres_2d_simple_pool,
    docstarts_to_position_ids,
    init_multiscale_lambda_logits,
    rmsnorm_unweighted,
    shift_carry,
    update_contractive_carry,
)


class AttnRes2DDense(nn.Module):
    """Wrap a pretrained HuggingFace Qwen3/Llama-style CausalLM with Matrix-Free 2D-AttnRes or Original TR.

    Modes:
      - `"std"`: Standard unmodified dense backbone (0 added params, 1 pass).
      - `"orig_tr"`: Exact Original Temporal Residual baseline (Cai et al., 2026: dual `a/b` streams,
        `L_out = L`, `lambda = 1`, `r_a / r_b / s_b` scalars + `phi_gain`; 2,776 params on Qwen3-4B).
      - `"attnres_2d"`: Anchored Unified 2D-AttnRes Pool + 1-Line Contractive Gate lambda at `3L/4`
        (189,956 params on Qwen3-4B = 0.0047%).
      - `"attnres_2d_simple_read"`: Zero-Init standard softmax 2D-AttnRes read
        (`h + rms(h) * g * Attn(q, RMSNorm(Pool))`) + 1-Line Contractive Gate lambda.
      - `"attnres_2d_horiz_only"`: Single-variable ablation removing vertical depth blocks.
      - `"attnres_2d_vert_only"`: Single-variable ablation removing horizontal carry `H_{t-1}`.
      - `"attnres_2d_no_wwrite"`: Single-variable ablation removing `w_write` (`u_t = h_{L_out} - e_t`).
    """

    VALID_MODES = (
        "std",
        "orig_tr",
        "attnres_2d",
        "attnres_2d_minimal",
        "attnres_2d_simple_read",
        "attnres_2d_horiz_only",
        "attnres_2d_vert_only",
        "attnres_2d_no_wwrite",
    )

    def __init__(
        self,
        base_model: nn.Module,
        mode: str = "attnres_2d",
        l_out: int | None = None,
        grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode={mode!r}; expected one of {self.VALID_MODES}")
        self.base = base_model
        self.config = base_model.config
        self.mode = mode
        self.grad_checkpoint = grad_checkpoint

        self.n_layers = int(self.config.num_hidden_layers)
        self.dim = int(self.config.hidden_size)
        self.eps = float(self.config.rms_norm_eps)
        self.is_orig_tr = (mode == "orig_tr")
        self.is_minimal = (mode == "attnres_2d_minimal")
        self.is_attnres = mode not in ("std", "orig_tr")
        self.use_v_blocks = mode in (
            "attnres_2d",
            "attnres_2d_minimal",
            "attnres_2d_simple_read",
            "attnres_2d_vert_only",
            "attnres_2d_no_wwrite",
        )
        self.has_carry = mode in (
            "orig_tr",
            "attnres_2d",
            "attnres_2d_minimal",
            "attnres_2d_simple_read",
            "attnres_2d_horiz_only",
            "attnres_2d_no_wwrite",
        )
        self.use_wwrite = mode in (
            "attnres_2d",
            "attnres_2d_simple_read",
        )
        self.use_simple_read = (mode == "attnres_2d_simple_read")

        # 6 vertical blocks across depth (block_size = L // 6) + configurable L_out (default 3L/4; L for orig_tr)
        self.block_size = max(1, self.n_layers // 6)
        self.max_v_blocks = 1 + (self.n_layers - 1) // self.block_size
        if self.is_orig_tr:
            self.l_out = int(l_out) if l_out is not None else self.n_layers
        elif self.has_carry:
            raw_l_out = int(l_out) if l_out is not None else (3 * self.n_layers) // 4
            if not (1 <= raw_l_out <= self.n_layers):
                raise ValueError(f"l_out={raw_l_out} must be in [1, {self.n_layers}]")
            self.l_out = raw_l_out
        else:
            self.l_out = 0
        self.l_in = min(self.n_layers // 4, max(0, self.l_out - 1)) if self.is_minimal else 0
        self.core_sub_start = 2 * self.l_in
        self.core_sub_end = 2 * self.l_out

        if self.is_orig_tr:
            self.n_sub = 2 * self.n_layers
            self.n_write_blocks = 0
            for pname in ("q_2d", "g_read", "g_v", "g_h", "w_write", "theta_lambda"):
                self.register_parameter(pname, None)
            self.register_buffer("fixed_theta_lambda", None, persistent=False)
            self.r_a = nn.Parameter(torch.ones(self.n_sub, dtype=torch.float32))
            self.r_b = nn.Parameter(torch.zeros(self.n_sub, dtype=torch.float32))
            self.s_b = nn.Parameter(torch.ones(2 * self.l_out, dtype=torch.float32))
            with torch.no_grad():
                emb_w = self.base.model.embed_tokens.weight
                sigma_emb = 0.02 if emb_w.is_meta else float(emb_w.float().pow(2).mean().sqrt().item())
            self.phi_gain = nn.Parameter(torch.full((self.dim,), sigma_emb, dtype=torch.float32))
        elif self.is_attnres:
            for pname in ("r_a", "r_b", "s_b", "phi_gain"):
                self.register_parameter(pname, None)
            # 2L sublayers (Attn + MLP) + 1 final 2D-AttnRes readout (or Core-Only [L/4, 3L/4) for minimal)
            self.n_sub = (self.core_sub_end - self.core_sub_start) if self.is_minimal else (2 * self.n_layers + 1)
            self.n_write_blocks = ((self.l_out - 1) // self.block_size + 1) if self.use_wwrite else 0

            self.q_2d = nn.Parameter(torch.zeros(self.n_sub, self.dim, dtype=torch.float32))
            if self.use_simple_read:
                # Non-zero query init breaks 0x0 saddle with zero-init g_read (exact 0.00e+00 at step 0)
                nn.init.normal_(self.q_2d, std=self.dim ** -0.5)
                self.g_read = nn.Parameter(torch.zeros(self.n_sub, dtype=torch.float32))
                self.register_parameter("g_v", None)
                self.register_parameter("g_h", None)
            else:
                self.register_parameter("g_read", None)
                if self.use_v_blocks:
                    n_vb = (1 + max(0, self.l_out - 1) // self.block_size) if self.is_minimal else self.max_v_blocks
                    self.g_v = nn.Parameter(torch.zeros(self.n_sub, n_vb, dtype=torch.float32))
                else:
                    self.register_parameter("g_v", None)
                if self.has_carry:
                    self.g_h = nn.Parameter(torch.zeros(self.n_sub, dtype=torch.float32))
                else:
                    self.register_parameter("g_h", None)

            if self.use_wwrite:
                self.w_write = nn.Parameter(torch.ones(self.n_write_blocks, dtype=torch.float32))
            else:
                self.register_parameter("w_write", None)

            if self.has_carry and not self.is_minimal:
                self.theta_lambda = nn.Parameter(init_multiscale_lambda_logits(self.dim, 0.25, 0.95))
                self.register_buffer("fixed_theta_lambda", None, persistent=False)
            elif self.is_minimal:
                self.register_parameter("theta_lambda", None)
                self.register_buffer(
                    "fixed_theta_lambda", init_multiscale_lambda_logits(self.dim, 0.25, 0.95), persistent=False
                )
            else:
                self.register_parameter("theta_lambda", None)
                self.register_buffer("fixed_theta_lambda", None, persistent=False)
        else:
            self.n_sub = 0
            self.n_write_blocks = 0
            for pname in ("q_2d", "g_read", "g_v", "g_h", "w_write", "theta_lambda", "r_a", "r_b", "s_b", "phi_gain"):
                self.register_parameter(pname, None)
            self.register_buffer("fixed_theta_lambda", None, persistent=False)

    def count_added_params(self) -> int:
        if self.mode == "std":
            return 0
        return int(sum(p.numel() for n, p in self.named_parameters() if not n.startswith("base.")))

    def get_param_groups(
        self,
        lr_base: float = 3e-5,
        lr_query: float = 1e-3,
        lr_scalar: float = 1e-2,
        weight_decay: float = 0.1,
    ) -> list[dict[str, Any]]:
        """Return standard AdamW parameter groups (no custom optimizer required)."""
        base_decay, base_nodecay = [], []
        for name, p in self.base.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in name or "embed" in name:
                base_nodecay.append(p)
            else:
                base_decay.append(p)

        groups: list[dict[str, Any]] = [
            {"params": base_decay, "lr": lr_base, "weight_decay": weight_decay, "group_name": "base_decay"},
            {"params": base_nodecay, "lr": lr_base, "weight_decay": 0.0, "group_name": "base_nodecay"},
        ]
        if self.is_orig_tr:
            groups.append({"params": [self.phi_gain], "lr": lr_query, "weight_decay": 0.0, "group_name": "phi_gain"})
            groups.append({"params": [self.r_a, self.r_b, self.s_b], "lr": lr_scalar, "weight_decay": 0.0, "group_name": "tr_scalars"})
        elif self.is_attnres:
            groups.append({"params": [self.q_2d], "lr": lr_query, "weight_decay": 0.0, "group_name": "attnres_q"})
            scalar_ps = [
                p for p in (self.g_read, self.g_v, self.g_h, self.w_write, self.theta_lambda)
                if p is not None
            ]
            if scalar_ps:
                groups.append({
                    "params": scalar_ps,
                    "lr": lr_scalar,
                    "weight_decay": 0.0,
                    "group_name": "attnres_scalars",
                })
        return groups

    def _prepare_pos_emb(
        self,
        h: torch.Tensor,
        position_ids: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not hasattr(self.base.model, "rotary_emb"):
            return None
        bsz, seq_len, _ = h.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=h.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        return self.base.model.rotary_emb(h, position_ids)

    def read_pool(
        self,
        sub_idx: int,
        anchor: torch.Tensor,
        v_blocks: torch.Tensor,
        h_carry: torch.Tensor | None,
        v_prenormed: bool = True,
    ) -> torch.Tensor:
        """Read from the unified 2D-AttnRes pool for sublayer `sub_idx`."""
        if self.is_minimal:
            if not (self.core_sub_start <= sub_idx < self.core_sub_end):
                return anchor
            sub_idx = sub_idx - self.core_sub_start
        hc = h_carry if self.has_carry else None
        vb = v_blocks if self.use_v_blocks else anchor.new_empty(*anchor.shape[:-1], 0, anchor.shape[-1])
        if self.use_simple_read:
            assert self.g_read is not None
            return attnres_2d_simple_pool(
                q=self.q_2d[sub_idx],
                anchor=anchor,
                v_blocks=vb,
                h_carry=hc,
                g_read=self.g_read[sub_idx],
                eps=self.eps,
                v_prenormed=v_prenormed,
            )

        gv = self.g_v[sub_idx] if self.g_v is not None else anchor.new_zeros((0,), dtype=torch.float32)
        gh = self.g_h[sub_idx] if self.g_h is not None else anchor.new_zeros((), dtype=torch.float32)
        return attnres_2d_anchored_pool(
            q=self.q_2d[sub_idx],
            anchor=anchor,
            v_blocks=vb,
            h_carry=hc,
            g_v=gv,
            g_h=gh,
            eps=self.eps,
            v_prenormed=v_prenormed,
        )

    def update_carry(
        self,
        h_prev: torch.Tensor,
        h_lout: torch.Tensor,
        h_emb: torch.Tensor,
        write_slices: list[torch.Tensor] | None,
        block_start: torch.Tensor,
        doc_start_mask: torch.Tensor | None = None,
        is_step: bool = False,
    ) -> torch.Tensor:
        """Compute the 1-line contractive carry update strictly at layer `l_out`."""
        if self.use_wwrite and self.w_write is not None:
            assert write_slices is not None
            all_slices = write_slices + [h_lout - block_start]
            w = self.w_write.float()
            write_signal = w[0] * all_slices[0].float()
            for s_i in range(1, len(all_slices)):
                write_signal = write_signal + w[s_i] * all_slices[s_i].float()
        else:
            write_signal = h_lout.float() - h_emb.float()

        tlam = self.fixed_theta_lambda if self.is_minimal else self.theta_lambda
        assert tlam is not None
        return update_contractive_carry(h_prev, write_signal, tlam, eps=self.eps)

    def _run_layer(
        self,
        layer_idx: int,
        a: torch.Tensor,
        v_hat_blocks: torch.Tensor,
        h_carry: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        past_key_values: Any = None,
        use_cache: bool = False,
        **attn_kwargs: Any,
    ) -> torch.Tensor:
        layer = self.base.model.layers[layer_idx]
        m_att = 2 * layer_idx
        m_mlp = m_att + 1

        u1 = self.read_pool(m_att, a, v_hat_blocks, h_carry, v_prenormed=True)
        h1 = layer.input_layernorm(u1)
        sa_kwargs: dict[str, Any] = dict(
            hidden_states=h1,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **attn_kwargs,
        )
        if position_embeddings is not None:
            sa_kwargs["position_embeddings"] = position_embeddings
        attn_out = layer.self_attn(**sa_kwargs)
        y1 = attn_out[0] if isinstance(attn_out, tuple) else attn_out
        a = a + y1

        u2 = self.read_pool(m_mlp, a, v_hat_blocks, h_carry, v_prenormed=True)
        h2 = layer.post_attention_layernorm(u2)
        y2 = layer.mlp(h2)
        return a + y2

    def _phi_orig_tr(self, z: torch.Tensor) -> torch.Tensor:
        assert self.phi_gain is not None
        zf = z.float()
        rstd = torch.rsqrt(zf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (zf * rstd * self.phi_gain).to(z.dtype)

    def _run_layer_orig_tr(
        self,
        layer_idx: int,
        a: torch.Tensor,
        db: torch.Tensor,
        b0: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        past_key_values: Any = None,
        use_cache: bool = False,
        **attn_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.r_a is not None and self.r_b is not None and self.s_b is not None
        layer = self.base.model.layers[layer_idx]
        m_att = 2 * layer_idx
        m_mlp = m_att + 1
        write_b = layer_idx < self.l_out

        u1 = self.r_a[m_att].to(a.dtype) * a + self.r_b[m_att].to(a.dtype) * (b0 + db)
        h1 = layer.input_layernorm(u1)
        sa_kwargs: dict[str, Any] = dict(
            hidden_states=h1, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache, **attn_kwargs,
        )
        if position_embeddings is not None:
            sa_kwargs["position_embeddings"] = position_embeddings
        attn_out = layer.self_attn(**sa_kwargs)
        y1 = attn_out[0] if isinstance(attn_out, tuple) else attn_out
        a = a + y1
        if write_b:
            db = db + self.s_b[m_att].to(a.dtype) * y1

        u2 = self.r_a[m_mlp].to(a.dtype) * a + self.r_b[m_mlp].to(a.dtype) * (b0 + db)
        h2 = layer.post_attention_layernorm(u2)
        y2 = layer.mlp(h2)
        a = a + y2
        if write_b:
            db = db + self.s_b[m_mlp].to(a.dtype) * y2
        return a, db

    def _run_pass(
        self,
        h_emb: torch.Tensor,
        h_carry: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        position_ids: torch.LongTensor | None,
        attention_mask: torch.Tensor | None,
        stop_layer: int,
        use_ckpt: bool,
        doc_start_mask: torch.Tensor | None = None,
        **attn_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run layers `0 .. stop_layer - 1`. Returns `(h_out, carry_next_unshifted)`."""
        a = h_emb
        if self.mode == "std":
            for l_idx in range(stop_layer):
                layer = self.base.model.layers[l_idx]
                if use_ckpt and torch.is_grad_enabled():
                    a = checkpoint(
                        lambda x, _l=layer: _l(
                            x,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            position_embeddings=position_embeddings,
                            **attn_kwargs,
                        ),
                        a,
                        use_reentrant=False,
                    )
                else:
                    a = layer(
                        a,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        **attn_kwargs,
                    )
            return a, None

        if self.is_orig_tr:
            assert h_carry is not None
            db = torch.zeros_like(a)
            h_next_tr: torch.Tensor | None = None
            for l_idx in range(stop_layer):
                if use_ckpt and torch.is_grad_enabled():
                    a, db = checkpoint(
                        lambda _a, _db, _b0, _li=l_idx: self._run_layer_orig_tr(
                            _li, _a, _db, _b0, position_embeddings, attention_mask, position_ids, **attn_kwargs
                        ),
                        a, db, h_carry,
                        use_reentrant=False,
                    )
                else:
                    a, db = self._run_layer_orig_tr(
                        l_idx, a, db, h_carry, position_embeddings, attention_mask, position_ids, **attn_kwargs
                    )
                if (l_idx + 1) == self.l_out:
                    h_next_tr = self._phi_orig_tr(h_carry + db)
            return a, h_next_tr

        if self.has_carry:
            assert h_carry is not None
        start_l = int(attn_kwargs.pop("_start_layer", 0))
        a_init = attn_kwargs.pop("_a_init", None)
        vb_init = attn_kwargs.pop("_vb_init", None)
        bs_init = attn_kwargs.pop("_bs_init", None)

        if a_init is not None:
            a = a_init
            v_hat_blocks = vb_init
            block_start = bs_init
        else:
            if self.use_v_blocks:
                v_hat_blocks = rmsnorm_unweighted(h_emb, self.eps).unsqueeze(-2)
            else:
                v_hat_blocks = h_emb.new_empty(*h_emb.shape[:-1], 0, h_emb.shape[-1])
            block_start = h_emb
        write_slices: list[torch.Tensor] = []
        h_next: torch.Tensor | None = None

        for l_idx in range(start_l, stop_layer):
            if use_ckpt and torch.is_grad_enabled():
                if h_carry is not None:
                    a = checkpoint(
                        lambda _a, _vb, _hc, _li=l_idx: self._run_layer(
                            _li, _a, _vb, _hc, position_embeddings, attention_mask, position_ids, **attn_kwargs
                        ),
                        a, v_hat_blocks, h_carry,
                        use_reentrant=False,
                    )
                else:
                    a = checkpoint(
                        lambda _a, _vb, _li=l_idx: self._run_layer(
                            _li, _a, _vb, None, position_embeddings, attention_mask, position_ids, **attn_kwargs
                        ),
                        a, v_hat_blocks,
                        use_reentrant=False,
                    )
            else:
                a = self._run_layer(
                    l_idx, a, v_hat_blocks, h_carry, position_embeddings, attention_mask, position_ids, **attn_kwargs
                )
            if self.has_carry and (l_idx + 1) == self.l_out:
                assert h_carry is not None
                h_next = self.update_carry(
                    h_carry, a, h_emb, write_slices, block_start, doc_start_mask=doc_start_mask, is_step=False
                )
            if (self.use_v_blocks or self.use_wwrite) and ((l_idx + 1) % self.block_size == 0) and ((l_idx + 1) < self.n_layers):
                delta_b = a - block_start
                if self.use_wwrite and ((l_idx + 1) < self.l_out):
                    write_slices.append(delta_b)
                if self.use_v_blocks:
                    v_hat_blocks = torch.cat(
                        [v_hat_blocks, rmsnorm_unweighted(delta_b, self.eps).unsqueeze(-2)],
                        dim=-2,
                    )
                block_start = a

        if attn_kwargs.get("_return_prelude_state", False):
            return a, (v_hat_blocks, block_start)  # type: ignore[return-value]
        if stop_layer == self.n_layers:
            a = self.read_pool(2 * self.n_layers, a, v_hat_blocks, h_carry, v_prenormed=True)
        return a, h_next

    def forward(
        self,
        input_ids: torch.LongTensor,
        passes: int = 4,
        backprop_last: int = 2,
        doc_start_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
        labels: torch.LongTensor | None = None,
        loss_fn: nn.Module | None = None,
        **attn_kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        return self.forward_multipass(
            input_ids=input_ids,
            passes=passes,
            backprop_last=backprop_last,
            doc_start_mask=doc_start_mask,
            position_ids=position_ids,
            attention_mask=attention_mask,
            return_hidden=return_hidden,
            labels=labels,
            loss_fn=loss_fn,
            **attn_kwargs,
        )

    def forward_multipass(
        self,
        input_ids: torch.LongTensor,
        passes: int = 4,
        backprop_last: int = 2,
        doc_start_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        return_hidden: bool = False,
        labels: torch.LongTensor | None = None,
        loss_fn: nn.Module | None = None,
        **attn_kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Exact sub-readout K-pass Jacobi parallel forward.

        Passes `1 .. K-1` stop strictly at `l_out` (default `3L/4`), skipping the top readout
        layers and the vocabulary LM head with zero approximation error.
        """
        if position_ids is None and doc_start_mask is not None:
            position_ids = docstarts_to_position_ids(doc_start_mask)
        h_emb = self.base.model.embed_tokens(input_ids)
        if h_emb.is_cuda and torch.is_autocast_enabled("cuda"):
            h_emb = h_emb.to(torch.get_autocast_dtype("cuda"))
        pos_emb = self._prepare_pos_emb(h_emb, position_ids)

        if not self.has_carry:
            a, _ = self._run_pass(
                h_emb, None, pos_emb, position_ids, attention_mask,
                stop_layer=self.n_layers, use_ckpt=self.grad_checkpoint,
                doc_start_mask=doc_start_mask, **attn_kwargs,
            )
            h_final = self.base.model.norm(a)
            out: dict[str, torch.Tensor] = {"hidden": h_final}
            if labels is not None and loss_fn is not None:
                h_shift = h_final[:, :-1, :].contiguous().view(-1, h_final.shape[-1])
                y_shift = labels[:, 1:].contiguous().view(-1)
                out["loss"] = loss_fn(self.base.lm_head.weight.to(h_shift.dtype), h_shift, y_shift)
            elif not return_hidden:
                out["logits"] = self.base.lm_head(h_final)
            return out

        k_total = max(1, int(passes))
        k_grad = max(1, min(k_total, int(backprop_last)))
        grad_start = k_total - k_grad

        h_carry = torch.zeros_like(h_emb)
        a_final = h_emb
        h_out_last = h_carry

        a_pre: torch.Tensor | None = None
        vb_pre: torch.Tensor | None = None
        bs_pre: torch.Tensor | None = None
        if self.is_minimal and self.l_in > 0:
            vb0 = rmsnorm_unweighted(h_emb, self.eps).unsqueeze(-2)
            bs0 = h_emb
            ap = h_emb
            for l_idx in range(self.l_in):
                if self.grad_checkpoint and torch.is_grad_enabled():
                    ap = checkpoint(
                        lambda _a, _vb, _li=l_idx: self._run_layer(
                            _li, _a, _vb, None, pos_emb, attention_mask, position_ids, **attn_kwargs
                        ),
                        ap, vb0,
                        use_reentrant=False,
                    )
                else:
                    ap = self._run_layer(
                        l_idx, ap, vb0, None, pos_emb, attention_mask, position_ids, **attn_kwargs
                    )
                if ((l_idx + 1) % self.block_size == 0) and ((l_idx + 1) < self.n_layers):
                    delta_b = ap - bs0
                    vb0 = torch.cat([vb0, rmsnorm_unweighted(delta_b, self.eps).unsqueeze(-2)], dim=-2)
                    bs0 = ap
            a_pre, vb_pre, bs_pre = ap, vb0, bs0

        for p_idx in range(k_total):
            is_last = (p_idx == k_total - 1)
            need_grad = (p_idx >= grad_start) and torch.is_grad_enabled()
            stop_layer = self.n_layers if is_last else self.l_out

            if need_grad:
                extra_kw = (
                    dict(_start_layer=self.l_in, _a_init=a_pre, _vb_init=vb_pre, _bs_init=bs_pre)
                    if a_pre is not None else {}
                )
                a_p, h_out = self._run_pass(
                    h_emb, h_carry, pos_emb, position_ids, attention_mask,
                    stop_layer=stop_layer, use_ckpt=self.grad_checkpoint,
                    doc_start_mask=doc_start_mask, **extra_kw, **attn_kwargs,
                )
            else:
                with torch.no_grad():
                    extra_kw = (
                        dict(
                            _start_layer=self.l_in,
                            _a_init=a_pre.detach(),
                            _vb_init=vb_pre.detach() if vb_pre is not None else None,
                            _bs_init=bs_pre.detach() if bs_pre is not None else None,
                        )
                        if a_pre is not None else {}
                    )
                    a_p, h_out = self._run_pass(
                        h_emb.detach(), h_carry.detach(), pos_emb, position_ids, attention_mask,
                        stop_layer=stop_layer, use_ckpt=False,
                        doc_start_mask=doc_start_mask, **extra_kw, **attn_kwargs,
                    )
            assert h_out is not None
            h_out_last = h_out
            if not is_last:
                h_carry = shift_carry(h_out, doc_start_mask)
            else:
                a_final = a_p

        h_final = self.base.model.norm(a_final)
        out = {"hidden": h_final, "h_out": h_out_last}
        if labels is not None and loss_fn is not None:
            h_shift = h_final[:, :-1, :].contiguous().view(-1, h_final.shape[-1])
            y_shift = labels[:, 1:].contiguous().view(-1)
            out["loss"] = loss_fn(self.base.lm_head.weight.to(h_shift.dtype), h_shift, y_shift)
        elif not return_hidden:
            out["logits"] = self.base.lm_head(h_final)
        return out

    @torch.no_grad()
    def forward_exact_sequential(
        self,
        input_ids: torch.LongTensor,
        carry_cut: bool = False,
    ) -> torch.Tensor:
        """Exact token-by-token sequential recurrence using HuggingFace DynamicCache."""
        from transformers.cache_utils import DynamicCache

        bsz, seq_len = input_ids.shape
        device = input_ids.device
        dtype = self.base.model.embed_tokens.weight.dtype
        cache = DynamicCache()
        h_carry = torch.zeros(bsz, 1, self.dim, device=device, dtype=dtype)

        all_logits = []
        for t in range(seq_len):
            tok = input_ids[:, t : t + 1]
            pos = torch.full((bsz, 1), t, device=device, dtype=torch.long)
            h = self.base.model.embed_tokens(tok)
            pos_emb = self._prepare_pos_emb(h, pos)

            if self.mode == "std":
                a = h
                for l_idx in range(self.n_layers):
                    l_kw: dict[str, Any] = dict(
                        attention_mask=None, position_ids=pos, past_key_values=cache, use_cache=True,
                    )
                    if pos_emb is not None:
                        l_kw["position_embeddings"] = pos_emb
                    lo = self.base.model.layers[l_idx](a, **l_kw)
                    a = lo[0] if isinstance(lo, tuple) else lo
                all_logits.append(self.base.lm_head(self.base.model.norm(a)))
                continue

            if self.is_orig_tr:
                cur_carry = torch.zeros_like(h_carry) if carry_cut else h_carry
                a = h
                db = torch.zeros_like(h)
                h_next_tr = cur_carry
                for l_idx in range(self.n_layers):
                    a, db = self._run_layer_orig_tr(
                        l_idx, a, db, cur_carry, pos_emb,
                        attention_mask=None, position_ids=pos, past_key_values=cache, use_cache=True,
                    )
                    if (l_idx + 1) == self.l_out and (not carry_cut):
                        h_next_tr = self._phi_orig_tr(cur_carry + db)
                h_carry = h_next_tr
                all_logits.append(self.base.lm_head(self.base.model.norm(a)))
                continue

            cur_carry = (torch.zeros_like(h_carry) if carry_cut else h_carry) if self.has_carry else None
            a = h
            v_hat_blocks = (
                rmsnorm_unweighted(h, self.eps).unsqueeze(-2)
                if self.use_v_blocks
                else h.new_empty(*h.shape[:-1], 0, h.shape[-1])
            )
            block_start = h
            write_slices: list[torch.Tensor] = []
            h_next = cur_carry
            for l_idx in range(self.n_layers):
                a = self._run_layer(
                    l_idx, a, v_hat_blocks, cur_carry, pos_emb,
                    attention_mask=None, position_ids=pos, past_key_values=cache, use_cache=True,
                )
                if self.has_carry and (l_idx + 1) == self.l_out and (not carry_cut):
                    assert cur_carry is not None
                    h_next = self.update_carry(cur_carry, a, h, write_slices, block_start, is_step=True)
                if (self.use_v_blocks or self.use_wwrite) and ((l_idx + 1) % self.block_size == 0) and ((l_idx + 1) < self.n_layers):
                    delta_b = a - block_start
                    if self.use_wwrite and ((l_idx + 1) < self.l_out):
                        write_slices.append(delta_b)
                    if self.use_v_blocks:
                        v_hat_blocks = torch.cat(
                            [v_hat_blocks, rmsnorm_unweighted(delta_b, self.eps).unsqueeze(-2)],
                            dim=-2,
                        )
                    block_start = a
            a = self.read_pool(2 * self.n_layers, a, v_hat_blocks, cur_carry, v_prenormed=True)
            if self.has_carry and h_next is not None:
                h_carry = h_next
            all_logits.append(self.base.lm_head(self.base.model.norm(a)))

        return torch.cat(all_logits, dim=1)

    def collect_telemetry(self) -> dict[str, Any]:
        """Collect lightweight mechanistic diagnostics (gates, write depth, lambda distribution)."""
        if self.mode == "std":
            return {}
        if self.is_orig_tr:
            assert self.r_a is not None and self.r_b is not None and self.s_b is not None and self.phi_gain is not None
            return {
                "l_out": self.l_out,
                "r_a_mean": round(float(self.r_a.detach().float().mean().item()), 4),
                "r_b_abs_mean": round(float(self.r_b.detach().float().abs().mean().item()), 4),
                "s_b_mean": round(float(self.s_b.detach().float().mean().item()), 4),
                "phi_gain_rms": round(float(self.phi_gain.detach().float().pow(2).mean().sqrt().item()), 5),
            }
        tel: dict[str, Any] = {
            "l_out": self.l_out,
            "q_2d_rms": round(float(self.q_2d.detach().float().pow(2).mean().sqrt().item()), 5),
        }
        if self.g_h is not None:
            gh = self.g_h.detach().float().cpu()
            tel["g_h_abs_mean"] = round(float(gh.abs().mean().item()), 4)
            tel["g_h_max"] = round(float(gh.abs().max().item()), 4)
            tel["g_h_final"] = round(float(gh[-1].item()), 4)
        if self.g_v is not None:
            gv = self.g_v.detach().float().cpu()
            tel["g_v_abs_mean"] = round(float(gv.abs().mean().item()), 4)
        if self.g_read is not None:
            gr = self.g_read.detach().float().cpu()
            tel["g_read_abs_mean"] = round(float(gr.abs().mean().item()), 4)
            tel["g_read_max"] = round(float(gr.abs().max().item()), 4)
            tel["g_read_final"] = round(float(gr[-1].item()), 4)
        if self.w_write is not None:
            tel["w_write"] = [round(float(x), 4) for x in self.w_write.detach().float().cpu().tolist()]
        tlam_src = self.fixed_theta_lambda if self.is_minimal else self.theta_lambda
        if self.is_minimal:
            tel["l_in"] = self.l_in
            tel["fixed_lambda"] = True
        if tlam_src is not None:
            lam = torch.sigmoid(tlam_src.detach().float().cpu())
            tel["lambda_mean"] = round(float(lam.mean().item()), 4)
            tel["lambda_p10_p90"] = [round(float(lam.quantile(0.1).item()), 4), round(float(lam.quantile(0.9).item()), 4)]
        return tel

    def extra_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("base.")}

    def save_extra(self, ckpt_dir: Path, step: int = 0) -> None:
        torch.save(
            {
                "mode": self.mode,
                "l_out": self.l_out,
                "step": step,
                "attnres_2d_state": self.extra_state_dict(),
            },
            ckpt_dir / "attnres_2d_extra.pt",
        )

    def load_extra(self, ckpt_dir: Path, map_location: str | torch.device = "cpu") -> bool:
        p = ckpt_dir / "attnres_2d_extra.pt"
        if p.exists():
            blob = torch.load(p, map_location=map_location, weights_only=False)
            st = blob.get("attnres_2d_state", {})
            self.load_state_dict(st, strict=False)
            return True
        return False
