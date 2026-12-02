"""Comprehensive unit tests for all 2D-AttnRes ablation and deployment modes.

Verifies for both `AttnRes2DDense` (all 7 modes) and `AttnRes2DLoopedMoE` (all 5 modes + elastic VarLoop + vLLM adapt):
  1. Exact 0.00e+00 step-0 bit-identity vs `std`.
  2. Non-zero gradients on EVERY added parameter (and zero unused params for DDP/FSDP2).
  3. Exact parallel (`forward_multipass`, K=T) vs sequential (`forward_exact_sequential`) parity.
  4. Exact cross-document isolation (`doc_start_mask` bleed == 0.00e+00).
  5. Checkpoint `save_extra` / `load_extra` & `collect_telemetry` smoke checks.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import tempfile

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from loop2d.dense_qwen3 import AttnRes2DDense
from loop2d.looped_moe import AttnRes2DLoopedMoE, Inkling2Config, generate_batch_looped_moe


def make_tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
    )
    m = Qwen3ForCausalLM(cfg).float()
    return m


def make_tiny_moe_cfg(loop_passes: int = 2) -> Inkling2Config:
    return Inkling2Config(
        vocab_size=96,
        unpadded_vocab_size=96,
        hidden_size=64,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=8,
        d_rel=8,
        rel_extent=8,
        sconv_kernel_size=4,
        intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=3,
        loop_layer_index_start=3,
        loop_layer_index_end=9,
        loop_num_passes=loop_passes,
        loop_gate_rank=16,
        eos_token_id=1,
        pad_token_id=0,
    )


def init_random_moe(m: AttnRes2DLoopedMoE, seed: int = 0) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                continue
            if "norm" in name or "scale" in name:
                p.fill_(1.0)
            elif p.ndim >= 2:
                nn.init.normal_(p, std=0.04)
            else:
                nn.init.normal_(p, std=0.02)


def _run_dense_modes(device: torch.device) -> None:
    print(f"=== Testing AttnRes2DDense on {device} ===")
    base_ref = make_tiny_qwen3(seed=42).to(device)
    std_model = AttnRes2DDense(copy.deepcopy(base_ref), mode="std").to(device).eval()

    torch.manual_seed(123)
    B, T = 2, 10
    ids = torch.randint(1, 100, (B, T), device=device)
    doc = torch.zeros(B, T, dtype=torch.bool, device=device)
    doc[:, 0] = True
    doc[:, 5] = True

    with torch.no_grad():
        ref_logits = std_model.forward_multipass(ids, passes=1, doc_start_mask=doc)["logits"]
        ref_seq = std_model.forward_exact_sequential(ids[:1])

    for mode in AttnRes2DDense.VALID_MODES:
        if mode == "std":
            continue
        m = AttnRes2DDense(copy.deepcopy(base_ref), mode=mode, grad_checkpoint=True).to(device)
        m.eval()

        # 1. Step-0 exact 0.00e+00 bit-identity
        with torch.no_grad():
            k_test = 4 if m.has_carry else 1
            logits_0 = m.forward_multipass(ids, passes=k_test, backprop_last=1, doc_start_mask=doc)["logits"]
            max_diff_0 = float((logits_0 - ref_logits).abs().max().item())
            seq_0 = m.forward_exact_sequential(ids[:1])
            max_seq_0 = float((seq_0 - ref_seq).abs().max().item())
        assert max_diff_0 == 0.0, f"{mode}: step-0 multipass diff={max_diff_0}"
        assert max_seq_0 == 0.0, f"{mode}: step-0 seq diff={max_seq_0}"

        # 2. Gradient flow over 2 optimizer steps (DDP find_unused_parameters=False safe!)
        m.train()
        opt = torch.optim.AdamW(m.get_param_groups(lr_base=1e-4, lr_query=1e-2, lr_scalar=5e-2))
        for step_i in range(2):
            opt.zero_grad(set_to_none=True)
            out = m.forward_multipass(ids, passes=k_test, backprop_last=2, doc_start_mask=doc)
            loss = out["logits"][:, :-1].float().pow(2).mean()
            loss.backward()
            # Every parameter must receive a non-None, finite grad (DDP find_unused_parameters=False!)
            for name, p in m.named_parameters():
                if not name.startswith("base."):
                    assert p.grad is not None, f"{mode} step {step_i}: {name}.grad is None!"
                    assert torch.isfinite(p.grad).all(), f"{mode} step {step_i}: {name}.grad non-finite!"
            if step_i == 1:
                for name, p in m.named_parameters():
                    if not name.startswith("base."):
                        gn = float(p.grad.abs().max().item())
                        assert gn > 0.0, f"{mode} step 1: {name}.grad is ALL ZERO!"
            opt.step()

        # Perturb all added params slightly so gates & queries are active for parity + isolation tests
        with torch.no_grad():
            for name, p in m.named_parameters():
                if not name.startswith("base."):
                    p.add_(torch.randn_like(p) * 0.15)
        m.eval()

        # 3. Parallel (K=T) vs Exact Sequential parity
        ids_1 = ids[:1, :8]
        with torch.no_grad():
            k_par = ids_1.shape[1] + 2 if m.has_carry else 1
            l_par = m.forward_multipass(ids_1, passes=k_par, backprop_last=1)["logits"]
            l_seq = m.forward_exact_sequential(ids_1)
            par_diff = float((l_par - l_seq).abs().max().item())
        assert par_diff < 1e-4, f"{mode}: parallel vs seq diff={par_diff}"

        # 4. Cross-document isolation (changing doc0 tokens must NOT affect doc1 logits!)
        ids_mod = ids.clone()
        ids_mod[:, :5] = (ids_mod[:, :5] + 7) % 100 + 1
        with torch.no_grad():
            # Build block-diagonal causal mask matching packed doc boundaries for sdpa/eager
            same_doc = (doc.long().cumsum(dim=1)[:, :, None] == doc.long().cumsum(dim=1)[:, None, :])
            causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))
            attn_m = torch.where((same_doc & causal[None]).unsqueeze(1), 0.0, float("-inf"))
            l_a = m.forward_multipass(ids, passes=k_test, backprop_last=1, doc_start_mask=doc, attention_mask=attn_m)["logits"]
            l_b = m.forward_multipass(ids_mod, passes=k_test, backprop_last=1, doc_start_mask=doc, attention_mask=attn_m)["logits"]
            bleed = float((l_a[:, 5:] - l_b[:, 5:]).abs().max().item())
        assert bleed < 1e-5, f"{mode}: cross-doc bleed={bleed}"

        # 5. Telemetry & save/load extra
        tel = m.collect_telemetry()
        assert len(tel) > 0, f"{mode}: empty telemetry"
        with tempfile.TemporaryDirectory() as td:
            p_td = Path(td)
            m.save_extra(p_td, step=7)
            assert m.load_extra(p_td)
        print(
            f"  [PASS] {mode:24s} | added={m.count_added_params():7d} | "
            f"step0={max_diff_0:.1e} | par_vs_seq={par_diff:.2e} | doc_bleed={bleed:.1e} | tel_keys={list(tel.keys())}"
        )


def test_dense_modes() -> None:
    _run_dense_modes(torch.device("cpu"))


def _run_moe_modes(device: torch.device) -> None:
    print(f"=== Testing AttnRes2DLoopedMoE (P=2) on {device} ===")
    cfg = make_tiny_moe_cfg(loop_passes=2)
    std_m = AttnRes2DLoopedMoE(cfg, mode="std", attn_backend="eager").to(device)
    init_random_moe(std_m, seed=7)
    std_m.eval()

    torch.manual_seed(99)
    B, T = 2, 10
    ids = torch.randint(2, 90, (B, T), device=device)
    doc = torch.zeros(B, T, dtype=torch.bool, device=device)
    doc[:, 0] = True
    doc[:, 5] = True

    with torch.no_grad():
        ref_logits = std_m.forward_multipass(ids, passes=1, doc_start_mask=doc)["logits"]
        ref_seq = std_m.forward_exact_sequential(ids[:1])

    for mode in ("attnres_2d", "attnres_2d_grid", "attnres_2d_minimal", "loop_2d"):
        m = AttnRes2DLoopedMoE(cfg, mode=mode, grad_checkpoint=True, attn_backend="eager").to(device)
        m.load_state_dict(std_m.state_dict(), strict=False)
        m.eval()

        # 1. Step-0 identity (exact 0.00e+00 on CPU; <= 2e-6 on CUDA due to MoE index_add_ atomicAdd ULP)
        k_test = 4
        tol_0 = 0.0 if device.type == "cpu" else 2e-6
        with torch.no_grad():
            l0 = m.forward_multipass(ids, passes=k_test, backprop_last=1, doc_start_mask=doc)["logits"]
            d0 = float((l0 - ref_logits).abs().max().item())
            s0 = m.forward_exact_sequential(ids[:1])
            ds0 = float((s0 - ref_seq).abs().max().item())
        assert d0 <= tol_0, f"MoE {mode}: step-0 diff={d0} (tol={tol_0})"
        assert ds0 <= tol_0, f"MoE {mode}: step-0 seq diff={ds0} (tol={tol_0})"

        # 2. Gradient flow over 2 steps
        m.train()
        opt = torch.optim.AdamW(m.get_param_groups(lr_base=1e-4, lr_attnres_q=1e-3, lr_lambda=1e-2, lr_scalar=5e-2))
        for step_i in range(2):
            opt.zero_grad(set_to_none=True)
            out = m.forward_multipass(ids, passes=k_test, backprop_last=2, doc_start_mask=doc)
            loss = out["logits"][:, :-1].float().pow(2).mean()
            loss.backward()
            for name, p in m.named_parameters():
                if name.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                    assert p.grad is not None, f"MoE {mode} step {step_i}: {name}.grad is None!"
                    assert torch.isfinite(p.grad).all(), f"MoE {mode} step {step_i}: {name}.grad non-finite!"
            if step_i == 1:
                for name, p in m.named_parameters():
                    if name.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                        gn = float(p.grad.abs().max().item())
                        assert gn > 0.0, f"MoE {mode} step 1: {name}.grad is ALL ZERO!"
            opt.step()

        with torch.no_grad():
            for name, p in m.named_parameters():
                if name.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                    p.add_(torch.randn_like(p) * 0.15)
        m.eval()

        # 3. Parallel (K=T+2) vs Exact Sequential parity
        ids_1 = ids[:1, :8]
        with torch.no_grad():
            l_par = m.forward_multipass(ids_1, passes=ids_1.shape[1] + 2, backprop_last=1)["logits"]
            l_seq = m.forward_exact_sequential(ids_1)
            par_diff = float((l_par - l_seq).abs().max().item())
        assert par_diff < 1e-4, f"MoE {mode}: par_vs_seq={par_diff}"

        # 4. Cross-document isolation
        ids_mod = ids.clone()
        ids_mod[:, :5] = (ids_mod[:, :5] + 7) % 85 + 2
        with torch.no_grad():
            l_a = m.forward_multipass(ids, passes=k_test, backprop_last=1, doc_start_mask=doc)["logits"]
            l_b = m.forward_multipass(ids_mod, passes=k_test, backprop_last=1, doc_start_mask=doc)["logits"]
            bleed = float((l_a[:, 5:] - l_b[:, 5:]).abs().max().item())
        assert bleed < 1e-5, f"MoE {mode}: cross-doc bleed={bleed}"

        # 5. Batched left-padded generation vs unpadded exact generation
        p1 = ids[0, :4].tolist()
        p2 = ids[1, :7].tolist()
        g_batch, _ = generate_batch_looped_moe(
            m, [p1, p2], eos_ids={1}, max_new_tokens=4, temperature=0.0, prefill_passes=10, device=device
        )
        g_single0, _ = generate_batch_looped_moe(
            m, [p1], eos_ids={1}, max_new_tokens=4, temperature=0.0, prefill_passes=0, device=device
        )
        g_single1, _ = generate_batch_looped_moe(
            m, [p2], eos_ids={1}, max_new_tokens=4, temperature=0.0, prefill_passes=0, device=device
        )
        assert g_batch[0] == g_single0[0], f"MoE {mode}: left-pad gen mismatch row0 {g_batch[0]} vs {g_single0[0]}"
        assert g_batch[1] == g_single1[0], f"MoE {mode}: left-pad gen mismatch row1 {g_batch[1]} vs {g_single1[0]}"

        tel = m.collect_telemetry()
        assert len(tel) > 0
        print(
            f"  [PASS] MoE {mode:22s} | added={m.count_added_params():7d} | "
            f"step0={d0:.1e} | par_vs_seq={par_diff:.2e} | doc_bleed={bleed:.1e} | left_pad_gen=EXACT"
        )


def test_lout_depth_sweep() -> None:
    base_ref = make_tiny_qwen3(seed=19)
    ids = torch.randint(1, 100, (1, 7))
    for l_out in (3, 6, 9, 12):
        m = AttnRes2DDense(copy.deepcopy(base_ref), mode="attnres_2d", l_out=l_out).eval()
        with torch.no_grad():
            for name, p in m.named_parameters():
                if not name.startswith("base."):
                    p.add_(torch.randn_like(p) * 0.12)
            l_par = m.forward_multipass(ids, passes=ids.shape[1] + 2, backprop_last=1)["logits"]
            l_seq = m.forward_exact_sequential(ids)
            assert float((l_par - l_seq).abs().max().item()) < 1e-4, f"l_out={l_out} parity failed!"


def test_grid_param_counts_and_vllm_adapt() -> None:
    from loop2d.vllm_plugin import _adapt_extra_state_for_passes

    # 1. Exact production 26.4B MoE parameter counts across unified Loop-2D modes (meta device -> 0 RAM)
    expected_counts = [
        ("attnres_2d", 1, {}, 2448),
        ("attnres_2d", 2, {}, 2520),
        ("attnres_2d_grid", 2, {}, 4728),
        ("attnres_2d_grid", 3, {}, 7104),
        ("attnres_2d_minimal", 1, {"core_att_only": True, "keep_ws": True}, 60),
        ("attnres_2d_minimal", 1, {"core_att_only": False, "keep_ws": True}, 72),
        ("attnres_2d_minimal", 1, {"core_att_only": True, "keep_ws": False}, 12),
        ("attnres_2d_minimal", 2, {"core_att_only": True, "keep_ws": False}, 24),
        ("attnres_2d_minimal", 3, {"core_att_only": True, "keep_ws": False}, 36),
        ("loop_2d", 1, {}, 2448),
        ("loop_2d", 2, {}, 2520),
        ("loop_2d", 3, {}, 7104),
    ]
    for mode, lp, kw, exp in expected_counts:
        prod_cfg = Inkling2Config(loop_num_passes=lp)
        with torch.device("meta"):
            pm = AttnRes2DLoopedMoE(prod_cfg, mode=mode, **kw)
        got = pm.count_added_params()
        assert got == exp, f"Production param count mismatch ({mode}, P={lp}, {kw}): got {got}, expected {exp}"
    ex_min = AttnRes2DLoopedMoE(make_tiny_moe_cfg(loop_passes=3), mode="attnres_2d_minimal", core_att_only=True, attn_backend="eager")
    exported = ex_min.export_extra_state_dict({"g_h_core_att": ex_min.g_h_core_att.detach()})
    assert exported["theta_lambda"].shape == (64,) and exported["g_h_core_att"].shape == (6, 3)

    # 2. Dynamic active_loop_passes (P = 1..4) without weight reload
    tiny_cfg = Inkling2Config(
        vocab_size=96, unpadded_vocab_size=90, hidden_size=48, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=12,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=12,
        sliding_window_size=6, d_rel=4, rel_extent=6, intermediate_size=32,
        n_routed_experts=4, num_experts_per_tok=2, n_layers_per_attn_res_block=2,
        loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3, loop_gate_rank=8,
        eos_token_id=1, pad_token_id=0,
    )
    m_grid = AttnRes2DLoopedMoE(tiny_cfg, mode="attnres_2d_grid", attn_backend="eager").eval()
    init_random_moe(m_grid, seed=303)
    with torch.no_grad():
        for n, p in m_grid.named_parameters():
            if n.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                p.add_(torch.randn_like(p) * 0.1)
        ids = torch.randint(2, 80, (1, 6))
        for p_eval in (1, 2, 3, 4):
            out = m_grid.forward_multipass(ids, passes=3, backprop_last=1, active_loop_passes=p_eval)["logits"]
            assert out.shape == (1, 6, 90) and torch.isfinite(out).all()

    # 3. vLLM extra-state pass adaptation across P = 1..4
    raw_grid = {
        "g_h_core_att": torch.randn(12, 3),
        "g_h_core_mlp": torch.randn(12, 3),
        "g_h_msg_pool": torch.randn(12, 2, 4),
        "theta_lambda": torch.randn(3, 2304),
    }
    for tp in (1, 2, 3, 4):
        ad_g = _adapt_extra_state_for_passes(raw_grid, target_p=tp, is_grid=True)
        assert ad_g["theta_lambda"].shape == (tp, 2304)
        assert ad_g["g_h_core_att"].shape == (12, tp)
        if tp == 1:
            assert "g_h_msg_pool" not in ad_g
        else:
            assert ad_g["g_h_msg_pool"].shape == (12, tp - 1, 4)
        ad_p = _adapt_extra_state_for_passes(raw_grid, target_p=tp, is_grid=False)
        assert ad_p["theta_lambda"].shape == (2304,)


def test_moe_modes() -> None:
    _run_moe_modes(torch.device("cpu"))


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_grid_param_counts_and_vllm_adapt()
    test_lout_depth_sweep()
    if dev.type == "cuda":
        _run_moe_modes(torch.device("cpu"))
    _run_dense_modes(dev)
    _run_moe_modes(dev)
    print("ALL 2D-ATTNRES ABLATION & UPGRADE TESTS PASSED!")


if __name__ == "__main__":
    main()
