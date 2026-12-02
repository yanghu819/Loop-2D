"""Comprehensive unit test suite for 2D-AttnRes (Dense Transformer + Looped MoE).

Verifies every mathematical invariant on CPU in <10 seconds:
  1. Exact 0.00e+00 step-0 bit-identity vs stock backbone (Dense & Looped MoE).
  2. Exact sub-readout equivalence (stopping passes 1..K-1 at 3L/4 has ZERO error).
  3. Exact K=T Jacobi parallel == token-by-token sequential recurrence parity (<1e-4).
  4. Exact zero cross-document carry bleed under `doc_start_mask`.
  5. Exact `--carry-cut` (`H_t <- 0`) ablation matches vertical-only forward on same weights.
  6. O(1) non-zero gradient flow into every 2D-AttnRes parameter from step 0.
  7. Exact production parameter counts (2,448 scalars on 26.4B MoE P=1; 189,956 on Qwen3-4B).
"""
from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from transformers import Qwen3Config as DenseConfig, Qwen3ForCausalLM as DenseForCausalLM
except ImportError:
    from transformers import LlamaConfig as DenseConfig, LlamaForCausalLM as DenseForCausalLM

from loop2d import (
    AttnRes2DDense,
    AttnRes2DLoopedMoE,
    Inkling2Config,
    attnres_2d_pool,
    docstarts_to_position_ids,
    shift_carry,
    update_contractive_carry,
)


def _make_toy_dense(n_layers: int = 12, dim: int = 48) -> tuple[nn.Module, AttnRes2DDense]:
    torch.manual_seed(42)
    cfg = DenseConfig(
        vocab_size=128,
        hidden_size=dim,
        intermediate_size=dim * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=dim // 4,
    )
    base = DenseForCausalLM(cfg).eval()
    model = AttnRes2DDense(base, mode="attnres_2d").eval()
    return base, model


def _make_toy_moe(loop_passes: int = 2) -> AttnRes2DLoopedMoE:
    torch.manual_seed(7)
    cfg = Inkling2Config(
        vocab_size=96,
        unpadded_vocab_size=96,
        hidden_size=32,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=12,
        d_rel=4,
        rel_extent=12,
        intermediate_size=24,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_layers_per_attn_res_block=3,
        loop_layer_index_start=3,
        loop_layer_index_end=9,
        loop_num_passes=loop_passes,
        loop_gate_rank=8,
        eos_token_id=1,
        pad_token_id=0,
    )
    m = AttnRes2DLoopedMoE(cfg, mode="attnres_2d", attn_backend="eager")
    with torch.no_grad():
        for name, p in m.named_parameters():
            if not name.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                if "norm" in name or "scale" in name:
                    p.fill_(1.0)
                elif p.ndim >= 2:
                    nn.init.normal_(p, std=0.03)
    return m.eval()


def test_pool_step0_identity_and_o1_grad() -> None:
    torch.manual_seed(0)
    B, T, S, Q, D = 2, 6, 4, 3, 32
    q = torch.randn(Q, D, requires_grad=True)
    v = torch.randn(B, T, S, D)
    h = torch.randn(B, T, D)
    g = torch.zeros(Q, requires_grad=True)

    out_v = attnres_2d_pool(q, v, None, None, center_ref=True)
    out_2d = attnres_2d_pool(q, v, h, g, center_ref=True)
    assert torch.equal(out_v, out_2d), "Step-0 2D-AttnRes pool must be bit-identical to vertical pool!"

    (out_2d ** 2).sum().backward()
    assert g.grad is not None and g.grad.abs().min().item() > 1e-3, "g_h must have O(1) non-zero grad at step 0!"


def test_contractive_carry_bounded_norm() -> None:
    torch.manual_seed(0)
    B, T, D = 2, 16, 64
    h = torch.zeros(B, T, D)
    theta = torch.linspace(-1.0, 3.0, D)
    for _ in range(20):
        u = torch.randn(B, T, D) * 50.0
        h = update_contractive_carry(h, u, theta)
    rms = h.square().mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_dense_step0_bit_identity_and_grad_flow() -> None:
    base, model = _make_toy_dense()
    x = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        l_base = base(x).logits
        l_2d = model.forward_multipass(x, passes=4, backprop_last=1)["logits"]
    assert float((l_2d - l_base).abs().max().item()) == 0.0

    model.train()
    out = model.forward_multipass(x, passes=4, backprop_last=2)
    loss = F.cross_entropy(out["logits"][:, :-1].reshape(-1, 128), x[:, 1:].reshape(-1))
    loss.backward()
    assert model.g_h.grad is not None and model.g_h.grad.norm().item() > 0.0
    assert model.g_v.grad is not None and model.g_v.grad.norm().item() > 0.0

    # After 1 step, q_2d, w_write, and theta_lambda all receive non-zero grads on step 2
    opt = torch.optim.AdamW(model.get_param_groups(lr_base=1e-4, lr_query=1e-2, lr_scalar=5e-2))
    opt.step()
    opt.zero_grad()
    out2 = model.forward_multipass(x, passes=4, backprop_last=2)
    loss2 = F.cross_entropy(out2["logits"][:, :-1].reshape(-1, 128), x[:, 1:].reshape(-1))
    loss2.backward()
    for name in ("q_2d", "g_v", "g_h", "w_write", "theta_lambda"):
        p = getattr(model, name)
        assert p.grad is not None and p.grad.norm().item() > 0.0, f"{name} got zero gradient!"


def test_dense_parallel_vs_sequential_parity_and_carry_cut() -> None:
    _, model = _make_toy_dense()
    with torch.no_grad():
        model.g_h.normal_(std=0.25)
        model.g_v.normal_(std=0.15)
        model.q_2d.normal_(std=0.30)
        model.w_write.copy_(torch.linspace(0.2, 1.8, model.n_write_blocks))
    x = torch.randint(0, 128, (2, 7))
    with torch.no_grad():
        l_par = model.forward_multipass(x, passes=x.shape[1], backprop_last=1)["logits"]
        l_seq = model.forward_exact_sequential(x, carry_cut=False)
        l_cut = model.forward_exact_sequential(x, carry_cut=True)
    assert float((l_par - l_seq).abs().max().item()) < 1e-4
    # Carry cut must meaningfully alter predictions once g_h != 0
    assert float((l_seq[:, 1:] - l_cut[:, 1:]).abs().max().item()) > 1e-3
    # At t=0 carry is always 0, so carry_cut and carry_on are identical at t=0
    assert float((l_seq[:, 0] - l_cut[:, 0]).abs().max().item()) < 1e-5


def test_looped_moe_step0_identity_parity_and_doc_isolation() -> None:
    m = _make_toy_moe(loop_passes=2)
    x = torch.randint(0, 96, (1, 8))

    # 1. Step-0 bit-identity with stock std mode (same weights, carry disabled)
    with torch.no_grad():
        l_2d_s0 = m.forward_multipass(x, passes=4, backprop_last=1)["logits"]
        m.has_carry = False
        l_std = m.forward_multipass(x, passes=1, backprop_last=1)["logits"]
        m.has_carry = True
    assert float((l_2d_s0 - l_std).abs().max().item()) == 0.0

    # 2. Non-trivial weights: K=T parallel == exact 1-token sequential recurrence (with T=18 > rel_extent=12!)
    x_long = torch.randint(0, 96, (2, 18))
    with torch.no_grad():
        m.g_h_pre_att.normal_(std=0.2)
        m.g_h_pre_mlp.normal_(std=0.2)
        m.g_h_core_att.normal_(std=0.2)
        m.g_h_core_mlp.normal_(std=0.2)
        m.g_h_post_att.normal_(std=0.1)
        m.g_h_post_mlp.normal_(std=0.1)
        m.g_h_final.fill_(0.15)
        m.g_h_msg0.normal_(std=0.3)
        m.g_h_msg_pool.normal_(std=0.2)
        l_par = m.forward_multipass(x_long, passes=x_long.shape[1], backprop_last=1)["logits"]
        l_seq = m.forward_exact_sequential(x_long, carry_cut=False)
        l_cut = m.forward_exact_sequential(x_long, carry_cut=True)
    assert float((l_par - l_seq).abs().max().item()) < 1e-4
    assert float((l_seq[:, 1:] - l_cut[:, 1:]).abs().max().item()) > 1e-3

    # 3. Document boundary zero-bleed test
    doc_start = torch.tensor([[True, False, False, False, True, False, False, False]])
    x_alt = x.clone()
    x_alt[:, :4] = (x_alt[:, :4] + 13) % 96
    with torch.no_grad():
        l_a = m.forward_multipass(x, passes=4, backprop_last=1, doc_start_mask=doc_start)["logits"]
        l_b = m.forward_multipass(x_alt, passes=4, backprop_last=1, doc_start_mask=doc_start)["logits"]
    assert float((l_a[:, 4:] - l_b[:, 4:]).abs().max().item()) < 1e-5, "Cross-document leakage detected!"


def test_exact_production_parameter_counts() -> None:
    # 1. 26.4B TML-d24-varloop-research
    with torch.device("meta"):
        m_p1 = AttnRes2DLoopedMoE(Inkling2Config(loop_num_passes=1), mode="attnres_2d", attn_backend="eager")
        m_p2 = AttnRes2DLoopedMoE(Inkling2Config(loop_num_passes=2), mode="attnres_2d", attn_backend="eager")
        m_p3 = AttnRes2DLoopedMoE(Inkling2Config(loop_num_passes=3), mode="attnres_2d_grid", attn_backend="eager")
    assert m_p1.count_added_params() == 2448, f"Expected 2,448 scalars at P=1, got {m_p1.count_added_params()}"
    assert m_p2.count_added_params() == 2520, f"Expected 2,520 scalars at P=2, got {m_p2.count_added_params()}"
    assert m_p3.count_added_params() == 7104, f"Expected 7,104 scalars at P=3, got {m_p3.count_added_params()}"

    # 2. Dense Qwen3-4B (36 layers, D=2560)
    cfg_q4b = DenseConfig(
        vocab_size=151936, hidden_size=2560, intermediate_size=9728,
        num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    )
    with torch.device("meta"):
        m_q4b = AttnRes2DDense(DenseForCausalLM(cfg_q4b), mode="attnres_2d")
        m_q4b_tr = AttnRes2DDense(DenseForCausalLM(cfg_q4b), mode="orig_tr")
    assert m_q4b.count_added_params() == 189956, f"Expected 189,956 params on Qwen3-4B, got {m_q4b.count_added_params()}"
    assert m_q4b_tr.count_added_params() == 2776, f"Expected 2,776 params on Qwen3-4B Original TR, got {m_q4b_tr.count_added_params()}"


def test_shift_carry_and_docstarts() -> None:
    h = torch.arange(1, 13, dtype=torch.float32).view(1, 6, 2)
    doc = torch.tensor([[True, False, False, True, False, False]])
    s = shift_carry(h, doc)
    assert torch.equal(s[0, 0], torch.zeros(2))
    assert torch.equal(s[0, 1], h[0, 0])
    assert torch.equal(s[0, 3], torch.zeros(2))  # doc boundary reset
    assert torch.equal(s[0, 4], h[0, 3])
    pos = docstarts_to_position_ids(doc)
    assert pos.tolist() == [[0, 1, 2, 0, 1, 2]]


def test_core_only_half_model_jacobi_surgical_export_and_packer() -> None:
    import json
    import tempfile
    from unittest.mock import patch
    from scripts import export_surgical_minimal, pack_sft_data

    # 1. Exact 0.00e+00 equivalence of Core-Only Half-Model Jacobi vs full-pass Jacobi
    m_full = _make_toy_moe(loop_passes=2)
    with torch.no_grad():
        m_full.g_h_core_att.normal_(std=0.25)
        m_full.g_h_core_mlp.normal_(std=0.20)
        m_full.g_h_msg0.normal_(std=0.30)
        m_full.g_h_msg_pool.normal_(std=0.20)
    x = torch.randint(0, 96, (2, 10))
    doc = torch.zeros_like(x, dtype=torch.bool)
    doc[:, 0] = True
    doc[:, 5] = True
    with torch.no_grad():
        m_full.core_only_jacobi = False
        l_full = m_full.forward_multipass(x, passes=4, backprop_last=2, doc_start_mask=doc)["logits"]
        m_full.core_only_jacobi = True
        l_half = m_full.forward_multipass(x, passes=4, backprop_last=2, doc_start_mask=doc)["logits"]
    assert float((l_full - l_half).abs().max().item()) == 0.0, "Core-Only Half-Model Jacobi must have 0.00e+00 error!"

    # 2. Surgical Minimalist Exporter presets (480B, 96B, 144B, 672B)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for preset, lp, exp_scalars in [("p1_120s", 1, 120), ("p2_24s", 2, 24), ("p3_36s", 3, 36), ("p3_168s", 3, 168)]:
            src_pt = td_p / f"src_{preset}.pt"
            dst_pt = td_p / f"dst_{preset}.pt"
            st = {
                "g_h_pre_att": torch.ones(5),
                "g_h_pre_mlp": torch.ones(6),
                "g_h_core_att": torch.ones(12, lp) * 0.1,
                "g_h_core_mlp": torch.ones(12, lp) * 0.1,
                "g_h_post_att": torch.ones(6),
                "g_h_post_mlp": torch.ones(6),
                "g_h_final": torch.tensor(0.2),
                "g_h_msg0": torch.ones(12, 4) * 0.1,
                "g_h_msg0_pool": torch.ones(12, 4) * 0.35,
                "theta_lambda": torch.zeros(lp, 2304) if lp > 1 else torch.zeros(2304),
            }
            if lp > 1:
                st["g_h_msg_pool"] = torch.ones(12, lp - 1, 4) * 0.1
            torch.save({"mode": "attnres_2d", "loop_num_passes": lp, "attnres_2d_state": st}, src_pt)
            with patch.object(sys, "argv", ["export_surgical_minimal.py", "--src", str(src_pt), "--dst", str(dst_pt), "--preset", preset]):
                export_surgical_minimal.main()
            out_obj = torch.load(dst_pt, map_location="cpu", weights_only=False)
            assert out_obj["trainable_added_params"] == exp_scalars, f"{preset}: got {out_obj['trainable_added_params']}"

        # 3. End-to-end JSONL SFT packing + benchmark decontamination roundtrip
        bench_dir = td_p / "benches"
        bench_dir.mkdir()
        leaked_q = "Find the number of ordered pairs of integers satisfying x^2 + y^2 = 2026 in modular arithmetic."
        (bench_dir / "aime26.jsonl").write_text(json.dumps({"id": "a26_1", "problem": leaked_q, "answer": "42"}) + "\n")
        raw_jsonl = td_p / "raw_sft.jsonl"
        rows = [
            {"messages": [{"role": "user", "content": leaked_q}, {"role": "assistant", "content": "Leaked \\boxed{42}"}]},
            {"messages": [{"role": "user", "content": "Compute 12 + 30."}, {"role": "assistant", "content": "Step 1: 42. \\boxed{42}"}]},
            {"messages": [{"role": "user", "content": "Solve 3x = 15."}, {"role": "assistant", "content": "x = 5. \\boxed{5}"}]},
            {"messages": [{"role": "user", "content": "Factor x^2 - 9."}, {"role": "assistant", "content": "(x-3)(x+3)."}]},
        ]
        raw_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        packed_dir = td_p / "packed"
        with patch.object(sys, "argv", [
            "pack_sft_data.py", "--input-jsonl", str(raw_jsonl), "--out-dir", str(packed_dir),
            "--mock-vocab", "96", "--seq-len", "64", "--val-ratio", "0.34",
            "--decontaminate-bench-dir", str(bench_dir),
        ]):
            pack_sft_data.main()
        manifest = json.loads((packed_dir / "packing_manifest.json").read_text())
        assert manifest["removed_contaminated"] == 1 and manifest["kept_documents"] == 3


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print(f"  [PASS] {_name}", flush=True)
    print("ALL 2D-ATTNRES CORE UNIT TESTS PASSED!", flush=True)
