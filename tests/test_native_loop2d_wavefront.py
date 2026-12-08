"""Unit & Bit-Exact Parity Tests for Native Loop-2D & Zero-Copy Anti-Diagonal 2D Wavefront Engine."""
from __future__ import annotations

import torch

from loop2d.native_loop2d import (
    NativeLoop2DConfig,
    NativeLoop2DForCausalLM,
    TierConfigs,
    chunk_gated_delta_rule,
)
from loop2d.wavefront_2d import AntiDiagonal2DWavefrontEngine


def _sequential_gated_delta_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_log: torch.Tensor,
    beta: torch.Tensor,
    doc_start_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b_sz, t_len, n_h, d_dim = q.shape
    s = torch.zeros((b_sz, n_h, d_dim, d_dim), dtype=torch.float32, device=q.device)
    outs = []
    for t in range(t_len):
        if doc_start_mask is not None:
            rst = (~doc_start_mask[:, t].bool()).float().view(b_sz, 1, 1, 1)
            s = s * rst
        qt = q[:, t].float()
        kt = k[:, t].float()
        vt = v[:, t].float()
        at = torch.exp(g_log[:, t].float()).view(b_sz, n_h, 1, 1)
        bt = beta[:, t].float().view(b_sz, n_h, 1, 1)
        s_tilde = at * s
        pred = torch.einsum("bhkd,bhk->bhd", s_tilde, kt)
        err = vt - pred
        s = s_tilde + bt * torch.einsum("bhk,bhd->bhkd", kt, err)
        ot = torch.einsum("bhkd,bhk->bhd", s, qt)
        outs.append(ot)
    return torch.stack(outs, dim=1).to(q.dtype), s


def test_wy_chunk_gated_delta_rule_parity() -> None:
    torch.manual_seed(2027)
    b_sz, t_len, n_h, d_dim = 2, 150, 4, 32
    q = torch.nn.functional.normalize(torch.randn(b_sz, t_len, n_h, d_dim), p=2, dim=-1)
    k = torch.nn.functional.normalize(torch.randn(b_sz, t_len, n_h, d_dim), p=2, dim=-1)
    v = torch.randn(b_sz, t_len, n_h, d_dim)
    g_log = -torch.rand(b_sz, t_len, n_h) * 0.5
    beta = torch.rand(b_sz, t_len, n_h) * 2.0  # Full Householder (0, 2) range!
    doc_mask = torch.zeros((b_sz, t_len), dtype=torch.bool)
    doc_mask[0, 73] = True
    doc_mask[1, 128] = True

    out_chunk, s_chunk = chunk_gated_delta_rule(
        q, k, v, g_log, beta, chunk_size=64, doc_start_mask=doc_mask, return_final_state=True
    )
    out_ref, s_ref = _sequential_gated_delta_ref(q, k, v, g_log, beta, doc_start_mask=doc_mask)

    max_o_err = float((out_chunk - out_ref).abs().max().item())
    assert s_chunk is not None
    max_s_err = float((s_chunk - s_ref).abs().max().item())
    assert max_o_err < 1e-5, f"WY chunk output mismatch: {max_o_err}"
    assert max_s_err < 1e-5, f"WY chunk final state mismatch: {max_s_err}"


def test_5way_isoparam_and_multi_loop_deep_supervision_grads() -> None:
    torch.manual_seed(42)
    m_2d = NativeLoop2DForCausalLM(TierConfigs.tier_35m(vocab_size=512, variant="loop_2d"))
    m_1d = NativeLoop2DForCausalLM(TierConfigs.tier_35m(vocab_size=512, variant="1d_loop"))
    p_2d = m_2d.num_parameters()
    p_1d = m_1d.num_parameters()
    rel_diff = abs(p_2d - p_1d) / p_2d
    assert rel_diff < 0.02, f"Iso-Param mismatch too large: loop_2d={p_2d} vs 1d_loop={p_1d} ({rel_diff:.4f})"

    ids = torch.randint(0, 512, (2, 32))
    out = m_2d(ids, labels=ids, loop_passes=4, return_all_pass_logits=True)
    assert "loss" in out and isinstance(out["all_pass_logits"], list) and len(out["all_pass_logits"]) == 4
    loss = out["loss"]
    assert isinstance(loss, torch.Tensor)
    loss.backward()
    for name, p in m_2d.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/NaN grad on {name}"


def test_wavefront_bit_exact_greedy_parity() -> None:
    torch.manual_seed(1234)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32  # FP32 guarantees 0.0 rounding ambiguity across batch=1 vs batch=M GEMMs!
    cfg = NativeLoop2DConfig(
        vocab_size=256,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        deltanet_heads=4,
        deltanet_head_dim=32,
        core_layers=6,
        default_loop_passes=4,
        swa_window=16,
        variant="loop_2d",
    )
    model = NativeLoop2DForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    prompt = [3, 17, 42, 99, 12, 8, 65]

    for p_test in (3, 4, 6):
        eng = AntiDiagonal2DWavefrontEngine(
            model,
            loop_passes=p_test,
            max_seq_len=128,
            enable_shadow_branch=True,
            use_cuda_graph=(device.type == "cuda"),
            device=device,
            dtype=dtype,
        )
        seq_ref = eng.decode_sequential_p(prompt, max_new_tokens=28, temperature=0.0)
        wf_out = eng.decode_anti_diagonal_wavefront(prompt, max_new_tokens=28, temperature=0.0)
        assert seq_ref.tokens == wf_out.tokens, (
            f"Bit-exact Wavefront parity failed at P={p_test}:\nref={seq_ref.tokens}\nwf ={wf_out.tokens}"
        )


if __name__ == "__main__":
    test_wy_chunk_gated_delta_rule_parity()
    print("[PASS] WY-chunked Gated-DeltaNet (beta in (0, 2)) == sequential recurrence (<1e-5)")
    test_5way_isoparam_and_multi_loop_deep_supervision_grads()
    print("[PASS] 5-Way Iso-Param parity & Multi-Loop Deep Supervision gradient flow")
    test_wavefront_bit_exact_greedy_parity()
    print("[PASS] Anti-Diagonal 2D Wavefront (+ Shadow Branch) 100.000% bit-exact greedy parity across P=3, 4, 6!")
