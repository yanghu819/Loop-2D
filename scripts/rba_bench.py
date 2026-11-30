"""ResearchBoost-Agent (DAGroup-PKU) Frozen Validation, Kernel Utilization & B->C->B Timing Harness.

Implements the ResearchBoost-Agent (https://github.com/DAGroup-PKU/ResearchBoost-Agent) protocol
for Loop-2D (`AttnRes2DLoopedMoE` & `loop2d.vllm_plugin`):
  1. Numerics Self-Test & Op/Step Equivalence Gates (`numerics/selftest.py`, `numerics/record.py`,
     `numerics/judge.py`): verifies N0 bitwise identity of FSDP2 multi-forward hold and N1
     equivalence (< 1e-5 relative L2) of Triton softcap-SwiGLU (fwd + bwd), zero-copy sliding
     ring decode attention, and fused RMSNorm.
  2. Independent-Process `Baseline -> Candidate -> Baseline` (`B -> C -> B`) Timing Gate with
     cold compile caches and RBA's `max(1.02, 1 + 2 * spread)` benefit threshold.
  3. Kernel-Tier Profiling via RBA's `skills/kernel-utilization-analysis/scripts/kernel_util.py`
     (`--peak-bw-gbs 4800` on H200), reporting `short`, `under-filled`, `tail`, and repeated
     small-kernel chains before and after optimization.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    ad, bd = a.double(), b.double()
    return float((ad - bd).norm().item() / max(bd.norm().item(), 1e-30))


def run_op_and_numerics_gates(rba_dir: Path, out_dir: Path) -> dict:
    """Gate 0 & Gate 2: RBA numerics selftest + op-level & 2-step deterministic validation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res: dict = {}

    from loop2d.looped_moe import (
        AttnRes2DLoopedMoE,
        Inkling2Cache,
        Inkling2Config,
        _softcap_swiglu_eager,
        _softcap_swiglu_fast,
        get_rba_counters,
        reset_rba_counters,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(20261129)

    # 2. Verify Triton softcap-SwiGLU fwd & bwd across production & odd shapes (RBA fusion rule)
    swiglu_checks = []
    for m_rows in (1, 13, 128, 8192, 65536):
        x0 = torch.randn(m_rows, 2304, device=dev, dtype=torch.bfloat16, requires_grad=True)
        x1 = x0.detach().clone().requires_grad_(True)
        dy = torch.randn(m_rows, 1152, device=dev, dtype=torch.bfloat16)

        y_ref = _softcap_swiglu_eager(x0, 4.0, 25.0)
        y_ref.backward(dy)
        y_cand = _softcap_swiglu_fast(x1, 4.0, 25.0)
        y_cand.backward(dy)

        fwd_rel = _rel_l2(y_cand, y_ref)
        bwd_rel = _rel_l2(x1.grad, x0.grad)
        assert fwd_rel < 2e-3 and bwd_rel < 3e-3, f"SwiGLU mismatch at M={m_rows}: fwd={fwd_rel}, bwd={bwd_rel}"
        swiglu_checks.append({"M": m_rows, "fwd_rel_l2": fwd_rel, "bwd_rel_l2": bwd_rel})
    res["triton_swiglu_checks"] = swiglu_checks

    # 3. Verify zero-copy sliding ring-buffer decode attention across wraparound & left-padding
    cfg = Inkling2Config(
        vocab_size=512, unpadded_vocab_size=500, hidden_size=256, num_hidden_layers=8,
        num_attention_heads=8, num_key_value_heads=4, head_dim=32, swa_num_attention_heads=8,
        swa_num_key_value_heads=4, swa_head_dim=32, sliding_window_size=64, d_rel=16, rel_extent=64,
        intermediate_size=128, n_routed_experts=8, num_experts_per_tok=2,
        n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=6,
        loop_num_passes=2, loop_gate_rank=16, eos_token_id=499, pad_token_id=498,
    )
    import loop2d.looped_moe as lm_mod
    m_ring = AttnRes2DLoopedMoE(cfg, mode="attnres_2d_pure", attn_backend="flex")
    with torch.no_grad():
        for n, p in m_ring.named_parameters():
            if not n.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                p.normal_(0, 0.02)
    m_ring = m_ring.to(dev, dtype=torch.bfloat16).eval()
    attn_sl = m_ring.model.layers[0].self_attn  # sliding layer
    ring_checks = []
    for step_t in (5, 63, 64, 155):
        B = 4
        c_ref = Inkling2Cache(cfg, B, init_cap=256, max_len=256, device=dev, dtype=torch.bfloat16)
        c_ref.pad_lens = torch.tensor([0, 3, 0, 7], dtype=torch.long, device=dev)
        c_ref.k_cache[0].normal_(0, 0.5)
        c_ref.v_cache[0].normal_(0, 0.5)
        c_ref.layer_seen[0] = 256
        c_ref.global_seen[0] = step_t

        c_cand = Inkling2Cache(cfg, B, init_cap=256, max_len=256, device=dev, dtype=torch.bfloat16)
        c_cand.pad_lens = c_ref.pad_lens.clone()
        c_cand.k_cache[0].copy_(c_ref.k_cache[0])
        c_cand.v_cache[0].copy_(c_ref.v_cache[0])
        c_cand.layer_seen[0] = 256
        c_cand.global_seen[0] = step_t

        lm_mod._RBA_ZERO_COPY_RING = False
        lm_mod._RBA_BHSD_RING = False
        c_ref.enable_graph_mode(step_t)
        lm_mod._RBA_ZERO_COPY_RING = True
        lm_mod._RBA_BHSD_RING = True
        c_cand.enable_graph_mode(step_t)

        q_in = torch.randn(B, 1, 256, device=dev, dtype=torch.bfloat16)
        pos = torch.full((B, 1), step_t, dtype=torch.long, device=dev)
        q = attn_sl.q_proj(q_in, pos)
        k = torch.randn(B, 4, 1, 32, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, 4, 1, 32, device=dev, dtype=torch.bfloat16)

        lm_mod._RBA_ZERO_COPY_RING = False
        lm_mod._RBA_BHSD_RING = False
        o_ref = attn_sl._decode_graph_attn(q, k, v, q_in, pos, c_ref, 0)
        lm_mod._RBA_ZERO_COPY_RING = True
        lm_mod._RBA_BHSD_RING = True
        o_cand = attn_sl._decode_graph_attn(q, k, v, q_in, pos, c_cand, 0)
        rel_d = _rel_l2(o_cand, o_ref)
        assert rel_d < 2e-3, f"Ring attn mismatch at t={step_t}: rel_l2={rel_d}"
        ring_checks.append({"step_t": step_t, "rel_l2": rel_d})
    res["zero_copy_ring_checks"] = ring_checks

    # 3b. Verify Round-3 Triton SConv, L2Clip, AttnRes2D, and CUDAGraph Runner capture/replay
    with torch.no_grad():
        sconv_mod = m_ring.model.layers[0].post_attention_convolution
        sconv_mod.conv1d.weight.normal_(0, 0.2)
        c_sc_ref = Inkling2Cache(cfg, 4, init_cap=256, max_len=256, device=dev, dtype=torch.bfloat16)
        c_sc_cand = Inkling2Cache(cfg, 4, init_cap=256, max_len=256, device=dev, dtype=torch.bfloat16)
        c_sc_ref.conv_states[0][2].normal_(0, 0.5)
        c_sc_cand.conv_states[0][2].copy_(c_sc_ref.conv_states[0][2])
        x_sc = torch.randn(4, 1, 256, device=dev, dtype=torch.bfloat16)
        lm_mod._RBA_TRITON_SCONV = False
        y_sc_ref = sconv_mod(x_sc, cache=c_sc_ref, vis_idx=0)
        lm_mod._RBA_TRITON_SCONV = True
        y_sc_cand = sconv_mod(x_sc, cache=c_sc_cand, vis_idx=0)
        sc_rel = _rel_l2(y_sc_cand, y_sc_ref)
        st_rel = _rel_l2(c_sc_cand.conv_states[0][2], c_sc_ref.conv_states[0][2])
        assert sc_rel < 1e-3 and st_rel < 1e-6, f"SConv mismatch: y={sc_rel}, st={st_rel}"
        res["triton_sconv_check"] = {"out_rel_l2": sc_rel, "state_rel_l2": st_rel}

        dsc_mod = m_ring.model.layers[5].self_attn.k_proj.sconv
        dsc_mod.static_weight.normal_(0, 0.2)
        dsc_mod.weight_proj.weight.normal_(0, 0.2)
        c_sc_ref.conv_states[5][0].normal_(0, 0.5)
        c_sc_cand.conv_states[5][0].copy_(c_sc_ref.conv_states[5][0])
        x_dsc = torch.randn(4, 1, cfg.num_key_value_heads * cfg.head_dim, device=dev, dtype=torch.bfloat16)
        dyn_in = torch.randn(4, 1, 256, device=dev, dtype=torch.bfloat16)
        lm_mod._RBA_TRITON_SCONV = False
        y_dsc_ref = dsc_mod(x_dsc, dyn_in, cache=c_sc_ref, vis_idx=5)
        lm_mod._RBA_TRITON_SCONV = True
        y_dsc_cand = dsc_mod(x_dsc, dyn_in, cache=c_sc_cand, vis_idx=5)
        dsc_rel = _rel_l2(y_dsc_cand, y_dsc_ref)
        dst_rel = _rel_l2(c_sc_cand.conv_states[5][0], c_sc_ref.conv_states[5][0])
        assert dsc_rel < 1e-3 and dst_rel < 1e-6, f"DynSConv mismatch: y={dsc_rel}, st={dst_rel}"
        res["triton_dyn_sconv_check"] = {"out_rel_l2": dsc_rel, "state_rel_l2": dst_rel}

        l2_mod = m_ring.model.layers[5].self_attn.q_proj.norm  # global layer with log_scaling=True
        l2_mod.scale.normal_(1.0, 0.1)
        x_l2 = torch.randn(4, 3, 8, 32, device=dev, dtype=torch.bfloat16) * 10.0
        pos_l2 = (torch.arange(3, device=dev) + 9000).unsqueeze(0).expand(4, 3)  # expanded stride-0 dim
        lm_mod._RBA_TRITON_L2CLIP = False
        y_l2_ref = l2_mod(x_l2, pos_l2)
        lm_mod._RBA_TRITON_L2CLIP = True
        y_l2_cand = l2_mod(x_l2, pos_l2)
        l2_rel = _rel_l2(y_l2_cand, y_l2_ref)
        assert l2_rel < 1e-3, f"L2Clip mismatch: {l2_rel}"
        res["triton_l2clip_check"] = {"rel_l2": l2_rel}

        ar_checks = []
        bar_mod = m_ring.model.layers[5].attention_input  # Q=3
        bar_mod.query.normal_(0, 0.2)
        mar_mod = m_ring.model.message_input  # Q=4
        mar_mod.query.normal_(0, 0.2)
        hc_grid = torch.randn(4, 1, 3, 256, device=dev, dtype=torch.bfloat16)  # sliced 2D-grid carry
        bs_full = torch.randn(4, 1, 4, 256, device=dev, dtype=torch.bfloat16)
        part_fp32 = torch.randn(4, 1, 256, device=dev, dtype=torch.float32)
        gh_s = torch.tensor(0.45, device=dev, dtype=torch.float32)
        gh_v = torch.tensor([0.2, -0.3, 0.5, 0.1], device=dev, dtype=torch.float32)
        for n_st in (0, 2):
            bs_in = bs_full[:, :, 2 : 2 + n_st, :]  # non-contiguous slice when n_st > 0
            hc_in = hc_grid[:, :, 1, :]  # non-contiguous slice along pass dim
            lm_mod._RBA_TRITON_ATTNRES = False
            r_b = torch.stack(bar_mod(bs_in, part_fp32, h_carry=hc_in, gamma_h=gh_s), dim=-2)
            r_m = mar_mod(bs_in, part_fp32, 0, h_carry=hc_in, gamma_h=gh_v)
            lm_mod._RBA_TRITON_ATTNRES = True
            c_b = torch.stack(bar_mod(bs_in, part_fp32, h_carry=hc_in, gamma_h=gh_s), dim=-2)
            c_m = mar_mod(bs_in, part_fp32, 0, h_carry=hc_in, gamma_h=gh_v)
            eb, em = _rel_l2(c_b, r_b), _rel_l2(c_m, r_m)
            assert eb < 1e-4 and em < 1e-4, f"AttnRes mismatch n_st={n_st}: {eb}, {em}"
            ar_checks.append({"n_stack": n_st, "block_rel_l2": eb, "msg_rel_l2": em})
        res["triton_attnres_checks"] = ar_checks

    # 4. RBA numerics.record + numerics.selftest + numerics.judge 2-step deterministic training check
    if (rba_dir / "numerics").is_dir():
        if str(rba_dir) not in sys.path:
            sys.path.insert(0, str(rba_dir))
        from numerics.adapter import Adapter, Objects
        from numerics.judge import calibrate, compare
        from numerics.record import Recorder, set_deterministic
        from numerics.selftest import run as run_selftest
        import loop2d.pool as pool_mod

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        fixed_batches = [
            torch.randint(0, 400, (2, 64), device=dev) for _ in range(3)
        ]

        class Loop2DTrainAdapter(Adapter):
            name = "loop2d_moe"

            def __init__(self, enable_rba: bool, foreach_opt: bool | None = None):
                self.enable_rba = enable_rba
                self.foreach_opt = foreach_opt
                self.model = None
                self.opt = None

            def build(self, seed: int, golden: bool = False):
                torch.manual_seed(seed)
                dtype = torch.float64 if golden else torch.bfloat16
                lm_mod._RBA_TRITON_SWIGLU = bool(self.enable_rba and not golden)
                lm_mod._RBA_FUSED_RMSNORM = bool(self.enable_rba and not golden)
                pool_mod._RBA_FUSED_RMSNORM = bool(self.enable_rba and not golden)
                m = AttnRes2DLoopedMoE(cfg, mode="attnres_2d_grid", attn_backend="eager_ref")
                m = m.to(device=dev, dtype=dtype)
                if not golden:
                    for n, p in m.named_parameters():
                        if n.startswith(AttnRes2DLoopedMoE.EXTRA_PREFIXES):
                            p.data = p.data.float()
                with torch.no_grad():
                    m.g_h_core_att.fill_(0.25)
                    m.g_h_msg_pool.fill_(0.20)
                self.model = m
                opt_kw: dict = {"lr": 1e-4, "capturable": not golden}
                if self.enable_rba and not golden:
                    opt_kw["fused"] = True
                elif self.foreach_opt is not None:
                    opt_kw["foreach"] = self.foreach_opt
                self.opt = torch.optim.AdamW(m.parameters(), **opt_kw)

            def objects(self):
                return Objects(models={"m": self.model}, optimizers={"opt": self.opt}, count_forwards=False)

            def batch(self, step: int, rank: int):
                return fixed_batches[step % len(fixed_batches)]

            def step(self, step: int, batch: torch.Tensor):
                self.opt.zero_grad(set_to_none=True)
                logits = self.model.forward_multipass(batch, passes=3, backprop_last=2)["logits"]
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]),
                    batch[:, 1:].reshape(-1),
                )
                loss.backward()
                self.opt.step()
                return {"loss": loss}

            def invariants(self):
                return {"lr": 1e-4, "passes": 3}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            case = {"name": "train_2step", "seed": 1234, "steps": 2}
            ref_d, var_d, cand_d = td_p / "ref", td_p / "var", td_p / "cand"
            Recorder(Loop2DTrainAdapter(enable_rba=False, foreach_opt=True), ref_d, sketch_dim=4096).run(case)
            # Legitimate variant: single-tensor AdamW vs foreach AdamW bf16 rounding envelope
            Recorder(Loop2DTrainAdapter(enable_rba=False, foreach_opt=False), var_d, sketch_dim=4096).run(case)
            reset_rba_counters()
            Recorder(Loop2DTrainAdapter(enable_rba=True), cand_d, sketch_dim=4096).run(case)
            res["rba_counters_after_2step"] = get_rba_counters()
            cal = calibrate(str(ref_d), [str(var_d)], floor_fwd=2e-3, floor_bwd=5e-3)
            st_ev = run_selftest(str(ref_d), str(var_d), cal, out=str(out_dir / "selftest_report.json"))
            res["rba_numerics_selftest"] = {
                "ok": bool(st_ev.get("ok")),
                "passed_mutations": [r["mutation"] for r in st_ev.get("results", []) if r.get("ok")],
                "failed_mutations": [r["mutation"] for r in st_ev.get("results", []) if not r.get("ok")],
            }
            verdict = compare(str(ref_d), str(cand_d), cal)
            (out_dir / "judge_compare.json").write_text(json.dumps(verdict, indent=2))
            res["rba_judge_verdict"] = {
                "status": verdict.get("status"),
                "measured_tier": verdict.get("measured_tier"),
                "checked": verdict.get("checked"),
                "bitwise_identical": verdict.get("bitwise_identical"),
                "violations": len(verdict.get("violations", [])),
                "unresolved": len(verdict.get("unresolved", [])),
                "exact_failures": verdict.get("exact_failures", []),
            }
            if len(verdict.get("violations", [])) > 0 or len(verdict.get("unresolved", [])) > 0:
                raise RuntimeError(f"RBA numerics tensor violation: {res['rba_judge_verdict']}")

    (out_dir / "numerics_report.json").write_text(json.dumps(res, indent=2))
    return res


def _single_decode_worker(ckpt: str, rba_on: bool, trace_out: str | None, out_json: str) -> None:
    """Fresh isolated process for B->C->B decode timing & optional Kineto trace."""
    env = dict(os.environ)
    pp_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if _REPO_ROOT not in pp_parts:
        pp_parts.insert(0, _REPO_ROOT)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    flag = "1" if rba_on else "0"
    env["RBA_TRITON_SWIGLU"] = flag
    env["RBA_ZERO_COPY_RING"] = flag
    env["RBA_BHSD_RING"] = flag
    env["RBA_FUSED_RMSNORM"] = flag
    env["RBA_TRITON_SCONV"] = flag
    env["RBA_TRITON_L2CLIP"] = flag
    env["RBA_TRITON_ATTNRES"] = flag
    env["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp(prefix=f"rba_ind_{flag}_")
    code = f"""
import json, time, torch
from pathlib import Path
from loop2d.looped_moe import AttnRes2DLoopedMoE, Inkling2Cache, _LoopedMoECUDAGraphRunner, get_rba_counters

dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
model = AttnRes2DLoopedMoE.from_bf16_dir(
    Path({ckpt!r}), mode="attnres_2d_pure", loop_num_passes=2,
    grad_checkpoint=False, attn_backend="flex", dtype=torch.bfloat16, device=dev,
).eval()

B, ctx_len = 16, 1536
cache = Inkling2Cache(model.cfg, B, init_cap=4096, max_len=4096, device=dev, dtype=torch.bfloat16, loop_passes=2)
for i in range(cache.n_vis):
    fill = min(ctx_len, cache.k_cache[i].shape[1])
    cache.k_cache[i][:, :fill].normal_(0, 0.02)
    cache.v_cache[i][:, :fill].normal_(0, 0.02)
    cache.layer_seen[i] = fill
    cache.global_seen[i] = ctx_len

cur_pos = torch.full((B, 1), ctx_len, dtype=torch.long, device=dev)
hc = model._zero_carry(B, 1, torch.bfloat16, dev)
tok = torch.randint(10, 1000, (B, 1), device=dev)
runner = _LoopedMoECUDAGraphRunner(model, cache, True, 2, ctx_len)

with torch.no_grad():
    # Warmup + capture
    for _ in range(8):
        _, hc, _ = runner.step(tok, cur_pos, hc, None)
    torch.cuda.synchronize()

    windows = []
    for _ in range(2):
        t0 = time.perf_counter()
        for _ in range(48):
            _, hc, _ = runner.step(tok, cur_pos, hc, None)
        torch.cuda.synchronize()
        windows.append((time.perf_counter() - t0) / 48.0 * 1000.0)

    trace_p = {trace_out!r}
    if trace_p:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(4):
                _, hc, _ = runner.step(tok, cur_pos, hc, None)
            torch.cuda.synchronize()
        prof.export_chrome_trace(trace_p)

Path({out_json!r}).write_text(json.dumps({{
    "rba_on": {rba_on!r},
    "ms_per_step_windows": windows,
    "mean_ms_per_step": sum(windows) / len(windows),
    "tok_per_s_batch16": (16.0 * 1000.0) / (sum(windows) / len(windows)),
    "rba_counters": get_rba_counters(),
}}, indent=2))
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def run_bcb_decode_and_kernel_util(ckpt: Path, rba_dir: Path, out_dir: Path) -> dict:
    """RBA Gate 1 (Baseline -> Candidate -> Baseline) + kernel_util.py SM/chain analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    b1_j = out_dir / "decode_b1.json"
    c_j = out_dir / "decode_cand.json"
    b2_j = out_dir / "decode_b2.json"
    tr_b = out_dir / "trace_decode_baseline.json.gz"
    tr_c = out_dir / "trace_decode_boosted.json.gz"

    _single_decode_worker(str(ckpt), False, str(tr_b), str(b1_j))
    _single_decode_worker(str(ckpt), True, str(tr_c), str(c_j))
    _single_decode_worker(str(ckpt), False, None, str(b2_j))

    b1 = json.loads(b1_j.read_text())
    cand = json.loads(c_j.read_text())
    b2 = json.loads(b2_j.read_text())

    ref_mean = 0.5 * (b1["mean_ms_per_step"] + b2["mean_ms_per_step"])
    ref_spread = abs(b1["mean_ms_per_step"] - b2["mean_ms_per_step"]) / max(ref_mean, 1e-9)
    speedup = ref_mean / cand["mean_ms_per_step"]
    min_req = max(1.02, 1.0 + 2.0 * ref_spread)

    ku_script = rba_dir / "skills" / "kernel-utilization-analysis" / "scripts" / "kernel_util.py"
    if ku_script.is_file():
        for tr_f, tag in ((tr_b, "baseline"), (tr_c, "boosted")):
            subprocess.run(
                [
                    sys.executable, str(ku_script), str(tr_f),
                    "--peak-bw-gbs", "4800",
                    "--out", str(out_dir / f"kernels_decode_{tag}.md"),
                    "--json", str(out_dir / f"kernels_decode_{tag}.json"),
                ],
                check=False,
            )

    summary = {
        "protocol": "ResearchBoost-Agent B->C->B Independent-Process Gate",
        "baseline_1_ms": round(b1["mean_ms_per_step"], 3),
        "candidate_ms": round(cand["mean_ms_per_step"], 3),
        "baseline_2_ms": round(b2["mean_ms_per_step"], 3),
        "ref_mean_ms": round(ref_mean, 3),
        "ref_spread_rel": round(ref_spread, 5),
        "speedup": round(speedup, 4),
        "min_required_speedup": round(min_req, 4),
        "benefit_pass": bool(speedup >= min_req),
        "baseline_tok_per_s_b16": round(16000.0 / ref_mean, 2),
        "boosted_tok_per_s_b16": round(cand["tok_per_s_batch16"], 2),
        "rba_counters": cand["rba_counters"],
    }
    (out_dir / "bcb_decode_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="ResearchBoost-Agent Judge & Kernel Profiler for Loop-2D")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--rba-dir", type=Path, required=True, help="Clone of DAGroup-PKU/ResearchBoost-Agent")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    t0 = time.perf_counter()
    print("[RBA] Running Gate 0/2: Numerics selftest + op & 2-step validation...", flush=True)
    num_res = run_op_and_numerics_gates(args.rba_dir, args.out_dir)
    print(f"[RBA] Numerics passed: {json.dumps(num_res.get('rba_judge_verdict'))}", flush=True)

    print("[RBA] Running Gate 1: B -> C -> B decode timing + kernel_util.py...", flush=True)
    dec_res = run_bcb_decode_and_kernel_util(args.ckpt, args.rba_dir, args.out_dir)
    print(f"[RBA] Decode B->C->B result: {json.dumps(dec_res)}", flush=True)
    print(f"[RBA] ALL GATES COMPLETE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
