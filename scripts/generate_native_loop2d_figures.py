#!/usr/bin/env python3
"""Generate publication-grade, zero-overlap Native Contractive Loop-2D & Wavefront figures (PNG + PDF).

Implements the 4-pillar publication visual suite signed off in Round-4 co-design:
  1. `fig_native_loop2d_hero.{png,pdf}`: Anti-Diagonal 2D Wavefront Schedule, B300 Triton Single-Tick Latency, & E2E vs Steady-State Speedup.
  2. `fig_native_loop2d_mechanistic.{png,pdf}`: `DynGraphExec` Causal Ablations (`beta<2`, Multi-Loop Supervision, `Wire-Cut`), Zero-Token Depth Extrapolation, & `PySilent-CoT` Compression + `TC^0` Cliff.
  3. `fig_native_loop2d_scaling.{png,pdf}`: 3-Scale (`129M`, `269M`, `684M`) Monotonic Refinement, Entropy-Stratified NLL Gain (`260k` tokens), & Native vs Frozen-26.4B `Wire-Cut` Anatomy.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.95,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})

C_BASE = "#1e293b"
C_2D = "#dc2626"
C_BLUE = "#0284c7"
C_GOLD = "#d97706"
C_PURP = "#7c3aed"
C_GRAY = "#64748b"


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=220)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def make_fig1_hero(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # (a) Anti-Diagonal 2D Wavefront Schedule (Time t x Loop Pass p)
    ax = axes[0]
    T_show, P_show = 7, 4
    grid = np.zeros((P_show, T_show))
    for p_idx in range(P_show):
        for t_idx in range(T_show):
            grid[p_idx, t_idx] = (t_idx + 1) + (p_idx + 1) - 1  # diagonal tick d = t + p - 1
    im = ax.imshow(grid, cmap="YlOrRd", aspect="auto", alpha=0.82, origin="lower")
    for p_idx in range(P_show):
        for t_idx in range(T_show):
            d_tick = int(grid[p_idx, t_idx])
            is_hi = (d_tick == 5)
            txt_c = "#ffffff" if is_hi else "#0f172a"
            if is_hi:
                rect = plt.Rectangle((t_idx - 0.46, p_idx - 0.46), 0.92, 0.92, fill=True,
                                     facecolor="#dc2626", edgecolor="#0f172a", lw=2.0, zorder=3)
                ax.add_patch(rect)
            ax.text(t_idx, p_idx, f"d={d_tick}\n(t{t_idx+1},p{p_idx+1})",
                    ha="center", va="center", fontsize=7.2,
                    fontweight="bold" if is_hi else "normal", color=txt_c, zorder=4)
    ax.set_xticks(range(T_show))
    ax.set_xticklabels([f"t={i+1}" for i in range(T_show)], fontsize=8.5)
    ax.set_yticks(range(P_show))
    ax.set_yticklabels([f"p={i+1}" for i in range(P_show)], fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Token Position t (Zero-Copy Ring idx = t mod M)", fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Loop Depth Pass p", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) Anti-Diagonal Wavefront (B_diag=P in 1 Load)", fontsize=9.8, fontweight="bold")

    # (b) B300 Single-Tick CUDAGraph Latency
    ax = axes[1]
    tiers = ["129M\n(d=1024)", "269M\n(d=1536)", "684M\n(d=2560)"]
    x = np.arange(len(tiers))
    w = 0.24
    pt_p4 = [1.144, 1.259, 1.497]
    tr_p4 = [0.950, 0.975, 1.159]
    tr_p8 = [0.965, 1.014, 1.196]
    seq_p4 = [3.737, 3.918, 4.580]
    ax.bar(x - w, pt_p4, w, color="#94a3b8", label="PyTorch Ring Wavefront P=4")
    ax.bar(x, tr_p4, w, color=C_BLUE, label="Triton-Fused Wavefront P=4")
    ax.bar(x + w, tr_p8, w, color=C_2D, label="Triton-Fused Wavefront P=8")
    ax.plot(x, seq_p4, "o--", color=C_BASE, lw=1.9, ms=6.0, label="Sequential P=4 (4x HBM Loads)")
    for xi, vp4, vp8 in zip(x, tr_p4, tr_p8):
        ax.text(xi, vp4 + 0.09, f"{vp4:.2f}ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
        ax.text(xi + w + 0.03, vp8 + 0.34, f"{vp8:.2f}ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_2D)
    ax.set_xticks(x)
    ax.set_xticklabels(tiers, fontsize=8.8)
    ax.set_ylim(0, 5.45)
    ax.set_ylabel("B300 CUDAGraph Tick Latency (ms)", fontsize=9.2, fontweight="bold")
    ax.set_title("(b) Triton Ring Kernel (<1ms; +3.3% for P=2->8)", fontsize=9.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # (c) Co-Reported End-to-End (incl. Prefill) vs Pure Steady-State Decode Speedup
    ax = axes[2]
    cats = ["129M P=4\n(98.6% WF)", "269M P=4\n(99.2% WF)", "684M P=4\n(96.8% WF)", "129M P=8\n(98.7% WF)"]
    xc = np.arange(len(cats))
    w2 = 0.32
    e2e_sp = [2.267, 2.306, 2.289, 3.472]
    dec_sp = [3.71, 3.78, 3.37, 6.23]
    ax.bar(xc - w2 / 2, e2e_sp, w2, color=C_BLUE, label="End-to-End Wall-Clock (64p + 96g)")
    ax.bar(xc + w2 / 2, dec_sp, w2, color=C_2D, label="Steady-State Decode (B_seq=1)")
    ax.axhline(1.0, color=C_BASE, ls=":", lw=1.2, label="Sequential P-Pass (1.00x)")
    for xi, e_v, d_v in zip(xc, e2e_sp, dec_sp):
        ax.text(xi - w2 / 2, e_v + 0.12, f"{e_v:.2f}x", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_BLUE)
        ax.text(xi + w2 / 2, d_v + 0.12, f"{d_v:.2f}x", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_2D)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylim(0, 7.25)
    ax.set_ylabel("Exact Lossless Speedup Over Sequential (x)", fontsize=9.1, fontweight="bold")
    ax.set_title("(c) Exact Speedup (12/12 Bit-Exact Greedy @ 269M)", fontsize=9.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    plt.tight_layout()
    save_both(fig, out_dir, "fig_native_loop2d_hero")


def make_fig2_mechanistic(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19.2, 4.7), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # (a) DynGraphExec Causal Ablations
    ax = axes[0]
    cats = ["S_5 Track\n(1D-Loop)", "S_5 Track\n(beta<=1)", "S_5 Track\n(Ours b<2)", "T64 k=3\n(No-DS)", "T64 k=3\n(Ours DS)", "T32 k=5\n(Ours P=7)"]
    xa = np.arange(len(cats))
    vals = [31.8, 32.8, 87.7, 43.4, 94.8, 76.9]
    cols = [C_GRAY, C_GOLD, C_2D, "#94a3b8", C_2D, C_BLUE]
    ax.bar(xa, vals, 0.56, color=cols)
    for xi, vv in zip(xa, vals):
        ax.text(xi, vv + 1.8, f"{vv:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax.annotate("Multi-Loop DeepSup:\n+51.4pp @ T64 k=3\n+41.7pp @ T32 k=5\nWire-Cut: -48.1pp!", (-0.30, 56.0),
                fontsize=7.2, fontweight="bold", color=C_2D,
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff7ed", edgecolor="#fdba74"))
    ax.set_xticks(xa)
    ax.set_xticklabels(cats, fontsize=7.3)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)", fontsize=9.2, fontweight="bold")
    ax.set_title("(a) Householder b<2 & Multi-Loop DeepSup", fontsize=9.6, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.7)

    # (b) Zero-Token Test-Time Loop-Depth Extrapolation (T=32, k=6 OOD)
    ax = axes[1]
    ps = [1, 2, 4, 6, 8]
    y_2d = [39.69, 40.44, 52.51, 52.84, 53.33]
    y_1d = [42.42, 42.36, 41.66, 41.63, 41.93]
    y_nods = [50.51, 35.38, 48.22, 47.83, 47.94]
    ax.plot(ps, y_2d, "o-", color=C_2D, lw=2.4, ms=6.2, label="Native Loop-2D (+13.64pp)")
    ax.plot(ps, y_nods, "^--", color=C_GOLD, lw=1.7, ms=5.5, label="Loop-2D No-DeepSup (Inverts @ P=2)")
    ax.plot(ps, y_1d, "s--", color=C_BASE, lw=1.7, ms=5.4, label="Iso-Param 1D-Loop (Flat)")
    for px, py in zip([1, 4, 8], [39.69, 52.51, 53.33]):
        ax.text(px, py + 1.2, f"{py:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_2D)
    ax.set_xticks(ps)
    ax.set_xticklabels([f"P={p}" for p in ps], fontsize=8.5)
    ax.set_ylim(30, 61)
    ax.set_xlabel("Test-Time Loop Passes P (0 Extra Tokens)", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("OOD Multi-Hop Acc @ T=32, k=6 (%)", fontsize=9.0, fontweight="bold")
    ax.set_title("(b) Zero-Token Test-Time Depth Scaling", fontsize=9.6, fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)

    # (c) PySilent-CoT Controlled CoT Compression (N=8)
    ax = axes[2]
    rx = np.arange(4)
    rnames = ["<TR_100>\n(Full CoT)", "<TR_50>\n(50% CoT)", "<TR_25>\n(25% CoT)", "<TR_0>\n(0% Silent)"]
    a_2d = [100.0, 100.0, 100.0, 100.0]
    a_26l = [77.5, 55.0, 26.25, 23.75]
    ax.plot(rx, a_26l, "s--", color=C_BASE, lw=2.0, ms=6.2, label="26L Unshared Hybrid (83.9M, P=1)")
    ax.plot(rx, a_2d, "o-", color=C_2D, lw=2.5, ms=6.8, label="Native Loop-2D (24.8M, P=4 WF)")
    for xi, ms_v in zip(rx, [257, 162, 92, 27]):
        ax.text(xi, 102.2, f"100%\n({ms_v}ms)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_2D)
    for xi, av in zip(rx, a_26l):
        ax.text(xi, av - 7.5, f"{av:.1f}%", ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_BASE)
    ax.set_xticks(rx)
    ax.set_xticklabels(rnames, fontsize=8.1)
    ax.set_ylim(6, 117)
    ax.set_ylabel("Exact Python Execution Acc (%)", fontsize=9.1, fontweight="bold")
    ax.set_title("(c) PySilent-CoT: +76.3pp & 9.7x Speedup", fontsize=9.6, fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    # (d) PySilent-CoT Zero-Shot OOD Program-Length Sweep (<TR_0> Silent Execution)
    ax = axes[3]
    ns = [8, 10, 12, 16]
    xn = np.arange(len(ns))
    ood_2d = [100.0, 100.0, 81.25, 50.78]
    ood_1d = [100.0, 99.22, 92.97, 6.25]
    ood_26l = [21.88, 7.03, 2.34, 1.56]
    ax.plot(xn, ood_2d, "o-", color=C_2D, lw=2.5, ms=6.8, label="Native Loop-2D (24.8M, P=4)")
    ax.plot(xn, ood_1d, "^--", color=C_BLUE, lw=2.0, ms=6.0, label="Iso-Param 1D-Loop (TC^0 Cliff!)")
    ax.plot(xn, ood_26l, "s:", color=C_BASE, lw=1.9, ms=5.8, label="26L Unshared Hybrid (83.9M)")
    ax.annotate("2^4=16 TC^0 Cliff!\nLoop-2D: 50.8%\n1D-Loop: 6.3% (+44.5pp)", (3, 50.78),
                textcoords="offset points", xytext=(-158, -36), fontsize=7.4, fontweight="bold", color=C_2D,
                arrowprops=dict(arrowstyle="->", color=C_2D, lw=1.0),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5"))
    ax.set_xticks(xn)
    ax.set_xticklabels([f"N={n}" + ("\n(OOD)" if n > 10 else "") for n in ns], fontsize=8.3)
    ax.set_ylim(-3, 112)
    ax.set_ylabel("0%-CoT Silent Execution Acc (%)", fontsize=9.1, fontweight="bold")
    ax.set_title("(d) Breaking the 2^4=16 TC^0 Circuit Cliff", fontsize=9.6, fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    plt.tight_layout()
    save_both(fig, out_dir, "fig_native_loop2d_mechanistic")


def make_fig3_scaling_and_wirecut(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=220)
    fig.patch.set_facecolor("#ffffff")

    # (a) 3-Scale Real 32K-Vocab Math+Code+Reasoning Monotonic Refinement
    ax = axes[0]
    ps_lbl = ["P=1", "P=2", "P=3", "P=4", "P=6"]
    xp = np.arange(len(ps_lbl))
    n129_2d = [2.2256, 2.2138, 2.2095, 2.2088, 2.2145]
    n129_1d = [2.4713, 2.4627, 2.4592, 2.4583, 2.4620]
    n269_2d = [2.4766, 2.4605, 2.4545, 2.4542, 2.4660]
    n269_1d = [2.8107, 2.7960, 2.7912, 2.7909, 2.8031]
    n684_2d = [3.4678, 3.4411, 3.4332, 3.4302, 3.4353]
    n684_1d = [3.7086, 3.6828, 3.6738, 3.6690, 3.6667]
    ax.plot(xp, n684_1d, "d--", color="#94a3b8", lw=1.6, ms=5.0, label="684M 1D-Loop (3.669)")
    ax.plot(xp, n684_2d, "o-", color=C_PURP, lw=2.2, ms=5.8, label="684M Loop-2D (3.430 < IsoParam 3.441)")
    ax.plot(xp, n269_1d, "s--", color=C_GRAY, lw=1.6, ms=5.0, label="269M 1D-Loop (2.791)")
    ax.plot(xp, n269_2d, "o-", color=C_BLUE, lw=2.2, ms=5.8, label="269M Loop-2D (2.454 [-0.337 NLL])")
    ax.plot(xp, n129_1d, "^--", color=C_BASE, lw=1.6, ms=5.0, label="129M 1D-Loop (2.458)")
    ax.plot(xp, n129_2d, "o-", color=C_2D, lw=2.3, ms=6.0, label="129M Loop-2D (2.209 [-0.250 NLL])")
    ax.scatter([3, 3, 3], [3.9157, 4.0382, 4.9126], marker="X", s=72, color=C_GOLD, zorder=5,
               label="Same-Weight Wire-Cut P=4 (+1.48~1.71)")
    ax.set_xticks(xp)
    ax.set_xticklabels(ps_lbl, fontsize=8.8)
    ax.set_ylim(2.08, 5.95)
    ax.set_ylabel("Held-Out Math+Code Val NLL (Lower Better)", fontsize=9.1, fontweight="bold")
    ax.set_title("(a) 3-Scale Monotonic Refinement (P=1->4)", fontsize=9.8, fontweight="bold")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    # (b) Entropy-Stratified Depth Refinement Gain (260,014 Held-Out Tokens/Scale)
    ax = axes[1]
    sc_lbl = ["129M\n(260k tok)", "269M\n(260k tok)", "684M\n(260k tok)"]
    xs = np.arange(len(sc_lbl))
    w = 0.25
    g_bot95 = [0.0150, 0.0195, 0.0292]
    g_all = [0.0160, 0.0216, 0.0356]
    g_top5 = [0.0336, 0.0608, 0.1573]
    ax.bar(xs - w, g_bot95, w, color="#94a3b8", label="Bottom-95% Easy Surface Tokens")
    ax.bar(xs, g_all, w, color=C_BLUE, label="All Corpus Tokens (Mean)")
    ax.bar(xs + w, g_top5, w, color=C_2D, label="Top-5% High-Entropy Bottlenecks")
    for xi, b_v, a_v, t_v in zip(xs, g_bot95, g_all, g_top5):
        ax.text(xi + w, t_v + 0.004, f"-{t_v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_2D)
        ax.text(xi - w, b_v + 0.004, f"-{b_v:.3f}", ha="center", va="bottom", fontsize=7.2, color="#475569")
    ax.annotate("5.4x Concentrated on Hard Tokens!\nSuper-linear scaling with size:\n-0.034 -> -0.061 -> -0.157 NLL\nwhile 97-99% easy tokens fast-draft!",
                (-0.28, 0.105), fontsize=7.5, fontweight="bold", color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.30", facecolor="#fef2f2", edgecolor="#fca5a5"))
    ax.set_xticks(xs)
    ax.set_xticklabels(sc_lbl, fontsize=8.8)
    ax.set_ylim(0, 0.188)
    ax.set_ylabel("NLL Reduction from P=1 to P=4 (-Delta NLL)", fontsize=9.0, fontweight="bold")
    ax.set_title("(b) Depth Compute Concentrates on Hard Tokens", fontsize=9.7, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True)

    # (c) Native Pretraining vs Frozen 26.4B MoE Retrofit Wire-Cut Causal Profile
    ax = axes[2]
    p_cats = ["P=1\n(26.4B SFT)", "P=2\n(Retrofit / Native)", "P=4\n(Retrofit / Native)"]
    xp2 = np.arange(len(p_cats))
    w3 = 0.32
    retro_drop = [12.50, 1.81, 0.0]  # AIME accuracy drop (pp) when cutting 2D carry on 26.4B Retrofit
    native_drop = [0.0, 41.55, 47.42]  # DynGraphExec accuracy drop (pp) when cutting 2D state on Native Loop-2D
    ax.bar(xp2 - w3 / 2, retro_drop, w3, color=C_GOLD, label="Frozen-26.4B Retrofit (AIME Drop pp)")
    ax.bar(xp2 + w3 / 2, native_drop, w3, color=C_2D, label="Native Loop-2D (DynGraph Drop pp)")
    for xi, rv, nv in zip(xp2, retro_drop, native_drop):
        if rv > 0:
            ax.text(xi - w3 / 2, rv + 1.0, f"-{rv:.1f}pp", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#b45309")
        else:
            ax.text(xi - w3 / 2 - 0.03, 1.0, "Sat.\n(~0pp)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#b45309")
        if nv > 0:
            ax.text(xi + w3 / 2, nv + 1.0, f"-{nv:.1f}pp\n(+1.6 NLL)", ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_2D)
    ax.set_xticks(xp2)
    ax.set_xticklabels(p_cats, fontsize=8.4)
    ax.set_ylim(0, 59)
    ax.set_ylabel("Same-Weight Wire-Cut Degradation (pp)", fontsize=9.1, fontweight="bold")
    ax.set_title("(c) Frozen Attractor Saturation vs Native 2D", fontsize=9.8, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.4, frameon=True)

    plt.tight_layout()
    save_both(fig, out_dir, "fig_native_loop2d_scaling")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_hero(args.out_dir)
    make_fig2_mechanistic(args.out_dir)
    make_fig3_scaling_and_wirecut(args.out_dir)
    print(f"Generated fig_native_loop2d_{{hero,mechanistic,scaling}}.{{png,pdf}} in {args.out_dir}")


if __name__ == "__main__":
    main()
