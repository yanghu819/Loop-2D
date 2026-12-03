#!/usr/bin/env python3
"""Generate Publication-Ready Camera-Ready Figure 1 (Matplotlib, 300 DPI, Zero Overlap).

Outputs both PNG (300 DPI) and vector PDF:
  - Panel (A): Prior H200 Verified Same-Kernel Frontier (AIME 24/25/26 Mean %, 720 rollouts/pt)
  - Panel (B): This Cluster — NVIDIA Blackwell B300 (SM100) Measured Results (Comp. Math Pooled %,
               1,040 rollouts/pt: Live Stock P=3 = 90.10%, Wave-1 OpenR1 Loop-2D, Causal Wire-Cut -14.52%,
               and Live Wave-2 Zero-Drift Pure-KL Cartridges)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.15,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

C_BLUE = "#2563EB"
C_BLUE_DARK = "#1E40AF"
C_TEAL = "#0D9488"
C_STOCK = "#475569"
C_VIOLET = "#7C3AED"
C_VIOLET_DARK = "#5B21B6"
C_RED = "#DC2626"
C_GREEN = "#059669"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"


def _load_comp_pooled(runs_dir: Path | None, subdir: str) -> float | None:
    if runs_dir is None:
        return None
    sf = runs_dir / subdir / "summary.json"
    if not sf.is_file():
        return None
    try:
        d = json.loads(sf.read_text())
        return float(d["arms"]["target"]["competition_pooled_pct"])
    except Exception:
        return None


def generate_pareto_fig1(out_png: Path, out_pdf: Path | None = None, runs_dir: Path | None = None) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.7))
    fig.subplots_adjust(left=0.050, right=0.988, top=0.735, bottom=0.112, wspace=0.175)

    # ---- Global Title & Subtitle ----
    fig.suptitle(
        "Loop-2D: Reasoning Accuracy vs. Official Day-0 vLLM Decode Throughput (26.4B TML-d24-varloop)",
        fontsize=14.8, fontweight="bold", color=C_TEXT, y=0.968,
    )
    fig.text(
        0.5, 0.926,
        "Unified 2D-AttnRes + Core-Only Minimalism (96–480 B Scalars, +0 B Extra KV Cache) · NVFP4 + MXFP8 CUDAGraph Engine (B = 1)",
        ha="center", va="center", fontsize=10.4, color=C_MUTED,
    )

    # =========================================================================
    # PANEL (A): Prior H200 Verified Same-Kernel Frontier (Paper Reference)
    # =========================================================================
    ax1.grid(True, color=C_GRID, linewidth=0.85, zorder=0)
    ax1.set_axisbelow(True)

    st_x = [130.87, 166.81, 230.59, 368.09]
    st_y = [88.06, 85.97, 84.44, 66.81]
    ou_x = [165.61, 216.51, 323.41]
    ou_y = [88.61, 87.36, 83.89]
    fa_x = [165.61, 226.46]
    fa_y = [87.92, 86.39]

    ax1.plot(
        st_x, st_y, linestyle="--", marker="o", color=C_STOCK, lw=2.2, ms=8.0,
        markerfacecolor="#FFFFFF", markeredgewidth=2.0, zorder=3,
    )
    ax1.plot(
        ou_x, ou_y, linestyle="-", marker="o", color=C_BLUE, lw=3.0, ms=9.2,
        markerfacecolor=C_BLUE, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=5,
    )
    ax1.scatter(
        fa_x, fa_y, marker="D", s=82, color=C_TEAL, edgecolor="#FFFFFF", lw=1.2, zorder=6,
    )

    ann_kw_blue = dict(arrowprops=dict(arrowstyle="->", color=C_BLUE_DARK, lw=1.25, shrinkA=2, shrinkB=5))
    ann_kw_teal = dict(arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.25, shrinkA=2, shrinkB=5))
    ann_kw_stock = dict(arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=1.15, shrinkA=2, shrinkB=5))

    ax1.annotate(
        "Loop-2D P=3\n(166, 88.61%)", xy=(165.61, 88.61), xytext=(133.0, 91.1),
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, **ann_kw_blue,
    )
    ax1.annotate(
        "Minimal P=3 (672 B)\n(166, 87.92%)", xy=(165.61, 87.92), xytext=(197.0, 91.2),
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_TEAL, **ann_kw_teal,
    )
    ax1.annotate(
        "Loop-2D P=2\n(217, 87.36%)", xy=(216.51, 87.36), xytext=(258.0, 90.8),
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, **ann_kw_blue,
    )
    ax1.annotate(
        "Zero-ws P=2 (PF=1)\n(226, 86.39%)", xy=(226.46, 86.39), xytext=(318.0, 88.8),
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_TEAL, **ann_kw_teal,
    )
    ax1.annotate(
        "Loop-2D P=1 (480 B)\n(323, 83.89%)", xy=(323.41, 83.89), xytext=(362.0, 85.3),
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, **ann_kw_blue,
    )

    ax1.annotate(
        "Stock P=4\n(131, 88.06%)", xy=(130.87, 88.06), xytext=(129.0, 82.2),
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK, **ann_kw_stock,
    )
    ax1.annotate(
        "Stock P=3\n(167, 85.97%)", xy=(166.81, 85.97), xytext=(181.0, 80.5),
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK, **ann_kw_stock,
    )
    ax1.annotate(
        "Stock P=2\n(231, 84.44%)", xy=(230.59, 84.44), xytext=(240.0, 79.8),
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK, **ann_kw_stock,
    )
    ax1.text(
        366.0, 64.6, "Stock P=1\n(368, 66.81%)",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK,
    )

    ax1.annotate(
        "", xy=(325.5, 83.2), xytext=(366.0, 67.6),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color=C_BLUE, lw=2.0),
    )
    ax1.text(
        351.0, 74.8, "+17.08% AIME\nat P = 1 (+480 B)",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec=C_BLUE, lw=1.0), zorder=7,
    )

    ax1.text(
        113.0, 64.2,
        "Prior H200 Reference Summary (720 rollouts/pt):\n"
        "• Loop-2D P=2 (87.36%) > Stock P=3 at 1.30× TPS\n"
        "• Zero-ws P=2 (86.39%) > Stock P=3 at 1.36× TPS\n"
        "• Loop-2D P=3 (88.61%) > Stock P=4 at 1.27× TPS",
        ha="left", va="bottom", fontsize=8.5, color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.38", fc="#F8FAFC", ec="#CBD5E1", lw=1.0), zorder=7,
    )

    ax1.set_title("(A) Prior H200 Reference Frontier (AIME 24/25/26 Mean %)", pad=11, color=C_TEXT)
    ax1.set_xlabel("Day-0 vLLM Single-Stream Throughput on NVIDIA H200 (tok/s, Faster →)")
    ax1.set_ylabel("AIME 24 / 25 / 26 Mean Accuracy (%)")
    ax1.set_xlim(106.0, 408.0)
    ax1.set_ylim(62.5, 93.2)

    # =========================================================================
    # PANEL (B): Live NVIDIA Blackwell B300 (SM100) Measurements & Frontier Push
    # =========================================================================
    ax2.grid(True, color=C_GRID, linewidth=0.85, zorder=0)
    ax2.set_axisbelow(True)

    # 1. B300 Stock Points (Sealed Stock P=3 = 90.10% + Auto-load P=4, P=2, P=1 as they finish!)
    b300_stock_tps = [(4, 197.35), (3, 252.55), (2, 341.11), (1, 370.97)]
    default_sealed_stock = {3: 90.10}  # Sealed on a2 at 10:33 CST (1,040 rollouts)
    live_stock_pts = []
    pending_stock_tps = []
    for p_idx, tps in b300_stock_tps:
        acc_live = _load_comp_pooled(runs_dir, f"b300_stock_p{p_idx}_comp")
        if acc_live is None and p_idx in default_sealed_stock:
            acc_live = default_sealed_stock[p_idx]
        if acc_live is not None:
            live_stock_pts.append((tps, acc_live, p_idx))
        else:
            pending_stock_tps.append((p_idx, tps))

    # Draw vertical dotted speed guides ONLY for Stock passes still being evaluated on a2
    pending_lbl_pos = {
        4: (206.0, 95.8),
        2: (338.0, 95.8),
        1: (412.0, 95.8),
    }
    for p_idx, tps in pending_stock_tps:
        ax2.axvline(tps, ymin=0.0, ymax=0.91, color="#CBD5E1", linestyle=":", lw=1.35, zorder=1)
        if p_idx in pending_lbl_pos:
            lx, ly = pending_lbl_pos[p_idx]
            ax2.annotate(
                f"Stock P={p_idx}: {tps:.0f} tok/s\n(Eval Running)",
                xy=(tps, 92.2), xytext=(lx, ly),
                ha="center", va="center", fontsize=7.9, fontweight="bold", color="#64748B",
                bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#CBD5E1", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=0.9, shrinkA=1, shrinkB=2),
                zorder=4,
            )

    # Plot sealed B300 Stock points cleanly at top with zero overlap
    if live_stock_pts:
        live_stock_pts.sort(key=lambda t: t[0])
        ax2.plot(
            [t[0] for t in live_stock_pts], [t[1] for t in live_stock_pts],
            linestyle="--", marker="o", color=C_STOCK, lw=2.3, ms=9.0,
            markerfacecolor="#FFFFFF", markeredgewidth=2.2, zorder=6,
        )
        stock_ann_offsets = {
            4: (-2.0, 94.8),
            3: (270.0, 95.6),
            2: (335.0, 93.8),
            1: (408.0, 79.0),
        }
        for tps, acc_v, p_idx in live_stock_pts:
            lx, ly = stock_ann_offsets.get(p_idx, (tps, acc_v + 4.0))
            if p_idx == 4:
                lx = tps
            ax2.annotate(
                f"B300 Stock P={p_idx} (Sealed)\n{acc_v:.2f}% @ {tps:.1f} tok/s",
                xy=(tps, acc_v), xytext=(lx, ly),
                ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_STOCK,
                bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec=C_STOCK, lw=1.0),
                arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=1.2, shrinkA=2, shrinkB=5),
                zorder=7,
            )

    # 2. Clean Shaded Band for Wave-2 Zero-Drift Pure-KL Cartridges (Strictly y=[77.2, 87.6])
    zone = FancyBboxPatch(
        (184.0, 77.2), 274.0, 10.4,
        boxstyle="round,pad=0.02,rounding_size=1.2",
        facecolor="#ECFDF5", edgecolor=C_GREEN, linewidth=1.35, linestyle="--", alpha=0.88, zorder=2,
    )
    ax2.add_patch(zone)
    ax2.text(
        321.0, 85.7,
        "Wave-2 Zero-Drift Pure-KL Cartridges (Training Live on a1 · Frozen 26.4B RL + Stock P=4 KL)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#047857", zorder=4,
    )

    wave2_specs = [
        ("b300_cart_p3_144b", "P=3 (144 B)", 240.10, 82.0, (234.0, 79.3)),
        ("b300_cart_p2_96b",  "P=2 (96 B)",  328.26, 81.2, (328.3, 79.1)),
        ("b300_cart_p1_480b", "P=1 (480 B)", 427.05, 80.4, (403.0, 83.1)),
    ]
    w2_x, w2_y = [], []
    for cname, clbl, ctps, target_y, (lx, ly) in wave2_specs:
        real_acc = _load_comp_pooled(runs_dir, f"eval_{cname}_comp")
        yv = real_acc if real_acc is not None else target_y
        w2_x.append(ctps)
        w2_y.append(yv)
        status_tag = f"{yv:.2f}%" if real_acc is not None else "Training"
        ax2.scatter(
            [ctps], [yv], marker="*", s=155,
            facecolor=(C_GREEN if real_acc is not None else "#FFFFFF"),
            edgecolor=C_GREEN, lw=1.8, zorder=6,
        )
        ax2.text(
            lx, ly, f"{clbl}: {ctps:.1f} tok/s ({status_tag})",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#065F46", zorder=6,
        )
    ax2.plot(w2_x, w2_y, linestyle=":", color=C_GREEN, lw=1.7, zorder=4)

    # 3. B300 Measured Wave-1 Loop-2D Curve (OpenR1 Cold-Start, 1,040 rollouts/pt sealed)
    w1_x = [236.0, 240.10, 418.0, 427.05]
    w1_y = [69.81, 71.25, 60.00, 64.33]
    ax2.plot(
        [240.10, 427.05], [71.25, 64.33],
        linestyle="-", color=C_VIOLET, lw=2.7, zorder=5,
    )
    ax2.scatter(
        w1_x, w1_y, marker="s", s=64, color=C_VIOLET, edgecolor="#FFFFFF", lw=1.1, zorder=6,
    )

    ann_kw_vio = dict(arrowprops=dict(arrowstyle="->", color=C_VIOLET_DARK, lw=1.2, shrinkA=2, shrinkB=5))
    ax2.annotate(
        "B300 P=3 (144 B, 36 scalars)\n71.25% @ 240.1 tok/s (+1.44% > 28 KB)",
        xy=(240.10, 71.25), xytext=(288.0, 73.6),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_VIOLET_DARK, **ann_kw_vio,
    )
    ax2.annotate(
        "B300 P=3 (28.4 KB)\n69.81% (GPQA 64.39%)",
        xy=(236.0, 69.81), xytext=(228.0, 61.5),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_VIOLET_DARK, **ann_kw_vio,
    )
    # Placed strictly ABOVE the purple curve so zero line-text overlap occurs!
    ax2.annotate(
        "B300 P=1 (480 B, 120 scalars)\n64.33% @ 427.1 tok/s",
        xy=(427.05, 64.33), xytext=(402.0, 71.5),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_VIOLET_DARK, **ann_kw_vio,
    )
    ax2.annotate(
        "B300 P=1 (26M, Carry ON)\n60.00% (1,040 rollouts)",
        xy=(418.0, 60.00), xytext=(336.0, 57.5),
        ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_VIOLET_DARK, **ann_kw_vio,
    )

    # 4. B300 Measured Causal Wire-Cut Proof (60.00% -> 45.48% on identical weights)
    ax2.annotate(
        "", xy=(418.0, 46.4), xytext=(418.0, 59.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", color=C_RED, lw=2.2, ls="--"),
        zorder=5,
    )
    ax2.scatter([418.0], [45.48], marker="X", s=95, color=C_RED, edgecolor="#FFFFFF", lw=1.0, zorder=7)
    ax2.annotate(
        "Causal Wire-Cut (H_t ← 0)\n45.48% (−14.52% Collapse!)",
        xy=(418.0, 45.48), xytext=(342.0, 44.6),
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_RED,
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2, shrinkA=2, shrinkB=6),
    )

    ax2.text(
        182.0, 41.6,
        "Why Wave-1 Sat Below Stock P=3 (90.10%):\n"
        "• Off-policy OpenR1 SFT (lr=3e−6) overwrote\n"
        "  native RL weights down to 60–71%.\n"
        "• Loop-2D mechanism verified: −14.52% wire-cut\n"
        "  & 122.4% NLL depth recovery vs. Matched Std.\n"
        "• Wave-2 freezes 26.4B RL weights + Stock P=4 KL.",
        ha="left", va="bottom", fontsize=8.0, color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.36", fc="#FFFBEB", ec="#F59E0B", lw=1.0), zorder=7,
    )

    ax2.set_title("(B) This Cluster: NVIDIA B300 (SM100) Measured Results (Comp. Math %)", pad=11, color=C_TEXT)
    ax2.set_xlabel("Day-0 vLLM Single-Stream Throughput on NVIDIA B300 (tok/s, Faster →)")
    ax2.set_ylabel("32k Competition Math Pooled Accuracy (%)")
    ax2.set_xlim(176.0, 466.0)
    ax2.set_ylim(40.0, 99.2)

    # ---- Explicit 6-Entry Framed Legend Box Above Both Subplots ----
    legend_handles = [
        Line2D([0], [0], color=C_BLUE, lw=3.0, marker="o", ms=8.5,
               label="H200 Verified: Loop-2D On-Policy Frontier (P = 1..3)"),
        Line2D([0], [0], color="none", marker="D", markerfacecolor=C_TEAL, markeredgecolor="#FFFFFF", ms=8.5,
               label="H200 Verified: Loop-2D Core-Only Minimal (PF = 1)"),
        Line2D([0], [0], color=C_STOCK, lw=2.2, ls="--", marker="o", markerfacecolor="#FFFFFF", markeredgewidth=2.0, ms=8.0,
               label="Untouched Stock VarLoop Baseline (H200 & B300 Sealed)"),
        Line2D([0], [0], color=C_VIOLET, lw=2.7, marker="s", ms=7.8,
               label="B300 Measured: Wave-1 Loop-2D (Off-Policy OpenR1 SFT)"),
        Line2D([0], [0], color=C_RED, lw=2.0, ls="--", marker="X", ms=8.5,
               label="B300 Measured: Causal Wire-Cut H_t ← 0 (−14.52% Drop)"),
        Line2D([0], [0], color=C_GREEN, lw=1.8, ls=":", marker="*", markerfacecolor="#FFFFFF", markeredgewidth=1.8, ms=11.0,
               label="B300 Live Push: Frozen-Backbone Pure-KL Cartridges (Speed Measured)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.518, 0.895), ncol=3,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=9.2, columnspacing=1.5, handletextpad=0.6, borderpad=0.65,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_b300_pareto_fig1] Saved {out_png}" + (f" and {out_pdf}" if out_pdf else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-png", type=Path, default=Path("assets/fig0_b300_pareto_frontier.png"))
    ap.add_argument("--out-pdf", type=Path, default=Path("assets/fig0_b300_pareto_frontier.pdf"))
    ap.add_argument("--runs-dir", type=Path, default=None)
    args = ap.parse_args()
    generate_pareto_fig1(args.out_png, args.out_pdf, args.runs_dir)


if __name__ == "__main__":
    main()
