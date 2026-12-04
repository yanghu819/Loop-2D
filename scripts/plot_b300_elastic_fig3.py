#!/usr/bin/env python3
"""Generate Publication-Ready Figure 3: Unified Elastic VarLoop-2D ("Train Once, Serve Any P = 1..4").

Strictly compares ONE Single Unified Any-P VarLoop-2D Checkpoint against ONE Untouched Official
Stock (`TML-d24-varloop`) Checkpoint across runtime loop budgets P = 1, 2, 3, 4 (zero per-P specialist curves):
  - Panel (A): Competition Math Pooled Accuracy (%) Across P = 1..4 (1,040 Rollouts/pt, ±1 SE)
  - Panel (B): Multi-Turn Agentic Suite Mean (%) Across P = 1..4 (BFCL v4 + τ²-bench v2 + SWE-bench Verified, ±1 SE)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from plot_b300_official_agentic_fig2 import (
    STOCK_BASELINES,
    TPS_STOCK,
    TPS_UNIFIED,
    resolve_single_unified_family,
)
from plot_b300_pareto_fig1 import SEALED_B300_STOCK_MATH, _resolve_single_unified_math

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.4,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.6,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.15,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

C_STOCK = "#475569"
C_ELASTIC = "#2563EB"
C_ELASTIC_DARK = "#1E40AF"
C_AGENT = "#059669"
C_AGENT_DARK = "#065F46"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"


def _se_pct(acc_pct: float, n: int) -> float:
    p = min(max(acc_pct / 100.0, 1e-6), 1.0 - 1e-6)
    return 100.0 * math.sqrt(p * (1.0 - p) / float(n))


def generate_elastic_fig3(
    out_png: Path,
    out_pdf: Path | None = None,
    runs_dir: Path | None = None,
    unified_prefix: str = "",
    unified_family: str = "",
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 7.4))
    fig.subplots_adjust(left=0.054, right=0.986, top=0.735, bottom=0.130, wspace=0.18)

    math_pref, math_pts = _resolve_single_unified_math(runs_dir, unified_prefix)
    auth_dir = (runs_dir / "authoritative_evals") if runs_dir is not None else None
    ag_fam, ag_by_p = resolve_single_unified_family(auth_dir, unified_family)

    fig.suptitle(
        "Unified Elastic VarLoop-2D: Train Once, Serve Any Loop Budget (P = 1, 2, 3, 4) on NVIDIA B300",
        fontsize=14.4, fontweight="bold", color=C_TEXT, y=0.968,
    )
    fig.text(
        0.5, 0.925,
        "Strictly One Unified 19 GB NVFP4 Checkpoint (<48 KB 2D Scalars, +0 B KV Cache, Zero Weight Reloading) vs. Untouched Stock (±1 SE)",
        ha="center", va="center", fontsize=10.1, color=C_MUTED,
    )

    x_ticks = [1, 2, 3, 4]
    x_labels = [
        f"P = {p}\n(2D {TPS_UNIFIED[p]:.0f} / Stk {TPS_STOCK[p]:.0f} tok/s)"
        for p in x_ticks
    ]

    # =========================================================================
    # PANEL (A): Competition Math Pooled (%) Across P = 1..4
    # =========================================================================
    ax1.grid(True, color=C_GRID, linewidth=0.85, zorder=0)
    ax1.set_axisbelow(True)

    st_math = [SEALED_B300_STOCK_MATH[p][1] for p in x_ticks]
    ax1.errorbar(
        x_ticks, st_math, yerr=[_se_pct(v, 1040) for v in st_math],
        fmt="--o", color=C_STOCK, lw=2.4, ms=8.5, capsize=3.0, elinewidth=1.0,
        markerfacecolor="#FFFFFF", markeredgewidth=2.1, zorder=4,
    )
    for p in x_ticks:
        yv = SEALED_B300_STOCK_MATH[p][1]
        off = {1: (1.36, 74.2), 2: (2.26, 85.2), 3: (3.20, 87.3), 4: (3.82, 88.2)}[p]
        ax1.annotate(
            f"Stock P={p}\n{yv:.2f}%", xy=(p, yv), xytext=off,
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_STOCK,
            arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=1.1, shrinkA=2, shrinkB=5), zorder=5,
        )

    if math_pts:
        ps_m = sorted(math_pts)
        ym = [math_pts[p][1] for p in ps_m]
        ax1.errorbar(
            ps_m, ym, yerr=[_se_pct(v, 1040) for v in ym],
            fmt="-s", color=C_ELASTIC, lw=3.0, ms=9.0, capsize=3.2, elinewidth=1.1,
            markerfacecolor=C_ELASTIC, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=7,
        )
        m_off = {1: (1.34, 83.2), 2: (1.72, 92.2), 3: (2.72, 93.0), 4: (3.76, 93.6)}
        for p in ps_m:
            yv = math_pts[p][1]
            diff = yv - SEALED_B300_STOCK_MATH[p][1]
            ax1.annotate(
                f"Unified 2D P={p}\n{yv:.2f}% ({diff:+.2f}%)", xy=(p, yv), xytext=m_off[p],
                ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_ELASTIC_DARK,
                bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec=C_ELASTIC, lw=1.1),
                arrowprops=dict(arrowstyle="->", color=C_ELASTIC, lw=1.25, shrinkA=2, shrinkB=5), zorder=9,
            )

    ax1.set_title("(A) Competition Math Pooled (%) vs. Loop Budget P (±1 SE)", pad=10, color=C_TEXT)
    ax1.set_xlabel("Runtime Loop Budget P (Single Checkpoint Served at P = 1..4)")
    ax1.set_ylabel("Competition Math Pooled Accuracy (%)")
    ax1.set_xticks(x_ticks)
    ax1.set_xticklabels(x_labels, fontsize=8.7)
    ax1.set_xlim(0.72, 4.28)
    ax1.set_ylim(71.5, 95.8)

    # =========================================================================
    # PANEL (B): Multi-Turn Agentic Frontier Across P = 1..4 (BFCL / SWE / τ²)
    # =========================================================================
    ax2.grid(True, color=C_GRID, linewidth=0.85, zorder=0)
    ax2.set_axisbelow(True)

    st_bfcl = {p: v for _, v, p in STOCK_BASELINES["bfcl"]}
    st_tau2 = {p: v for _, v, p in STOCK_BASELINES["tau2"]}
    st_swe = {p: v for _, v, p in STOCK_BASELINES["swebench"]}

    # Use exact matched subset of agentic suites present at each P (prefer full 3-suite mean when all 3 present, else BFCL+SWE or BFCL)
    common_suites = ["bfcl", "tau2", "swebench"]
    avail_suites = [s for s in common_suites if any(s in ag_by_p.get(p, {}) for p in x_ticks)] or ["bfcl"]
    suite_label_map = {"bfcl": "BFCL v4", "tau2": "τ²-bench", "swebench": "SWE-bench"}
    # Keep identical suite set across Stock and Unified 2D for apples-to-apples comparison!
    matched_suites = [s for s in avail_suites if all(s in ag_by_p.get(p, {}) for p in ag_by_p)] or ["bfcl"]
    eff_n = sum({"bfcl": 800, "tau2": 278, "swebench": 155}[s] for s in matched_suites)
    suite_desc = " + ".join(suite_label_map[s] for s in matched_suites)

    st_ag_map = {"bfcl": st_bfcl, "tau2": st_tau2, "swebench": st_swe}
    st_ag_vals = [sum(st_ag_map[s][p] for s in matched_suites) / len(matched_suites) for p in x_ticks]

    ax2.errorbar(
        x_ticks, st_ag_vals, yerr=[_se_pct(v, eff_n) for v in st_ag_vals],
        fmt="--o", color=C_STOCK, lw=2.4, ms=8.5, capsize=3.0, elinewidth=1.0,
        markerfacecolor="#FFFFFF", markeredgewidth=2.1, zorder=4,
    )

    ylo_b = min(st_ag_vals) - 6.5
    yhi_b = max(st_ag_vals + [sum(ag_by_p[p][s] for s in matched_suites) / len(matched_suites) for p in ag_by_p if all(s in ag_by_p[p] for s in matched_suites)]) + 7.5
    yspan_b = max(12.0, yhi_b - ylo_b)

    for idx_p, p in enumerate(x_ticks):
        yv = st_ag_vals[idx_p]
        dx = 0.22 if p == 1 else (0.16 if p in (2, 3) else -0.16)
        dy = -0.14 * yspan_b
        ax2.annotate(
            f"Stock P={p}\n{yv:.2f}%", xy=(p, yv), xytext=(p + dx, yv + dy),
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_STOCK,
            arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=1.1, shrinkA=2, shrinkB=5), zorder=5,
        )

    ps_ag = [p for p in sorted(ag_by_p) if all(s in ag_by_p[p] for s in matched_suites)]
    if ps_ag:
        y_ag = [sum(ag_by_p[p][s] for s in matched_suites) / len(matched_suites) for p in ps_ag]
        ax2.errorbar(
            ps_ag, y_ag, yerr=[_se_pct(v, eff_n) for v in y_ag],
            fmt="-s", color=C_AGENT, lw=3.0, ms=9.0, capsize=3.2, elinewidth=1.1,
            markerfacecolor=C_AGENT, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=7,
        )
        for p, yv in zip(ps_ag, y_ag):
            diff = yv - st_ag_vals[p - 1]
            dx = 0.24 if p == 1 else (-0.18 if p in (2, 4) else -0.16)
            dy = 0.15 * yspan_b
            ax2.annotate(
                f"Unified 2D P={p}\n{yv:.2f}% ({diff:+.2f}%)", xy=(p, yv), xytext=(p + dx, yv + dy),
                ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_AGENT_DARK,
                bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_AGENT, lw=1.1),
                arrowprops=dict(arrowstyle="->", color=C_AGENT, lw=1.25, shrinkA=2, shrinkB=5), zorder=9,
            )

    ax2.set_title(f"(B) Multi-Turn Agentic Score ({suite_desc}, ±1 SE)", pad=10, color=C_TEXT)
    ax2.set_xlabel("Runtime Loop Budget P (APC Multi-Turn Carry Enabled)")
    ax2.set_ylabel("Matched Agentic Accuracy (%)")
    ax2.set_xticks(x_ticks)
    ax2.set_xticklabels(x_labels, fontsize=8.7)
    ax2.set_xlim(0.72, 4.28)
    ax2.set_ylim(ylo_b, yhi_b)

    legend_handles = [
        Line2D([0], [0], color=C_STOCK, lw=2.4, ls="--", marker="o", markerfacecolor="#FFFFFF", markeredgewidth=2.0, ms=8.2,
               label="Untouched Official Stock TML-d24-varloop (1 Checkpoint Serving P = 1, 2, 3, 4)"),
        Line2D([0], [0], color=C_ELASTIC, lw=3.0, marker="s", ms=8.6,
               label=f"Unified Any-P VarLoop-2D — Math ({math_pref.replace('eval_', '')})"),
        Line2D([0], [0], color=C_AGENT, lw=3.0, marker="s", ms=8.6,
               label=f"Unified Any-P VarLoop-2D — Agentic ({ag_fam})"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.515, 0.892), ncol=2,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=9.1, columnspacing=1.6, handletextpad=0.6, borderpad=0.55,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_b300_elastic_fig3] Saved {out_png} (math={math_pref}, agentic={ag_fam})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-png", type=Path, default=Path("figures/fig2_b300_elastic_varloop2d.png"))
    ap.add_argument("--out-pdf", type=Path, default=Path("figures/fig2_b300_elastic_varloop2d.pdf"))
    ap.add_argument("--runs-dir", type=Path, default=Path("/dev/shm/loop2d/runs"))
    ap.add_argument("--unified-prefix", type=str, default="")
    ap.add_argument("--unified-family", type=str, default="")
    args = ap.parse_args()
    generate_elastic_fig3(
        args.out_png, args.out_pdf, args.runs_dir if args.runs_dir.is_dir() else None, args.unified_prefix, args.unified_family
    )


if __name__ == "__main__":
    main()
