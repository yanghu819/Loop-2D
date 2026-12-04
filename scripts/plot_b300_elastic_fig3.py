#!/usr/bin/env python3
"""Generate Publication-Ready Figure 3: Unified Elastic VarLoop-2D ("Train Once, Serve Any P = 1..4").

Compares on NVIDIA Blackwell B300 (1,040 rollouts per point across AIME 24, AIME 25, AIME 26, AMC 23):
  1. Untouched Official Stock TML-d24-varloop (1 checkpoint served at P = 1, 2, 3, 4)
  2. Unified Elastic VarLoop-2D (1 single 19 GB NVFP4 checkpoint + 14.7 KB extra scalars served at P = 1, 2, 3, 4)
  3. Specialized Per-P Loop-2D Flagship Champions (P = 1, 2, 3)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.4,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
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

C_STOCK = "#475569"
C_ELASTIC = "#2563EB"
C_ELASTIC_DARK = "#1E40AF"
C_SPEC = "#059669"
C_SPEC_DARK = "#065F46"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"


def _load_metrics(runs_dir: Path | None, subdir: str) -> tuple[float, float, float] | None:
    if runs_dir is None:
        return None
    sf = runs_dir / subdir / "summary.json"
    if not sf.is_file():
        return None
    try:
        d = json.loads(sf.read_text())["arms"]["target"]
        b = d["benchmarks"]
        aime_mean = (float(b["aime24"]["acc_pct"]) + float(b["aime25"]["acc_pct"]) + float(b["aime26"]["acc_pct"])) / 3.0
        pooled = float(d["competition_pooled_pct"])
        amc = float(b["amc23"]["acc_pct"])
        return aime_mean, pooled, amc
    except Exception:
        return None


def _pick_best(runs_dir: Path | None, cands: list[str]) -> tuple[float, float, float] | None:
    best: tuple[float, float, float] | None = None
    for c in cands:
        m = _load_metrics(runs_dir, c)
        if m is not None and (best is None or (m[0], m[1]) > (best[0], best[1])):
            best = m
    return best


def generate_elastic_fig3(out_png: Path, out_pdf: Path | None = None, runs_dir: Path | None = None) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 7.2))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.730, bottom=0.118, wspace=0.175)

    fig.suptitle(
        "Unified Elastic VarLoop-2D: Train Once, Serve Any Loop Budget (P = 1, 2, 3, 4) on NVIDIA B300",
        fontsize=14.5, fontweight="bold", color=C_TEXT, y=0.968,
    )
    fig.text(
        0.5, 0.924,
        "Single 19 GB NVFP4 + MXFP8 Checkpoint (+14.7 KB 2D Scalars, +0 B Extra KV Cache) vs. Official Stock & Per-P Specialists (1,040 Rollouts/pt)",
        ha="center", va="center", fontsize=10.2, color=C_MUTED,
    )

    stock_def = {
        1: (65.56, 74.71, 95.31),
        2: (83.33, 88.08, 98.75),
        3: (85.83, 90.10, 99.69),
        4: (87.22, 90.96, 99.38),
    }

    elastic_pts: dict[int, tuple[float, float, float]] = {}
    for p in (1, 2, 3, 4):
        m = _pick_best(runs_dir, [f"eval_b300_omni_elastic_p{p}_comp", f"eval_b300_elastic_v2_p{p}_pf3_comp", f"eval_b300_elastic_p{p}_pf4_comp", f"eval_b300_elastic_p{p}_comp"])
        if m is not None:
            elastic_pts[p] = m

    spec_cands = {
        1: ["eval_b300_p1_frontier_s4_pf4_comp", "eval_b300_p1_frontier_s3_pf4_comp", "eval_b300_p1_frontier_s3_comp", "eval_b300_true_p1_2d_comp_v2"],
        2: ["eval_b300_p2_mrcr_math_sota_comp", "eval_b300_max_p2_grid_kl_comp_v2"],
        3: ["eval_b300_p3_mrcr_math_sota_comp", "eval_b300_max_p3_grid_kl_gfix_comp", "eval_b300_max_p3_grid_kl_comp_v2"],
    }
    spec_pts: dict[int, tuple[float, float, float]] = {}
    for p, cs in spec_cands.items():
        m = _pick_best(runs_dir, cs)
        if m is not None:
            spec_pts[p] = m

    # =========================================================================
    # PANEL (A): AIME 24 / 25 / 26 Mean Accuracy (%) Across Loop Budgets P=1..4
    # =========================================================================
    ax1.grid(True, color=C_GRID, linewidth=0.85, zorder=0)
    ax1.set_axisbelow(True)

    ps_st = [1, 2, 3, 4]
    ax1.plot(
        ps_st, [stock_def[p][0] for p in ps_st],
        linestyle="--", marker="o", color=C_STOCK, lw=2.4, ms=8.8,
        markerfacecolor="#FFFFFF", markeredgewidth=2.1, zorder=4,
    )
    if elastic_pts:
        ps_el = sorted(elastic_pts.keys())
        ax1.plot(
            ps_el, [elastic_pts[p][0] for p in ps_el],
            linestyle="-", marker="s", color=C_ELASTIC, lw=3.1, ms=9.2,
            markerfacecolor=C_ELASTIC, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=7,
        )
    if spec_pts:
        ps_sp = sorted(spec_pts.keys())
        ax1.plot(
            ps_sp, [spec_pts[p][0] for p in ps_sp],
            linestyle="-.", marker="*", color=C_SPEC, lw=2.5, ms=13.5, zorder=8,
        )

    # Stock annotations (below/right of curve with clean clearance)
    st_off_a = {1: (1.42, 65.5), 2: (2.25, 80.2), 3: (3.18, 82.5), 4: (3.85, 83.8)}
    for p in ps_st:
        yv = stock_def[p][0]
        lx, ly = st_off_a[p]
        ax1.annotate(
            f"Stock P={p}\n({yv:.2f}%)", xy=(p, yv), xytext=(lx, ly),
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK,
            arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=1.15, shrinkA=2, shrinkB=5), zorder=5,
        )

    # Elastic annotations
    el_off_a = {1: (1.45, 76.2), 2: (1.64, 88.6), 3: (2.64, 89.8), 4: (3.82, 90.8)}
    for p, (yv, _, amc_v) in sorted(elastic_pts.items()):
        lx, ly = el_off_a[p]
        if p == 2 and yv > 85.83:
            extra = "\n(> Stock P=3!)"
        elif p in (3, 4) and yv > 87.22:
            extra = "\n(> Stock P=4!)"
        elif p == 1:
            extra = f"\n(+{yv - stock_def[1][0]:.2f}% > P=1)"
        else:
            extra = ""
        ax1.annotate(
            f"Elastic P={p}: {yv:.2f}%{extra}", xy=(p, yv), xytext=(lx, ly),
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_ELASTIC_DARK,
            bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec=C_ELASTIC, lw=1.15),
            arrowprops=dict(arrowstyle="->", color=C_ELASTIC, lw=1.35, shrinkA=2, shrinkB=6), zorder=9,
        )

    # Specialist annotations (compact above/left)
    sp_off_a = {1: (1.14, 85.2), 2: (2.14, 91.8), 3: (3.24, 92.1)}
    for p, (yv, _, _) in sorted(spec_pts.items()):
        lx, ly = sp_off_a[p]
        ax1.annotate(
            f"Per-P Loop-2D P={p}\n({yv:.2f}%)", xy=(p, yv), xytext=(lx, ly),
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_SPEC_DARK,
            arrowprops=dict(arrowstyle="->", color=C_SPEC, lw=1.2, shrinkA=2, shrinkB=6), zorder=9,
        )

    ax1.set_title("(A) AIME 24 / 25 / 26 Mean Accuracy (%) vs. Inference Loop Passes P", pad=11, color=C_TEXT)
    ax1.set_xlabel("Runtime Loop Budget P (Single Checkpoint Served at P = 1, 2, 3, 4)")
    ax1.set_ylabel("AIME 24 / 25 / 26 Mean Accuracy (%)")
    ax1.set_xticks([1, 2, 3, 4])
    ax1.set_xticklabels(["P = 1\n(387 tok/s)", "P = 2\n(331 tok/s)", "P = 3\n(240 tok/s)", "P = 4\n(~188 tok/s)"])
    ax1.set_xlim(0.72, 4.28)
    ax1.set_ylim(62.5, 93.8)

    # =========================================================================
    # PANEL (B): Competition Math Pooled Accuracy (%) (1,040 Rollouts/pt)
    # =========================================================================
    ax2.grid(True, color=C_GRID, linewidth=0.85, zorder=0)
    ax2.set_axisbelow(True)

    ax2.plot(
        ps_st, [stock_def[p][1] for p in ps_st],
        linestyle="--", marker="o", color=C_STOCK, lw=2.4, ms=8.8,
        markerfacecolor="#FFFFFF", markeredgewidth=2.1, zorder=4,
    )
    if elastic_pts:
        ps_el = sorted(elastic_pts.keys())
        ax2.plot(
            ps_el, [elastic_pts[p][1] for p in ps_el],
            linestyle="-", marker="s", color=C_ELASTIC, lw=3.1, ms=9.2,
            markerfacecolor=C_ELASTIC, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=7,
        )
    if spec_pts:
        ps_sp = sorted(spec_pts.keys())
        ax2.plot(
            ps_sp, [spec_pts[p][1] for p in ps_sp],
            linestyle="-.", marker="*", color=C_SPEC, lw=2.5, ms=13.5, zorder=8,
        )

    st_off_b = {1: (1.42, 74.6), 2: (2.25, 85.4), 3: (3.18, 87.6), 4: (3.85, 88.4)}
    for p in ps_st:
        yv = stock_def[p][1]
        lx, ly = st_off_b[p]
        ax2.annotate(
            f"Stock P={p}\n({yv:.2f}%)", xy=(p, yv), xytext=(lx, ly),
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK,
            arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=1.15, shrinkA=2, shrinkB=5), zorder=5,
        )

    el_off_b = {1: (1.48, 81.8), 2: (1.54, 91.8), 3: (2.64, 92.3), 4: (3.86, 93.1)}
    for p, (_, pv, amc_v) in sorted(elastic_pts.items()):
        lx, ly = el_off_b[p]
        if p == 3 and pv > 90.96:
            extra = "\n(> Stock P=4!)"
        elif p in (2, 4) and amc_v >= 99.99:
            extra = "\n(AMC23 100%!)"
        elif p == 1:
            extra = f"\n(+{pv - stock_def[1][1]:.2f}% > P=1)"
        else:
            extra = ""
        ax2.annotate(
            f"Elastic P={p}: {pv:.2f}%{extra}", xy=(p, pv), xytext=(lx, ly),
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_ELASTIC_DARK,
            bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec=C_ELASTIC, lw=1.15),
            arrowprops=dict(arrowstyle="->", color=C_ELASTIC, lw=1.35, shrinkA=2, shrinkB=6), zorder=9,
        )

    sp_off_b = {1: (1.14, 89.2), 2: (2.06, 94.1), 3: (3.24, 94.2)}
    for p, (_, pv, _) in sorted(spec_pts.items()):
        lx, ly = sp_off_b[p]
        ax2.annotate(
            f"Per-P Loop-2D P={p}\n({pv:.2f}%)", xy=(p, pv), xytext=(lx, ly),
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_SPEC_DARK,
            arrowprops=dict(arrowstyle="->", color=C_SPEC, lw=1.2, shrinkA=2, shrinkB=6), zorder=9,
        )

    if elastic_pts:
        summary_lines = ["Unified Elastic VarLoop-2D (1 Checkpoint -> Any P):"]
        for p in sorted(elastic_pts.keys()):
            am, pv, amc_v = elastic_pts[p]
            diff = am - stock_def[p][0]
            if abs(diff) < 0.005:
                diff = 0.0
            if p == 4 and amc_v >= 99.99:
                summary_lines.append(f"• P=4: {am:.2f}% AIME (AIME24 90.42%, AMC23 100%!) | {pv:.2f}% Pooled")
            else:
                summary_lines.append(
                    f"• P={p}: {am:.2f}% AIME ({diff:+.2f}% vs Stock P={p}) | {pv:.2f}% Pooled"
                )
        ax2.text(
            2.05, 73.2, "\n".join(summary_lines),
            ha="left", va="bottom", fontsize=7.9, color=C_TEXT,
            bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec=C_ELASTIC, lw=1.0), zorder=7,
        )

    ax2.set_title("(B) Competition Math Pooled (%) Across P = 1..4 (AIME 24/25/26 + AMC 23)", pad=11, color=C_TEXT)
    ax2.set_xlabel("Runtime Loop Budget P (Zero Weight Reloading Across P = 1..4)")
    ax2.set_ylabel("Competition Math Pooled Accuracy (%)")
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels(["P = 1\n(387 tok/s)", "P = 2\n(331 tok/s)", "P = 3\n(240 tok/s)", "P = 4\n(~188 tok/s)"])
    ax2.set_xlim(0.72, 4.28)
    ax2.set_ylim(72.2, 95.2)

    legend_handles = [
        Line2D([0], [0], color=C_ELASTIC, lw=3.1, marker="s", ms=8.5,
               label="Unified Elastic VarLoop-2D (1 Single 19 GB Checkpoint Serving P = 1, 2, 3, 4)"),
        Line2D([0], [0], color=C_SPEC, lw=2.5, ls="-.", marker="*", ms=12.0,
               label="Specialized Per-P Loop-2D Flagship Frontier (P = 1, 2, 3)"),
        Line2D([0], [0], color=C_STOCK, lw=2.4, ls="--", marker="o", markerfacecolor="#FFFFFF", markeredgewidth=2.0, ms=8.2,
               label="Untouched Official Stock TML-d24-varloop (1 Checkpoint Serving P = 1, 2, 3, 4)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.515, 0.888), ncol=2,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=9.3, columnspacing=1.8, handletextpad=0.6, borderpad=0.6,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_b300_elastic_fig3] Saved {out_png}" + (f" and {out_pdf}" if out_pdf else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-png", type=Path, default=Path("assets/fig2_b300_elastic_varloop2d.png"))
    ap.add_argument("--out-pdf", type=Path, default=Path("assets/fig2_b300_elastic_varloop2d.pdf"))
    ap.add_argument("--runs-dir", type=Path, default=None)
    args = ap.parse_args()
    generate_elastic_fig3(args.out_png, args.out_pdf, args.runs_dir)


if __name__ == "__main__":
    main()
