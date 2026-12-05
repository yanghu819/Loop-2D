#!/usr/bin/env python3
"""Generate Publication-Ready Camera-Ready Figure 1 (Matplotlib, 300 DPI, Zero Overlap).

Strictly compares ONE Single Unified Any-P (P = 1, 2, 3, 4) VarLoop-2D Checkpoint against
ONE Untouched Official Stock (`TML-d24-varloop`) Checkpoint using paired same-GPU B300 throughput:
  - Panel (A): Prior H200 Reference Frontier (AIME 24/25/26 Mean %, 720 rollouts/pt, ±1 SE)
  - Panel (B): NVIDIA Blackwell B300 (SM100) Same-GPU Frontier (Single Unified Any-P VarLoop-2D
               vs. Untouched Official Stock across P = 1, 2, 3, 4, ±1 SE, Zero Multi-Model Stitching)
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.4,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.8,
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

C_BLUE = "#2563EB"
C_BLUE_DARK = "#1E40AF"
C_STOCK = "#475569"
C_GREEN = "#059669"
C_GREEN_DARK = "#065F46"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"

# Paired same-GPU (a1 GPU 0, 5-trial median) decode throughput from wave6_anyp_p{1..4}_pf2_samegpu.json
B300_TPS_STOCK = {1: 383.18, 2: 356.61, 3: 256.43, 4: 200.43}
B300_TPS_UNIFIED = {1: 372.18, 2: 337.11, 3: 242.28, 4: 189.72}
B300_TPS_LEGACY_WS = {1: 365.27, 2: 304.07, 3: 225.22, 4: 179.06}

SEALED_B300_STOCK_MATH = {
    1: (65.56, 74.71),
    2: (83.33, 88.08),
    3: (85.83, 90.10),
    4: (87.22, 90.96),
}

SEALED_B300_WAVE6_MATH = {
    1: (76.39, 82.79),
    2: (84.72, 89.23),
    3: (84.44, 89.23),
    4: (86.94, 90.96),
}


def _se_pct(acc_pct: float, n: int) -> float:
    p = min(max(acc_pct / 100.0, 1e-6), 1.0 - 1e-6)
    return 100.0 * math.sqrt(p * (1.0 - p) / float(n))


def _load_math_summary(runs_dir: Path | None, subdir: str) -> tuple[float, float] | None:
    if runs_dir is None:
        return None
    sf = runs_dir / subdir / "summary.json"
    if not sf.is_file():
        return None
    try:
        d = json.loads(sf.read_text())["arms"]["target"]
        b = d["benchmarks"]
        if all(k in b for k in ("aime24", "aime25", "aime26")):
            aime_mean = (
                float(b["aime24"]["acc_pct"]) + float(b["aime25"]["acc_pct"]) + float(b["aime26"]["acc_pct"])
            ) / 3.0
        elif all(k in b for k in ("aime24", "aime25")):
            aime_mean = (float(b["aime24"]["acc_pct"]) + float(b["aime25"]["acc_pct"])) / 2.0
        else:
            return None
        pooled = float(d.get("competition_pooled_pct", d.get("overall_pooled_pct", aime_mean)))
        return aime_mean, pooled
    except Exception:
        return None


def _resolve_single_unified_math(
    runs_dir: Path | None, requested_prefix: str
) -> tuple[str, dict[int, tuple[float, float]]]:
    """Load P=1..4 strictly from ONE single unified checkpoint prefix (zero cross-model stitching)."""
    candidates = (
        [requested_prefix]
        if requested_prefix
        else [
            "eval_b300_wave6_anyp",
            "eval_b300_unified_v7",
            "eval_b300_unified_v6",
            "eval_b300_wave6_zero_forget",
            "eval_b300_w5_agentic",
            "eval_b300_omni_elastic",
            "eval_b300_elastic_v2",
        ]
    )
    best_prefix = candidates[0]
    best_pts: dict[int, tuple[float, float]] = {}
    for pref in candidates:
        pts: dict[int, tuple[float, float]] = {}
        for p in (1, 2, 3, 4):
            for sfx in (f"{pref}_p{p}_comp", f"{pref}_p{p}_pf2_comp", f"{pref}_p{p}_pf3_comp", f"{pref}_p{p}_pf4_comp"):
                m = _load_math_summary(runs_dir, sfx)
                if m is not None:
                    pts[p] = m
                    break
        if len(pts) > len(best_pts):
            best_pts = pts
            best_prefix = pref
            if len(pts) == 4:
                break
    if not best_pts and best_prefix in ("eval_b300_wave6_anyp", "b300_wave6_anyp"):
        best_prefix = "eval_b300_wave6_anyp"
        best_pts = dict(SEALED_B300_WAVE6_MATH)
    return best_prefix, best_pts


def generate_pareto_fig1(
    out_png: Path,
    out_pdf: Path | None = None,
    runs_dir: Path | None = None,
    unified_prefix: str = "",
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.6))
    fig.subplots_adjust(left=0.052, right=0.988, top=0.745, bottom=0.115, wspace=0.18)

    chosen_prefix, unified_pts = _resolve_single_unified_math(runs_dir, unified_prefix)
    ckpt_tag = chosen_prefix.replace("eval_", "")

    fig.suptitle(
        "Loop-2D: Reasoning Accuracy vs. Paired Same-GPU vLLM Decode Throughput (26.4B TML-d24-varloop)",
        fontsize=14.6, fontweight="bold", color=C_TEXT, y=0.968,
    )
    fig.text(
        0.5, 0.925,
        f"Single Unified Any-P VarLoop-2D Checkpoint ({ckpt_tag}, <48 KB 2D Scalars, +0 B Extra KV Cache) vs. Untouched Stock Across P = 1..4",
        ha="center", va="center", fontsize=10.2, color=C_MUTED,
    )

    # =========================================================================
    # PANEL (A): Prior H200 Verified Same-Kernel Reference Frontier
    # =========================================================================
    ax1.grid(True, color=C_GRID, linewidth=0.85, zorder=0)
    ax1.set_axisbelow(True)

    st_h200 = [(130.87, 88.06, 4), (166.81, 85.97, 3), (230.59, 84.44, 2), (368.09, 66.81, 1)]
    ou_h200 = [(165.61, 88.61, 3), (216.51, 87.36, 2), (323.41, 83.89, 1)]

    ax1.errorbar(
        [x for x, _, _ in st_h200], [y for _, y, _ in st_h200],
        yerr=[_se_pct(y, 90) for _, y, _ in st_h200],
        fmt="--o", color=C_STOCK, lw=2.2, ms=8.0, capsize=3.0, elinewidth=1.0,
        markerfacecolor="#FFFFFF", markeredgewidth=2.0, zorder=4,
    )
    ax1.errorbar(
        [x for x, _, _ in ou_h200], [y for _, y, _ in ou_h200],
        yerr=[_se_pct(y, 90) for _, y, _ in ou_h200],
        fmt="-o", color=C_BLUE, lw=3.0, ms=9.0, capsize=3.2, elinewidth=1.1,
        markerfacecolor=C_BLUE, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=6,
    )

    ann_blue = dict(arrowprops=dict(arrowstyle="->", color=C_BLUE_DARK, lw=1.25, shrinkA=2, shrinkB=5))
    ann_stock = dict(arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=1.15, shrinkA=2, shrinkB=5))

    ax1.annotate("Loop-2D P=3\n(166, 88.61%)", xy=(165.61, 88.61), xytext=(197.0, 91.9),
                 ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, **ann_blue)
    ax1.annotate("Loop-2D P=2\n(217, 87.36%)", xy=(216.51, 87.36), xytext=(264.0, 90.6),
                 ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, **ann_blue)
    ax1.annotate("Loop-2D P=1\n(323, 83.89%)", xy=(323.41, 83.89), xytext=(352.0, 86.8),
                 ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, **ann_blue)

    ax1.annotate("Stock P=4\n(131, 88.06%)", xy=(130.87, 88.06), xytext=(132.0, 81.6),
                 ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK, **ann_stock)
    ax1.annotate("Stock P=3\n(167, 85.97%)", xy=(166.81, 85.97), xytext=(186.0, 80.5),
                 ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK, **ann_stock)
    ax1.annotate("Stock P=2\n(231, 84.44%)", xy=(230.59, 84.44), xytext=(246.0, 79.6),
                 ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK, **ann_stock)
    ax1.annotate("Stock P=1\n(368, 66.81%)", xy=(368.09, 66.81), xytext=(318.0, 64.8),
                 ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_STOCK, **ann_stock)

    ax1.text(
        113.0, 64.0,
        "Prior H200 Reference (720 rollouts/pt, ±1 SE):\n"
        "• Loop-2D P=1: +17.08% over Stock P=1\n"
        "• Loop-2D P=2 (87.36%) > Stock P=3 at 1.30× TPS\n"
        "• Loop-2D P=3 (88.61%) > Stock P=4 at 1.27× TPS",
        ha="left", va="bottom", fontsize=8.5, color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.36", fc="#F8FAFC", ec="#CBD5E1", lw=1.0), zorder=7,
    )

    ax1.set_title("(A) Prior H200 Reference Frontier (AIME Mean %, ±1 SE)", pad=10, color=C_TEXT)
    ax1.set_xlabel("Day-0 vLLM Single-Stream Throughput on NVIDIA H200 (tok/s, Faster →)")
    ax1.set_ylabel("AIME Mean Accuracy (%)")
    ax1.set_xlim(106.0, 406.0)
    ax1.set_ylim(61.8, 93.8)

    # =========================================================================
    # PANEL (B): Paired Same-GPU B300 Frontier (1 Unified Checkpoint vs 1 Stock)
    # =========================================================================
    ax2.grid(True, color=C_GRID, linewidth=0.85, zorder=0)
    ax2.set_axisbelow(True)

    stock_b300: list[tuple[float, float, float, int]] = []
    for p_i in (4, 3, 2, 1):
        res_s = _load_math_summary(runs_dir, f"b300_stock_p{p_i}_comp") or SEALED_B300_STOCK_MATH[p_i]
        stock_b300.append((B300_TPS_STOCK[p_i], res_s[0], res_s[1], p_i))
    stock_b300.sort(key=lambda t: t[0])

    ax2.errorbar(
        [t[0] for t in stock_b300], [t[1] for t in stock_b300],
        yerr=[_se_pct(t[1], 90) for t in stock_b300],
        fmt="--o", color=C_STOCK, lw=2.4, ms=8.5, capsize=3.0, elinewidth=1.0,
        markerfacecolor="#FFFFFF", markeredgewidth=2.1, zorder=4,
    )

    tps_uni_map = (
        B300_TPS_LEGACY_WS
        if any(k in chosen_prefix for k in ("unified_v7", "unified_v6", "w5_agentic", "omni_elastic"))
        else B300_TPS_UNIFIED
    )
    uni_b300 = sorted(
        [(tps_uni_map[p_i], unified_pts[p_i][0], unified_pts[p_i][1], p_i) for p_i in unified_pts],
        key=lambda t: t[0],
    )
    if uni_b300:
        ax2.errorbar(
            [t[0] for t in uni_b300], [t[1] for t in uni_b300],
            yerr=[_se_pct(t[1], 90) for t in uni_b300],
            fmt="-s", color=C_GREEN, lw=3.0, ms=9.2, capsize=3.2, elinewidth=1.1,
            markerfacecolor=C_GREEN, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=7,
        )

    # Collision-free normalized label placement for Panel B
    xlo, xhi = 152.0, 448.0
    ylo, yhi = 61.5, 95.8
    xspan, yspan = xhi - xlo, yhi - ylo
    placed_boxes: list[tuple[float, float, float, float]] = []
    all_pts_n = [((x - xlo) / xspan, (y - ylo) / yspan) for x, y, _, _ in stock_b300 + uni_b300]
    segs_n: list[tuple[float, float, float, float]] = []
    for curve in (stock_b300, uni_b300):
        for a, b in zip(curve, curve[1:]):
            segs_n.append(((a[0] - xlo) / xspan, (a[1] - ylo) / yspan, (b[0] - xlo) / xspan, (b[1] - ylo) / yspan))

    def _pick_b2(xn: float, yn: float, bw: float, bh: float, cands: list[tuple[float, float]]) -> tuple[float, float]:
        best_xy = (xn, yn)
        best_pen = 1e18
        for dx, dy in cands:
            cx = min(max(xn + dx, bw * 0.54), 1.0 - bw * 0.54)
            cy = min(max(yn + dy, bh * 0.56), 1.0 - bh * 0.56)
            b0, b1, b2, b3 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            pen = 0.0
            for p0, p1, p2, p3 in placed_boxes:
                ox = max(0.0, min(b2, p2) - max(b0, p0) + 0.045)
                oy = max(0.0, min(b3, p3) - max(b1, p1) + 0.045)
                if ox > 0 and oy > 0:
                    pen += 500000.0 * ox * oy + 50000.0
            for px, py in all_pts_n:
                if (b0 - 0.03) <= px <= (b2 + 0.03) and (b1 - 0.04) <= py <= (b3 + 0.04):
                    pen += 12000.0
            for sx1, sy1, sx2, sy2 in segs_n:
                for ts in (0.15, 0.30, 0.45, 0.60, 0.75, 0.88):
                    qx, qy = sx1 + ts * (sx2 - sx1), sy1 + ts * (sy2 - sy1)
                    if (b0 - 0.015) <= qx <= (b2 + 0.015) and (b1 - 0.02) <= qy <= (b3 + 0.02):
                        pen += 2500.0
            pen += ((cx - (xn + dx)) ** 2 + (cy - (yn + dy)) ** 2) * 25.0
            if pen < best_pen:
                best_pen = pen
                best_xy = (cx, cy)
        placed_boxes.append((best_xy[0] - bw / 2, best_xy[1] - bh / 2, best_xy[0] + bw / 2, best_xy[1] + bh / 2))
        return xlo + best_xy[0] * xspan, ylo + best_xy[1] * yspan

    # Reserve bottom-left summary box in Panel B so annotations never collide with it
    placed_boxes.append((0.02, 0.03, 0.55, 0.30))

    st_cands = {
        4: [(-0.06, 0.16), (-0.08, 0.14), (-0.04, 0.18)],
        3: [(0.06, -0.17), (0.09, -0.16), (0.04, -0.19)],
        2: [(0.14, 0.11), (0.15, 0.04), (0.12, 0.16)],
        1: [(0.145, 0.02), (0.15, 0.06), (-0.15, 0.04)],
    }
    for tps, aime_v, _, p_i in stock_b300:
        xn, yn = (tps - xlo) / xspan, (aime_v - ylo) / yspan
        tx, ty = _pick_b2(xn, yn, bw=0.21, bh=0.115, cands=st_cands[p_i])
        ax2.annotate(
            f"Stock P={p_i}\n({tps:.1f}, {aime_v:.2f}%)",
            xy=(tps, aime_v), xytext=(tx, ty),
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_STOCK,
            arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=1.1, shrinkA=2, shrinkB=5), zorder=5,
        )

    uni_cands = {
        4: [(0.04, -0.25), (0.01, -0.27), (-0.02, -0.25)],
        3: [(0.10, 0.23), (0.08, 0.24), (0.12, 0.22)],
        2: [(0.06, 0.21), (0.03, 0.21), (0.09, 0.20)],
        1: [(-0.14, -0.16), (-0.16, -0.15), (-0.13, -0.18)],
    }
    for tps, aime_v, pool_v, p_i in uni_b300:
        xn, yn = (tps - xlo) / xspan, (aime_v - ylo) / yspan
        tx, ty = _pick_b2(xn, yn, bw=0.36, bh=0.150, cands=uni_cands[p_i])
        ax2.annotate(
            f"Unified 2D P={p_i}\n{aime_v:.2f}% AIME ({pool_v:.2f}% Pool)\n@ {tps:.1f} tok/s",
            xy=(tps, aime_v), xytext=(tx, ty),
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_GREEN_DARK,
            bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec=C_GREEN, lw=1.1),
            arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.25, shrinkA=2, shrinkB=5), zorder=9,
        )

    p2_vs_s3 = tps_uni_map[2] / B300_TPS_STOCK[3]
    ax2.text(
        166.0, 62.9,
        "Paired Same-GPU B300 Speed (a1 GPU 0, 5-Trial Median):\n"
        f"• Stock P=1..4: {B300_TPS_STOCK[1]:.1f}* / {B300_TPS_STOCK[2]:.1f} / {B300_TPS_STOCK[3]:.1f} / {B300_TPS_STOCK[4]:.1f} tok/s\n"
        f"• Unified 2D P=1..4: {tps_uni_map[1]:.1f} / {tps_uni_map[2]:.1f} / {tps_uni_map[3]:.1f} / {tps_uni_map[4]:.1f} tok/s\n"
        "  (*Stock P=1: 383.2 pre-EOS; 358.4 post-EOS ignore_eos)\n"
        f"• Unified P=2 runs {p2_vs_s3:.2f}× faster than Stock P=3 (+0 B KV)",
        ha="left", va="bottom", fontsize=8.0, color=C_TEXT,
        bbox=dict(boxstyle="round,pad=0.34", fc="#F8FAFC", ec="#CBD5E1", lw=1.0), zorder=7,
    )

    ax2.set_title("(B) Paired Same-GPU B300 Frontier (Single Any-P Checkpoint, ±1 SE)", pad=10, color=C_TEXT)
    ax2.set_xlabel("Same-GPU B300 Day-0 vLLM Decode Throughput (tok/s, Faster →)")
    ax2.set_ylabel("AIME Mean Accuracy (%)")
    ax2.set_xlim(xlo, xhi)
    ax2.set_ylim(ylo, yhi)

    legend_handles = [
        Line2D([0], [0], color=C_STOCK, lw=2.3, ls="--", marker="o", markerfacecolor="#FFFFFF", markeredgewidth=2.0, ms=8.0,
               label="Untouched Official Stock TML-d24-varloop (1 Checkpoint Serving P = 1, 2, 3, 4)"),
        Line2D([0], [0], color=C_BLUE, lw=2.8, marker="o", ms=8.5,
               label="Prior H200 Loop-2D Reference Frontier (Panel A)"),
        Line2D([0], [0], color=C_GREEN, lw=3.0, marker="s", ms=8.8,
               label=f"Unified Any-P VarLoop-2D on B300 (1 Single Checkpoint: {ckpt_tag}, Serving P = 1, 2, 3, 4)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.515, 0.890), ncol=2,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=9.1, columnspacing=1.6, handletextpad=0.6, borderpad=0.55,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_b300_pareto_fig1] Saved {out_png} (unified_prefix={chosen_prefix})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-png", type=Path, default=Path("assets/fig0_b300_pareto_frontier.png"))
    ap.add_argument("--out-pdf", type=Path, default=Path("assets/fig0_b300_pareto_frontier.pdf"))
    ap.add_argument("--runs-dir", type=Path, default=Path("/dev/shm/loop2d/runs"))
    ap.add_argument("--unified-prefix", type=str, default="")
    args = ap.parse_args()
    generate_pareto_fig1(args.out_png, args.out_pdf, args.runs_dir if args.runs_dir.is_dir() else None, args.unified_prefix)


if __name__ == "__main__":
    main()
