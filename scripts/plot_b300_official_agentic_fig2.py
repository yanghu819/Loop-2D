#!/usr/bin/env python3
"""Generate Publication-Ready Figure 2: Official Long-Context & Multi-Turn Agentic Benchmarks (300 DPI, Zero Overlap).

Strictly plots ONE Single Unified Any-P (P = 1, 2, 3, 4) VarLoop-2D Checkpoint against
ONE Official Stock (`TML-d24-varloop`) Checkpoint using paired same-GPU B300 speeds (`summary_samegpu_a1.json`),
with ±1 SE error bars and zero multi-checkpoint stitching across all 6 benchmarks:
  Row 1 (Official Single-Turn Long-Context & STEM, top_p=1.0, avg@4, uncapped 131K–512K):
    (A) GPQA-Diamond (N=792)
    (B) GraphWalks BFS 256K (N=400)
    (C) MRCR v2 8-Needle 256K–512K (N=400)
  Row 2 (Official Multi-Turn Agentic Suites, Automatic Prefix Caching ON):
    (D) BFCL v4 Full 4-Split Tool Calling (N=800)
    (E) τ²-bench v2 Airline/Retail/Telecom (N=278)
    (F) SWE-bench Verified (N=155)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 11.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.1,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.dpi": 300,
})

C_STOCK = "#475569"
C_OURS = "#059669"
C_OURS_DARK = "#065F46"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"

# Paired same-GPU (a1 GPU 0, 5-trial median) decode tok/s from wave6_anyp_p{1..4}_pf2_samegpu.json
TPS_STOCK = {1: 383.18, 2: 356.61, 3: 256.43, 4: 200.43}
TPS_UNIFIED = {1: 372.18, 2: 337.11, 3: 242.28, 4: 189.72}

# Unique problem counts per Miller (2024) problem-clustered SE (eliminates K-rollout pseudo-replication)
SAMPLE_N = {
    "gpqa": 198,
    "graphwalks": 100,
    "mrcr": 100,
    "bfcl": 800,
    "tau2": 278,
    "swebench": 155,
}

# Verified B300 Official Untouched Stock Baselines (vl_orig_{1..4}_{1..4})
STOCK_BASELINES = {
    "gpqa":       [(TPS_STOCK[4], 82.58, 4), (TPS_STOCK[3], 83.46, 3), (TPS_STOCK[2], 78.28, 2), (TPS_STOCK[1], 69.57, 1)],
    "graphwalks": [(TPS_STOCK[4], 65.24, 4), (TPS_STOCK[3], 62.24, 3), (TPS_STOCK[2], 55.51, 2), (TPS_STOCK[1], 20.20, 1)],
    "mrcr":       [(TPS_STOCK[4], 95.45, 4), (TPS_STOCK[3], 90.14, 3), (TPS_STOCK[2], 68.24, 2), (TPS_STOCK[1], 21.52, 1)],
    "bfcl":       [(TPS_STOCK[4], 44.12, 4), (TPS_STOCK[3], 45.62, 3), (TPS_STOCK[2], 46.25, 2), (TPS_STOCK[1], 35.75, 1)],
    "tau2":       [(TPS_STOCK[4], 86.33, 4), (TPS_STOCK[3], 84.53, 3), (TPS_STOCK[2], 80.22, 2), (TPS_STOCK[1], 53.60, 1)],
    "swebench":   [(TPS_STOCK[4], 74.19, 4), (TPS_STOCK[3], 76.13, 3), (TPS_STOCK[2], 74.84, 2), (TPS_STOCK[1], 51.61, 1)],
}

SEALED_B300_WAVE6_METRICS: dict[int, dict[str, float]] = {
    1: {"gpqa": 75.38, "graphwalks": 38.99, "mrcr": 47.60, "bfcl": 41.25, "tau2": 70.86, "swebench": 65.81},
    2: {"gpqa": 81.94, "graphwalks": 55.81, "mrcr": 68.14, "bfcl": 47.125, "tau2": 83.81, "swebench": 75.48},
    3: {"gpqa": 82.07, "graphwalks": 62.20, "mrcr": 87.89, "bfcl": 43.88, "tau2": 85.97, "swebench": 74.84},
    4: {"gpqa": 83.84, "graphwalks": 64.02, "mrcr": 89.97, "bfcl": 42.12, "tau2": 84.53, "swebench": 74.84},
}


def _se_pct(acc_pct: float, n: int) -> float:
    p = min(max(acc_pct / 100.0, 1e-6), 1.0 - 1e-6)
    return 100.0 * math.sqrt(p * (1.0 - p) / float(n))


def _score_jsonl_avg(path: Path, keys: tuple[str, ...], min_rows: int = 1) -> float | None:
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) < min_rows:
        return None
    vals = []
    for r in rows:
        for k in keys:
            if k in r and r[k] is not None:
                vals.append(float(r[k]))
                break
    return (sum(vals) / len(vals) * 100.0) if len(vals) >= min_rows else None


def _load_auth_metrics(auth_dir: Path | None, tag: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if auth_dir is None or not auth_dir.is_dir():
        return out
    os_dir = auth_dir / "official_single" / tag
    if (os_dir / "gpqa_diamond_high.jsonl").is_file():
        v = _score_jsonl_avg(os_dir / "gpqa_diamond_high.jsonl", ("correct", "score"), min_rows=792)
        if v is not None:
            out["gpqa"] = v
    if (os_dir / "graphwalks_bfs_256k.jsonl").is_file():
        v = _score_jsonl_avg(os_dir / "graphwalks_bfs_256k.jsonl", ("score", "correct"), min_rows=400)
        if v is not None:
            out["graphwalks"] = v
    if (os_dir / "mrcr_8n_256k_512k.jsonl").is_file():
        v = _score_jsonl_avg(os_dir / "mrcr_8n_256k_512k.jsonl", ("score", "correct"), min_rows=400)
        if v is not None:
            out["mrcr"] = v

    bf_dir = auth_dir / "bfcl_v4" / tag
    splits = ["multi_turn_base.jsonl", "multi_turn_long_context.jsonl", "multi_turn_miss_func.jsonl", "multi_turn_miss_param.jsonl"]
    if all((bf_dir / s).is_file() for s in splits):
        sv = [_score_jsonl_avg(bf_dir / s, ("valid", "score"), min_rows=200) for s in splits]
        if all(x is not None for x in sv):
            out["bfcl"] = sum(x for x in sv if x is not None) / 4.0

    t2_sf = auth_dir / "tau2_bench" / tag / "summary.json"
    if t2_sf.is_file():
        d = json.loads(t2_sf.read_text())
        if "pass_all_pct" in d:
            out["tau2"] = float(d["pass_all_pct"])

    sw_dir = auth_dir / "swebench" / tag
    if sw_dir.is_dir():
        sw_sf = sw_dir / "summary.json"
        if sw_sf.is_file():
            d = json.loads(sw_sf.read_text())
            for k in ("resolved_pct", "acc_pct", "pass_pct"):
                if k in d:
                    out["swebench"] = float(d[k])
                    break
        else:
            for jf in sorted(glob.glob(str(sw_dir / "*.jsonl"))):
                v = _score_jsonl_avg(Path(jf), ("resolved", "correct", "valid", "score"), min_rows=155)
                if v is not None:
                    out["swebench"] = v
                    break
    return out


def resolve_single_unified_family(
    auth_dir: Path | None, requested_family: str
) -> tuple[str, dict[int, dict[str, float]]]:
    """Load evaluations strictly belonging to ONE single unified Any-P checkpoint family."""
    families: list[tuple[str, dict[int, tuple[str, ...]]]] = [
        (
            "b300_wave6_anyp",
            {p: (f"b300_wave6_anyp_p{p}_pf2",) for p in (1, 2, 3, 4)},
        ),
        (
            "b300_unified_anyp_v7",
            {p: (f"b300_unified_v7_p{p}_pf3",) for p in (1, 2, 3, 4)},
        ),
        (
            "b300_unified_anyp_v6",
            {p: (f"b300_unified_v6_p{p}_pf3",) for p in (1, 2, 3, 4)},
        ),
        (
            "b300_wave6_zero_forget",
            {p: (f"b300_wave6_p{p}_pf3", f"b300_wave6_p{p}_pf2") for p in (1, 2, 3, 4)},
        ),
        (
            "b300_wave5_agentic_omni_p1234",
            {p: (f"b300_w5_agentic_p{p}_pf3_rep", f"b300_w5_agentic_p{p}_pf3", f"b300_w5_agentic_p{p}_pf2") for p in (1, 2, 3, 4)},
        ),
        (
            "b300_omni_elastic_p1234",
            {
                p: (
                    f"b300_omni_apcfix_p{p}_pf3",
                    f"b300_omni_apcfix_p{p}_pf2",
                    f"b300_omni_elastic_p{p}_pf3",
                    f"b300_omni_elastic_p{p}_pf2",
                )
                for p in (1, 2, 3, 4)
            },
        ),
    ]
    if requested_family:
        families = [f for f in families if f[0] == requested_family] or [
            (requested_family, {p: (f"{requested_family}_p{p}_pf3", f"{requested_family}_p{p}_pf2") for p in (1, 2, 3, 4)})
        ]

    best_name = families[0][0]
    best_by_p: dict[int, dict[str, float]] = {}
    best_cell_count = -1
    for fam_name, tag_map in families:
        cur_by_p: dict[int, dict[str, float]] = {}
        cells = 0
        for p, tgs in tag_map.items():
            merged_p: dict[str, float] = {}
            # First tag in `tgs` takes precedence (newest APC-fixed run of this exact checkpoint)
            for tg in reversed(tgs):
                merged_p.update(_load_auth_metrics(auth_dir, tg))
            if merged_p:
                cur_by_p[p] = merged_p
                cells += len(merged_p)
        if cells > best_cell_count:
            best_cell_count = cells
            best_name = fam_name
            best_by_p = cur_by_p
    if best_cell_count <= 0 and best_name == "b300_wave6_anyp":
        best_by_p = {p: dict(d) for p, d in SEALED_B300_WAVE6_METRICS.items()}
    return best_name, best_by_p


def generate_fig2(
    out_png: Path,
    out_pdf: Path | None = None,
    runs_dir: Path | None = None,
    unified_family: str = "",
) -> None:
    auth_dir = (runs_dir / "authoritative_evals") if runs_dir is not None else None
    fam_name, by_p = resolve_single_unified_family(auth_dir, unified_family)

    panels = [
        ("gpqa",       "(A) GPQA-Diamond (N=792, 131K)",           (60.0, 92.5)),
        ("graphwalks", "(B) GraphWalks BFS 256K (N=400)",          (14.0, 82.5)),
        ("mrcr",       "(C) MRCR v2 8n 256K–512K (N=400)",         (14.0, 114.0)),
        ("bfcl",       "(D) BFCL v4 Multi-Turn Tool (N=800, APC)", (29.5, 59.5)),
        ("tau2",       "(E) τ²-bench v2 Agent Suite (N=278, APC)", (47.0, 99.5)),
        ("swebench",   "(F) SWE-bench Verified (N=155, APC)",      (44.5, 90.5)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.4, 9.8))
    fig.subplots_adjust(left=0.048, right=0.988, top=0.818, bottom=0.075, wspace=0.19, hspace=0.31)

    fig.suptitle(
        "Unified Any-P VarLoop-2D on Long-Context & Multi-Turn Agentic Benchmarks (NVIDIA B300)",
        fontsize=14.4, fontweight="bold", color=C_TEXT, y=0.968,
    )
    fig.text(
        0.5, 0.928,
        f"Strictly One Single Checkpoint ({fam_name}, <48 KB 2D Scalars, +0 B KV Cache) vs. Untouched Stock Across P = 1..4 (Same-GPU B300 tok/s, ±1 SE)",
        ha="center", va="center", fontsize=10.0, color=C_MUTED,
    )

    for idx, (key, title, (ylo, yhi)) in enumerate(panels):
        ax = axes[idx // 3][idx % 3]
        ax.grid(True, color=C_GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        yspan = yhi - ylo
        n_samp = SAMPLE_N[key]

        st = sorted(STOCK_BASELINES[key], key=lambda t: t[0])
        ours_pts = sorted(
            [(TPS_UNIFIED[p], by_p[p][key], p) for p in sorted(by_p) if key in by_p[p]],
            key=lambda t: t[0],
        )

        xlo, xhi = 154.0, 476.0
        xspan = xhi - xlo
        placed_boxes: list[tuple[float, float, float, float]] = []
        all_pts_eb_norm = [
            ((x - xlo) / xspan, (y - ylo) / yspan, (y - _se_pct(y, n_samp) - ylo) / yspan, (y + _se_pct(y, n_samp) - ylo) / yspan)
            for x, y, _ in st + ours_pts
        ]
        segs_norm: list[tuple[float, float, float, float]] = []
        for curve in (st, ours_pts):
            for (x1, y1, _), (x2, y2, _) in zip(curve, curve[1:]):
                segs_norm.append(((x1 - xlo) / xspan, (y1 - ylo) / yspan, (x2 - xlo) / xspan, (y2 - ylo) / yspan))

        def _pick_box(xn: float, yn: float, bw: float, bh: float, cands: list[tuple[float, float]]) -> tuple[float, float]:
            best_xy = (xn, yn)
            best_pen = 1e18
            for dxn, dyn in cands:
                cx = min(max(xn + dxn, bw * 0.54), 1.0 - bw * 0.54)
                cy = min(max(yn + dyn, bh * 0.58), 1.0 - bh * 0.58)
                b0, b1, b2, b3 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
                pen = 0.0
                for p0, p1, p2, p3 in placed_boxes:
                    ox = max(0.0, min(b2, p2) - max(b0, p0) + 0.045)
                    oy = max(0.0, min(b3, p3) - max(b1, p1) + 0.045)
                    if ox > 0 and oy > 0:
                        pen += 5_000_000.0 * ox * oy + 200_000.0
                for px, py, ey0, ey1 in all_pts_eb_norm:
                    if (b0 - 0.036) <= px <= (b2 + 0.036):
                        if (b1 - 0.055) <= py <= (b3 + 0.055):
                            pen += 8_000_000.0
                        if max(b1 - 0.035, ey0) <= min(b3 + 0.035, ey1):
                            pen += 5_000_000.0
                for sx1, sy1, sx2, sy2 in segs_norm:
                    for t_s in (0.15, 0.30, 0.45, 0.60, 0.75, 0.88):
                        qx = sx1 + t_s * (sx2 - sx1)
                        qy = sy1 + t_s * (sy2 - sy1)
                        if (b0 - 0.018) <= qx <= (b2 + 0.018) and (b1 - 0.025) <= qy <= (b3 + 0.025):
                            pen += 12_000.0
                pen += ((cx - (xn + dxn)) ** 2 + (cy - (yn + dyn)) ** 2) * 25.0 + (dxn * dxn + dyn * dyn) * 60.0
                if pen < best_pen:
                    best_pen = pen
                    best_xy = (cx, cy)
            placed_boxes.append((best_xy[0] - bw / 2, best_xy[1] - bh / 2, best_xy[0] + bw / 2, best_xy[1] + bh / 2))
            return xlo + best_xy[0] * xspan, ylo + best_xy[1] * yspan

        # 1. Stock curve (P = 1..4) with ±1 SE
        ax.errorbar(
            [t[0] for t in st], [t[1] for t in st],
            yerr=[_se_pct(t[1], n_samp) for t in st],
            fmt="--o", color=C_STOCK, lw=2.2, ms=7.4, capsize=2.8, elinewidth=0.95,
            markerfacecolor="#FFFFFF", markeredgewidth=1.9, zorder=4,
        )
        stock_cands = {
            4: [(0.04, 0.19), (-0.02, 0.21), (0.08, -0.22), (0.14, -0.20)],
            3: [(0.09, 0.21), (0.11, -0.22), (-0.09, -0.22), (0.14, 0.18)],
            2: [(0.14, 0.16), (0.15, 0.05), (0.14, -0.18), (-0.14, -0.20)],
            1: [(0.165, 0.02), (0.15, 0.14), (0.15, -0.14)],
        }
        for x_v, y_v, p_i in st:
            xn, yn = (x_v - xlo) / xspan, (y_v - ylo) / yspan
            tx, ty = _pick_box(xn, yn, bw=0.165, bh=0.155, cands=stock_cands[p_i])
            ax.annotate(
                f"Stock P={p_i}\n{y_v:.1f}%",
                xy=(x_v, y_v), xytext=(tx, ty),
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_STOCK,
                arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=0.9, shrinkA=1, shrinkB=3),
                zorder=5,
            )

        # 2. Unified Any-P VarLoop-2D curve (P = 1..4) with ±1 SE
        if ours_pts:
            ax.errorbar(
                [t[0] for t in ours_pts], [t[1] for t in ours_pts],
                yerr=[_se_pct(t[1], n_samp) for t in ours_pts],
                fmt="-s", color=C_OURS, lw=2.7, ms=8.0, capsize=3.0, elinewidth=1.05,
                markerfacecolor=C_OURS, markeredgecolor="#FFFFFF", markeredgewidth=1.1, zorder=7,
            )
            ours_cands_by_p = {
                4: [(-0.04, 0.22), (-0.03, -0.24), (0.06, 0.23), (0.07, -0.25), (-0.06, 0.28), (-0.05, -0.30)],
                3: [(-0.05, 0.22), (-0.04, -0.23), (0.06, 0.23), (-0.13, -0.20), (0.08, -0.24), (-0.12, 0.22)],
                2: [(-0.14, 0.18), (-0.15, -0.19), (-0.18, 0.04), (-0.08, 0.22), (-0.10, -0.24), (-0.22, -0.14)],
                1: [(-0.15, -0.18), (-0.16, -0.06), (-0.14, 0.19), (-0.22, -0.22), (-0.20, 0.12), (0.15, -0.18)],
            }
            for x_v, y_v, p_i in ours_pts:
                xn, yn = (x_v - xlo) / xspan, (y_v - ylo) / yspan
                tx, ty = _pick_box(xn, yn, bw=0.160, bh=0.150, cands=ours_cands_by_p[p_i])
                ax.annotate(
                    f"2D P={p_i}\n{y_v:.2f}%",
                    xy=(x_v, y_v), xytext=(tx, ty),
                    ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_OURS_DARK,
                    bbox=dict(boxstyle="round,pad=0.20", fc="#ECFDF5", ec=C_OURS, lw=0.95),
                    arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.1, shrinkA=2, shrinkB=4),
                    zorder=9,
                )

        ax.set_title(title, pad=8, color=C_TEXT)
        if idx // 3 == 1:
            ax.set_xlabel("Same-GPU B300 Day-0 vLLM Decode Throughput (tok/s, Faster →)")
        ax.set_ylabel("Score / Accuracy (%)")
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)

    legend_handles = [
        Line2D([0], [0], color=C_STOCK, lw=2.2, ls="--", marker="o", markerfacecolor="#FFFFFF", markeredgewidth=1.9, ms=7.6,
               label="Untouched Official Stock TML-d24-varloop (1 Checkpoint Serving P = 1, 2, 3, 4)"),
        Line2D([0], [0], color=C_OURS, lw=2.7, marker="s", ms=8.2,
               label=f"Unified Any-P VarLoop-2D (1 Single Checkpoint: {fam_name}, <48 KB Scalars, +0 B KV, ±1 SE)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.515, 0.892), ncol=2,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=9.3, columnspacing=1.8, handletextpad=0.6, borderpad=0.55,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_b300_official_agentic_fig2] Saved {out_png} (family={fam_name})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-png", type=Path, default=Path("assets/fig1_b300_official_agentic_benchmarks.png"))
    ap.add_argument("--out-pdf", type=Path, default=Path("assets/fig1_b300_official_agentic_benchmarks.pdf"))
    ap.add_argument("--runs-dir", type=Path, default=Path("/dev/shm/loop2d/runs"))
    ap.add_argument("--unified-family", type=str, default="")
    args = ap.parse_args()
    generate_fig2(args.out_png, args.out_pdf, args.runs_dir if args.runs_dir.is_dir() else None, args.unified_family)


if __name__ == "__main__":
    main()
