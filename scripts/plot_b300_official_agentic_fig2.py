#!/usr/bin/env python3
"""Generate Publication-Ready Figure 2: Official Inkling & Multi-Turn Agentic Benchmarks (300 DPI, Zero Overlap).

Plots Single-Stream B300 Decode Throughput (tok/s) vs. Audited Benchmark Accuracy across all 6 suites:
  Row 1 (Official Single-Turn Long-Context & STEM, top_p=1.0, avg@4, uncapped 131K–196K):
    (A) GPQA-Diamond (N=198 x 4)
    (B) GraphWalks BFS 256K (N=100 x 4)
    (C) MRCR v2 8-Needle 256K-512K (N=100 x 4)
  Row 2 (Official Multi-Turn Agentic Suites, Automatic Prefix Caching ON):
    (D) BFCL v4 Full 4-Split Tool Calling (N=800)
    (E) tau2-bench v2 Airline/Retail/Telecom (N=278)
    (F) SWE-bench Verified Agentic Coding (N=155)
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 11.2,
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
C_LB = "#D97706"
C_OURS = "#059669"
C_OURS_DARK = "#065F46"
C_CART = "#2563EB"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_MUTED = "#475569"

# Thermally isolated single-B300 decode tok/s (from summary_b300_isolated.json)
TPS_STOCK = {1: 358.45, 2: 346.11, 3: 256.37, 4: 199.72}
TPS_OURS = {1: 371.91, 2: 330.70, 3: 240.11}

# Audited B300 Official Stock Baselines (1p, 2p, 3p, 4p)
STOCK_BASELINES = {
    "gpqa":       [(199.72, 82.58, 4), (256.37, 83.46, 3), (346.11, 78.28, 2), (358.45, 69.57, 1)],
    "graphwalks": [(199.72, 65.24, 4), (256.37, 62.24, 3), (346.11, 55.51, 2), (358.45, 20.20, 1)],
    "mrcr":       [(199.72, 95.45, 4), (256.37, 90.14, 3), (346.11, 68.24, 2), (358.45, 21.52, 1)],
    "bfcl":       [(199.72, 44.12, 4), (256.37, 45.62, 3), (346.11, 46.25, 2), (358.45, 35.75, 1)],
    "tau2":       [(199.72, 86.33, 4), (256.37, 84.53, 3), (346.11, 80.22, 2), (358.45, 53.60, 1)],
    "swebench":   [(199.72, 74.19, 4), (256.37, 76.13, 3), (346.11, 74.84, 2), (358.45, 51.61, 1)],
}

# Prior LoopBridge Reference (m/n: requires 3-4 prefill passes + +33%..+100% KV cache)
LB_REF = {
    "gpqa":       [(256.37, 82.80, "LB 4/3"), (346.11, 79.80, "LB 4/2"), (358.45, 73.10, "LB 3/1")],
    "graphwalks": [(256.37, 62.44, "LB 4/3"), (346.11, 60.69, "LB 4/2"), (358.45, 42.84, "LB 3/1")],
    "mrcr":       [(256.37, 84.56, "LB 4/3"), (346.11, 76.94, "LB 4/2"), (358.45, 33.40, "LB 3/1")],
    "bfcl":       [(256.37, 45.38, "LB 4/3"), (346.11, 48.00, "LB 4/2"), (358.45, 41.62, "LB 3/1")],
    "tau2":       [(256.37, 84.53, "LB 4/3"), (346.11, 84.53, "LB 4/2"), (358.45, 67.63, "LB 3/1")],
    "swebench":   [(256.37, 75.48, "LB 4/3"), (346.11, 69.68, "LB 4/2"), (358.45, 59.35, "LB 3/1")],
}


def _score_jsonl_avg(path: Path, keys: tuple[str, ...]) -> float | None:
    if not path.is_file():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return None
    vals = []
    for r in rows:
        for k in keys:
            if k in r and r[k] is not None:
                vals.append(float(r[k]))
                break
    return (sum(vals) / len(vals) * 100.0) if vals else None


def _load_auth_metrics(auth_dir: Path | None, tag: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if auth_dir is None or not auth_dir.is_dir():
        return out
    os_dir = auth_dir / "official_single" / tag
    if (os_dir / "gpqa_diamond_high.jsonl").is_file():
        v = _score_jsonl_avg(os_dir / "gpqa_diamond_high.jsonl", ("correct", "score"))
        if v is not None:
            out["gpqa"] = v
    if (os_dir / "graphwalks_bfs_256k.jsonl").is_file():
        v = _score_jsonl_avg(os_dir / "graphwalks_bfs_256k.jsonl", ("score", "correct"))
        if v is not None:
            out["graphwalks"] = v
    if (os_dir / "mrcr_8n_256k_512k.jsonl").is_file():
        v = _score_jsonl_avg(os_dir / "mrcr_8n_256k_512k.jsonl", ("score", "correct"))
        if v is not None:
            out["mrcr"] = v

    bf_dir = auth_dir / "bfcl_v4" / tag
    splits = ["multi_turn_base.jsonl", "multi_turn_long_context.jsonl", "multi_turn_miss_func.jsonl", "multi_turn_miss_param.jsonl"]
    if all((bf_dir / s).is_file() for s in splits):
        sv = [_score_jsonl_avg(bf_dir / s, ("valid", "score")) for s in splits]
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
                v = _score_jsonl_avg(Path(jf), ("resolved", "correct", "valid", "score"))
                if v is not None:
                    out["swebench"] = v
                    break
    return out


def generate_fig2(out_png: Path, out_pdf: Path | None = None, runs_dir: Path | None = None) -> None:
    auth_dir = (runs_dir / "authoritative_evals") if runs_dir is not None else None

    arms = [
        ("b300_max_p3_grid_kl",          "Loop-2D P=3 Grid",    TPS_OURS[3], C_OURS, "*"),
        ("b300_max_p2_grid_kl",          "Loop-2D P=2 Grid",    TPS_OURS[2], C_OURS, "*"),
        ("b300_v8_p2_96b_kl_lossless",   "Loop-2D P=2 (96B KL)", TPS_OURS[2], C_OURS, "*"),
        ("b300_cart_p2_96b_apcfix",      "Cartridge P=2 (96B)", TPS_OURS[2], C_CART, "D"),
        ("b300_cart_p2_96b_exact",       "Cartridge P=2 (96B)", TPS_OURS[2], C_CART, "D"),
        ("b300_max_p1_2d_kl",            "Loop-2D P=1 (2D)",    TPS_OURS[1], C_OURS, "*"),
    ]
    loaded_arms: list[tuple[str, str, float, str, str, dict[str, float]]] = []
    for tag, lbl, tps, col, mk in arms:
        m = _load_auth_metrics(auth_dir, tag)
        if m:
            loaded_arms.append((tag, lbl, tps, col, mk, m))

    panels = [
        ("gpqa",       "(A) GPQA-Diamond (avg@4, 131K)",           (58.0, 91.0)),
        ("graphwalks", "(B) GraphWalks BFS 256K (avg@4)",          (15.0, 74.0)),
        ("mrcr",       "(C) MRCR v2 8n 256K–512K (avg@4)",         (15.0, 104.0)),
        ("bfcl",       "(D) BFCL v4 Multi-Turn Tool (N=800, APC)", (30.0, 54.0)),
        ("tau2",       "(E) τ²-bench v2 Agent Suite (N=278, APC)", (48.0, 94.0)),
        ("swebench",   "(F) SWE-bench Verified (N=155, APC)",      (46.0, 84.0)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.4, 9.8))
    fig.subplots_adjust(left=0.048, right=0.988, top=0.815, bottom=0.075, wspace=0.19, hspace=0.31)

    fig.suptitle(
        "Loop-2D on Official Thinking Machines Long-Context & Multi-Turn Agentic Benchmarks (NVIDIA B300)",
        fontsize=14.4, fontweight="bold", color=C_TEXT, y=0.968,
    )
    fig.text(
        0.5, 0.928,
        "Single-Pass Prefill (PF = 1) + Zero Extra KV Cache (+0 B) + Exact APC Carry Persistence vs. Stock VarLoop & LoopBridge",
        ha="center", va="center", fontsize=10.2, color=C_MUTED,
    )

    for idx, (key, title, (ylo, yhi)) in enumerate(panels):
        ax = axes[idx // 3][idx % 3]
        ax.grid(True, color=C_GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        yspan = yhi - ylo

        # 1. Stock curve
        st = sorted(STOCK_BASELINES[key], key=lambda t: t[0])
        ax.plot(
            [t[0] for t in st], [t[1] for t in st],
            linestyle="--", marker="o", color=C_STOCK, lw=2.2, ms=7.6,
            markerfacecolor="#FFFFFF", markeredgewidth=1.9, zorder=4,
        )
        for x_v, y_v, p_i in st:
            dx = -16.0 if p_i == 2 else (14.0 if p_i == 1 else 0.0)
            dy = -0.095 * yspan if p_i in (2, 3) else (0.075 * yspan if p_i == 4 else -0.085 * yspan)
            ax.annotate(
                f"P={p_i}\n{y_v:.1f}%",
                xy=(x_v, y_v), xytext=(x_v + dx, y_v + dy),
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_STOCK,
                arrowprops=dict(arrowstyle="->", color=C_STOCK, lw=0.9, shrinkA=1, shrinkB=3),
                zorder=5,
            )

        # 2. LoopBridge reference markers
        lb = LB_REF[key]
        ax.scatter(
            [t[0] for t in lb], [t[1] for t in lb],
            marker="^", s=54, color=C_LB, edgecolor="#FFFFFF", lw=0.9, alpha=0.88, zorder=5,
        )

        # 3. Loop-2D (Ours) live points
        ours_pts = [(tps, m[key], lbl, col, mk) for _, lbl, tps, col, mk, m in loaded_arms if key in m]
        if ours_pts:
            ours_pts.sort(key=lambda t: t[0])
            kl_only = [t for t in ours_pts if t[4] == "*"]
            if len(kl_only) >= 2:
                ax.plot([t[0] for t in kl_only], [t[1] for t in kl_only], color=C_OURS, lw=2.5, zorder=7)
            for k_i, (x_v, y_v, lbl, col, mk) in enumerate(ours_pts):
                sz = 135 if mk == "*" else 68
                ax.scatter([x_v], [y_v], marker=mk, s=sz, color=col, edgecolor="#FFFFFF", lw=1.0, zorder=8)
                tx = x_v - 34.0 if x_v > 310 else x_v + 34.0
                ty = min(yhi - 0.07 * yspan, y_v + (0.11 + 0.09 * (k_i % 2)) * yspan)
                ax.annotate(
                    f"{lbl}\n{y_v:.2f}%",
                    xy=(x_v, y_v), xytext=(tx, ty),
                    ha="center", va="center", fontsize=8.0, fontweight="bold",
                    color=C_OURS_DARK if col == C_OURS else "#1E40AF",
                    bbox=dict(boxstyle="round,pad=0.20", fc="#ECFDF5" if col == C_OURS else "#EFF6FF", ec=col, lw=0.95),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.1, shrinkA=2, shrinkB=4),
                    zorder=9,
                )

        ax.set_title(title, pad=8, color=C_TEXT)
        if idx // 3 == 1:
            ax.set_xlabel("Single-B300 Day-0 vLLM Decode Throughput (tok/s, Faster →)")
        ax.set_ylabel("Score / Accuracy (%)")
        ax.set_xlim(178.0, 396.0)
        ax.set_ylim(ylo, yhi)

    legend_handles = [
        Line2D([0], [0], color=C_STOCK, lw=2.2, ls="--", marker="o", markerfacecolor="#FFFFFF", markeredgewidth=1.9, ms=7.8,
               label="Official Untouched Stock TML-d24-varloop (P = 1, 2, 3, 4 on B300)"),
        Line2D([0], [0], color="none", marker="^", markerfacecolor=C_LB, markeredgecolor="#FFFFFF", ms=8.5,
               label="Prior LoopBridge Reference (3–4 Prefill Passes, +33%..+100% Extra KV Cache)"),
        Line2D([0], [0], color="none", marker="D", markerfacecolor=C_CART, markeredgecolor="#FFFFFF", ms=7.8,
               label="Loop-2D Zero-Drift Cartridge (96 B Scalars, PF = 1, +0 B Extra KV Cache)"),
        Line2D([0], [0], color=C_OURS, lw=2.5, marker="*", ms=11.0,
               label="Loop-2D Flagship 16K Blend + HidDistill Champions (PF = 1, +0 B Extra KV Cache)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center", bbox_to_anchor=(0.518, 0.895), ncol=2,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        fontsize=9.3, columnspacing=1.8, handletextpad=0.6, borderpad=0.6,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if out_pdf is not None:
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_b300_official_agentic_fig2] Saved {out_png}" + (f" and {out_pdf}" if out_pdf else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-png", type=Path, default=Path("assets/fig1_b300_official_agentic_benchmarks.png"))
    ap.add_argument("--out-pdf", type=Path, default=Path("assets/fig1_b300_official_agentic_benchmarks.pdf"))
    ap.add_argument("--runs-dir", type=Path, default=None)
    args = ap.parse_args()
    generate_fig2(args.out_png, args.out_pdf, args.runs_dir)


if __name__ == "__main__":
    main()
