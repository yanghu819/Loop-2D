# Loop-2D (`2D-AttnRes`)

**Unifying vertical depth routing and zero-KV horizontal recurrence in one shared Attention Residual pool + a 1-line contractive forgetting gate $\lambda$ at the $3L/4$ boundary.**

> **TL;DR** — Standard Transformers only pass information *horizontally* at the same depth (via KV attention) or *vertically* inside one token (via depth/looping). **`2D-AttnRes`** feeds the previous token's deep hidden state $H_{t-1}$ (captured at $3L/4$ through a 1-line contractive gate $\lambda$) directly into the **same RMSNorm-key softmax residual pool** used across depth — with **`+0 B` KV cache**, **zero extra projection matrices in static-gate modes (`9.4–28.4 KB`)**, **100% standard `AdamW`**, and **exact `0.00e+00` step-0 bit-identity**.

<p align="center">
  <img src="assets/fig0_hero_accuracy_vs_tps.png" width="99%" alt="Loop-2D Accuracy vs Real Decode Speed (TPS) Pareto Frontier on 26.4B Inkling VarLoop" />
  <br>
  <em>Zero-overhead Day-0 <code>vLLM</code> configurations (<code>has_ws=False</code>, <code>B = 1</code> on NVIDIA H200, <code>55M SFT</code>): <code>P = 1</code> uses <code>Pure 1×D</code> (<code>352.8 tok/s</code>), <code>P = 2</code> uses <code>Pure 1×D + Lerp</code> (<code>222.1 tok/s</code>), and <code>P = 3</code> uses <code>2D-Grid</code> (<code>161.9 tok/s</code>). See Section 5 for the full <code>Pure 1×D</code> vs. <code>3×D</code> speed–accuracy table.</em>
</p>

<p align="center">
  <img src="assets/fig1_2d_attnres_architecture.png" width="98%" alt="2D-AttnRes Architecture Comparison" />
</p>

---

## Key Highlights (All Numbers Disk-Verified)

| Scale & Backbone | Added Params | Extra KV Cache | Optimizer | Headline Verified Result |
| :--- | :---: | :---: | :---: | :--- |
| **26.4B Looped MoE** (`TML-d24`, $P=1$) | **2,448 scalars** (`9.8 KB` fp32, `0.000009%`) | **`+0 B`** (`1.0×`) | Standard `AdamW` | **AIME 24/25/26: `69.44% → 78.33%` (`+8.89%` over Matched Std SFT at 26M tok); `80.28%` (`+13.47%` vs Stock, `4,043` fewer CoT tokens) at 55M tok** |
| **26.4B Looped MoE** (`TML-d24`, $P=1$, **Zero-Shot OOD Science**) | **2,448 scalars** (`9.8 KB` fp32) | **`+0 B`** (`1.0×`) | Standard `AdamW` | **GPQA-Diamond (`792/792`): `52.78% → 66.92%` (`+14.14%` vs Stock, `+9.60%` vs Matched Std, `1,558` fewer tokens)** with **zero science training data** |
| **26.4B Looped MoE** (`TML-d24`, $P=2$) | **2,520 scalars** (`10.1 KB` fp32) | **`+0 B`** (`1.5×`) | Standard `AdamW` | **AIME `86.11%` / Pooled `90.29%`** — **matches `Stock P=3 (85.97% / 90.29%)`** at **`-25%` KV & `-33%` Core FLOPs** |
| **26.4B Looped MoE** (`TML-d24`, $P=3$ `2D-Grid`) | **7,104 scalars** (`28.4 KB` fp32) | **`+0 B`** (`2.0×`) | Standard `AdamW` / `GRPO` | **AIME `87.50%` (`55M SFT`) & `87.78%` / Pooled `91.44%` (`Zero-SFT GRPO`, `+1.25%` vs `Stock + GRPO`), GPQA `76.26%`** at **`96.9%` Day-0 `vLLM` `B=1` speed (`161.9 tok/s`)** |
| **Dense 4B** (`Qwen3-4B-Base`, `0.50B` tokens) | **189,956 params** (`0.0047%`) | **`+0 B`** (`1.0×`) | Standard `AdamW` | **Held-out Val NLL `-8.10 mnat` vs Std (`1.65×` Original TR's `-4.91 mnat`)**, dead-flat `K4→K8: +0.076 mnat` |

---

## Method: One Shared 2D Pool + 1-Line Contractive Gate $\lambda$

Everything in **`2D-AttnRes`** reduces to **two equations** and **exact sub-readout Jacobi parallel training**:

1. **Unified 2D-AttnRes Read (every sublayer $\ell$):**
   Token $t$'s sublayer attends with one shared RMSNorm-key softmax over its vertical depth blocks **and** the previous token's deep carry $H_{t-1}$, gated by a zero-initialized scalar $g_h$:

   $$\mathcal{P}_{\ell}(t) = \big[\,\text{VerticalBlocks}_{\le \ell}(t)\;\cup\;\{H_{t-1}\}\,\big], \qquad \text{AttnRes}_{2\text{D}}\big(q_\ell,\, \mathcal{P}_{\ell}(t),\, g_{h,\ell}\big)$$

   - **Exact `0.00e+00` bit-identity at step 0** when $g_h = 0$, with full $O(1)$ non-vanishing gradients from the very first backward pass.
   - **Mean-centered vertical log-partition** (`center_ref=True`: referencing $z_H$ against $\text{LSE}_v - \log S$) prevents deep vertical blocks from exponentially starving horizontal gate gradients.

2. **1-Line Contractive Write strictly at $L_{\text{out}} = \lfloor 3L/4 \rfloor$:**

   $$H_t = \mathrm{RMSNorm}\!\Big(\sigma(\theta_\lambda) \odot H_{t-1} + \mathrm{RMSNorm}\big(u_{3L/4}(t)\big)\Big)$$

   - **Constant $O(1)$ per-sequence carry (`+0 B` per-token KV cache):** Dense Transformers carry strictly one $D$-vector $H_{t-1}$ across token step $t-1 \to t$. On Looped MoE (`TML-d24`), which already contains a pretrained vertical `MessageGate` inside its Core, Pass 0 additionally feeds token $t-1$'s Core block summary `ws_state` (`2×D`, total `3×D` constant per-sequence state, still strictly `+0 B` KV cache per token) alongside $H_{t-1}$ through the zero-initialized gate `g_h_msg0`. The `--carry-cut` causal diagnostic zeroes the entire cross-token wire (`H_{t-1}` and `ws_state`).
   - **Multi-timescale contraction:** $\sigma(\theta_\lambda) \in (0, 1)^D$ (initialized uniformly across $[0.25, 0.95]$) enforces bounded spectral radius, eliminating train–test fixed-point drift across unbounded autoregressive rollouts ($K=4 \to K=8 \to K=\infty$).
   - **Exact sub-readout Jacobi acceleration:** Because layers $> 3L/4$ perform pure vocabulary readout and never write to the carry, passes $1 \dots K{-}1$ of parallel Jacobi training stop strictly at $3L/4$ — skipping the top $L/4$ layers and vocabulary LM head with **zero approximation error**.

3. **Deployment Variants on Looped MoE (`+0 B` Extra KV Cache Across All Modes):**
   - **`3×D` (`--mode attnres_2d`, `has_ws=True`, `2,448–2,520` scalars = `9.8–10.1 KB`):** Feeds $[H_{t-1},\, \text{ws\_state}]$ into Pass-0 `MessageGate` for maximum `P=1` single-pass accuracy (`80.28%` AIME, `272.6 tok/s`).
   - **`Pure 1×D` (`--mode attnres_2d_pure`, `has_ws=False`, `2,352–2,496` scalars = `9.4–10.0 KB`) & `Pure 1×D + Lerp` (`--mode attnres_2d_pure_lerp`, `16×D` head-gate `w_beta`, `36,928–37,000` params = `147.7–148.0 KB`):** Drops Pass-0 `MessageGate` (`1×D` $H_{t-1}$ carry only) so Official Day-0 `vLLM` retains **`94.8%–97.1%`** of untouched Stock decode speed (`352.8` / `222.6` / `162.1 tok/s`).
   - **`2D-Grid` (`--mode attnres_2d_grid`, `has_ws=False`, `7,104` scalars = `28.4 KB` at `P=3`):** Maintains one pass-aligned contractive carry track $H_t^{(p)}$ per vertical Core pass $p \in \{1 \dots P\}$ inside the same unused `layers[0..5].conv_state` padding (`+0 B` KV, `96.9%` Stock TPS).

### Core PyTorch Recipe (See [`loop2d/pool.py`](loop2d/pool.py))

```python
# 1. Unified 2D-AttnRes Read (inside each sublayer, zero-init g_h -> exact 0.0 step-0 identity)
h_in = attnres_2d_pool(q, vertical_blocks, h_carry=H_prev, gamma_h=g_h, center_ref=True)

# 2. 1-Line Contractive Write strictly at layer 3L/4 (+0 B KV, zero extra matrices, pure AdamW)
H_next = rmsnorm_unweighted(torch.sigmoid(theta_lambda) * H_prev + rmsnorm_unweighted(u_3l4))
```

### Why `2D-AttnRes` vs. Original TR & 1D Vertical Loops

| Property | 1D Vertical Loop (`TML-d24 P=2/3`) | Original TR (Cai et al., 2026) | **`2D-AttnRes` (Ours)** |
| :--- | :---: | :---: | :---: |
| **Cross-token deep-to-shallow carry** | No (resets each token) | Yes (dual `a/b` streams) | **Yes (unified 2D softmax pool)** |
| **Extra KV cache cost** | `+50%` to `+100%` (`1.5×–2.0×`) | `+0 B` (`1.0×`) | **`+0 B` (`1.0×`)** |
| **Separate dual residual stream (`r_a/r_b/s_b/dB`)** | No | Yes (all $2L$ sublayers) | **No (eliminated — one shared pool)** |
| **Write boundary ($L_{\text{out}}$)** | N/A | $L$ (vocabulary readout interference) | **$3L/4$ (clean reasoning-to-readout split)** |
| **Jacobi passes $1 \dots K{-}1$ compute** | N/A | `100%` of layers | **`75%` of layers (exact — zero error)** |
| **Contractive multi-timescale forgetting ($\lambda$)** | No | No ($\lambda = 1$) | **Yes ($\sigma(\theta_\lambda) \in (0, 1)^D$)** |
| **Dense 4B gain over Std (`0.50B` val NLL)** | N/A | `-4.91 mnat` | **`-8.10 mnat` (`1.65×` Original TR)** |

---

## Experimental Results

### 1. 26.4B Looped MoE (`TML-d24-varloop`): KV/Compute Pareto & Zero-Shot OOD Science

All evaluations use exact autoregressive decoding (`n=8` samples/problem on competition math = `1,040` rollouts; `n=2` on MATH-500 = `1,000` rollouts; `n=4` on GPQA-Diamond = `792` rollouts) at `32,768` max tokens for math and `16,384` max tokens for GPQA-Diamond (`T=1.0, top_p=0.95, pp=0.0`). Two math SFT splits are evaluated: **`26M SFT`** (`26M` reasoning tokens, with matched `Std SFT` control) and **`55M SFT`** (`55M` expanded reasoning tokens).

<p align="center">
  <img src="assets/fig2_moe_pareto_and_ood.png" width="98%" alt="26.4B MoE KV Pareto and Zero-Shot OOD GPQA-Diamond" />
</p>

| Model Configuration (`TML-d24`, 26.4B MoE) | Added Params | KV Cache | AIME 24 | AIME 25 | AIME 26 | **AIME Mean** | AMC 23 | **Comp Pooled** | MATH-500 | **GPQA-Diamond** *(Zero-Shot OOD)* | Mean AIME Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock P=1` | `0` | `1.0×` | 73.75 | 62.08 | 64.58 | **66.81%** | 93.44 | **75.00%** | 96.30 | **52.78%** *(9,145t)* | 16,565 |
| `Matched Std SFT (P=1, 26M SFT)` | `0` | `1.0×` | 75.83 | 63.75 | 68.75 | **69.44%** | 95.94 | **77.60%** | 96.60 | **57.32%** *(8,234t)* | 14,802 |
| **`P=1 + 2D-AttnRes` (`26M SFT`)** | **`2,448` (`9.8 KB`)** | **`1.0×`** | **84.58** | **76.67** | **73.75** | **78.33%** | **98.44** | **84.52%** | **97.70** | **66.92%** *(7,587t)* | **13,385** |
| **`P=1 + 2D-AttnRes` (`55M SFT`)** | **`2,448` (`9.8 KB`)** | **`1.0×`** | **85.00** | **79.17** | **76.67** | **80.28%** | **98.44** | **85.87%** | **98.50** | — | **12,522** |
| `Stock P=2` | `0` | `1.5×` | 90.83 | 81.67 | 80.83 | **84.44%** | 99.38 | **89.04%** | 98.30 | 70.96% *(6,794t)* | 12,038 |
| `Matched Std SFT (P=2, 26M SFT)` | `0` | `1.5×` | 91.67 | 80.83 | 83.75 | **85.42%** | 100.00 | **89.90%** | — | — | 11,660 |
| **`P=2 + 2D-AttnRes` (`26M SFT`)** | **`2,520` (`10.1 KB`)** | **`1.5×`** | **88.75** | **85.83** | **83.75** | **86.11%** | **99.69** | **90.29%** | **98.90** | **72.60%** *(6,760t)* | **11,494** |
| `Stock P=3` | `0` | `2.0×` | 92.92 | 83.75 | 81.25 | **85.97%** | 100.00 | **90.29%** | 98.30 | 75.38% *(6,306t)* | 11,291 |
| **`P=3 + Pure 1×D Warmstart` (`55M SFT`)** | **`2,496` (`10.0 KB`)** | **`2.0×`** | **90.00** | **85.00** | **86.25** | **87.08%** | **99.69** | **90.96%** | — | **75.51%** *(6,021t)* | **10,953** |
| **`P=3 + 2D-Grid` (`55M SFT`)** | **`7,104` (`28.4 KB`)** | **`2.0×`** | **92.92** | **84.58** | **85.00** | **87.50%** | **99.69** | **91.25%** | — | **76.26%** *(6,153t)* | **10,831** |

*All competition math (`1,040/1,040`), `MATH-500` (`1,000/1,000`), and `GPQA-Diamond` (`792/792`) evaluations above are 100% sealed across all 8 evaluation shards.*

- **Zero-shot PhD Science generalization (GPQA-Diamond):** Trained **strictly on math trajectories** (`26M SFT`) with zero science data, `P=1 + 2D-AttnRes` improves **`+14.14%` over Stock `P=1`** and **`+9.60%` over Matched Std SFT** while generating **`1,558` fewer CoT tokens** (`9,145 → 7,587`).
- **Pareto dominance at `P=2`:** Adding `10.1 KB` (`2,520` scalars) lets `P=2 + 2D-AttnRes` **surpass `Stock P=3` on AIME (`86.11%` vs `85.97%`)** and **match `Stock P=3` on Pooled Competition (`90.29%` vs `90.29%`)** at **`-25%` KV cache and `-33%` Core FLOPs**.

---

### 2. Causal Wire-Cut Proof (`--carry-cut`: $H_t \leftarrow 0$ on Identical Weights)

Is the gain coming from SFT data exposure or genuinely from the cross-token `2D-AttnRes` latent wire? Evaluating the **exact same trained `P=1 + 2D-AttnRes (26M SFT)` checkpoint** with `--carry-cut` (zeroing the cross-token carry) isolates the causal effect directly:

<p align="center">
  <img src="assets/fig3_causal_wire_cut.png" width="96%" alt="Causal Wire-Cut Proof" />
</p>

| Exact Same `P=1 + 2D-AttnRes (26M SFT)` Weights | AIME 24 | AIME 25 | AIME 26 | **AIME Mean** | AMC 23 | **Comp Pooled** | **GPQA-Diamond** *(Zero-Shot OOD)* | Mean AIME / GPQA Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2D-AttnRes` ON** (carry active) | 84.58% | 76.67% | 73.75% | **78.33%** | 98.44% | **84.52%** | **66.92%** | `13,385` / `7,587 tok` |
| **Wire-Cut OFF** (`--carry-cut`, carry ← 0) | 73.75% | 62.50% | 61.25% | **65.83%** | 91.56% | **73.75%** | **52.65%** | `16,664` / `9,154 tok` |
| **Causal Effect of Cutting Carry** | **−10.83%** | **−14.17%** | **−12.50%** | **−12.50%** | **−6.88%** | **−10.77%** | **−14.27%** *(z = −7.96)* | **`+3,279` / `+1,567 tok`** |

Severing the `9.8 KB` cross-token carry collapses both competition math (`84.52% → 73.75%`) and zero-shot PhD science (`66.92% → 52.65%`, reverting identically to `Stock P=1` at `52.78%` and `9,145 tok`) while forcing **`+3,279` / `+1,567` additional CoT tokens** trying to re-externalize reasoning into text. The same causal drop holds on the zero-overhead Day-0 `vLLM` hero checkpoint (`Pure 1×D P=1`, `55M SFT`, `has_ws=False`, `+9.4 KB`): `--carry-cut` drops `AIME 24/25/26` from **`75.69% → 64.31%` (`−11.38%`)** and inflates reasoning chains by **`+2,494` tokens** (`13,675 → 16,169 tok`).

---

### 3. Dense `Qwen3-4B-Base` (`0.50B` Tokens): `1.65×` Original TR & Dead-Flat $K=4\to 8$ Stability

On a standard non-looped 36-layer dense Transformer (`Qwen3-4B-Base`, `1.65M` held-out assistant validation tokens, `0.50B` training tokens), `2D-AttnRes` adds `189,956` parameters (`0.0047%` of 4.02B, `+0 B` KV, pure `AdamW`):

<p align="center">
  <img src="assets/fig4_dense_4b_scaling.png" width="98%" alt="Dense Qwen3-4B Scaling and K-Pass Convergence" />
</p>

| Method (`Qwen3-4B-Base`, `0.50B` Tokens) | Added Params | Val NLL (`s400`) | Val NLL (`s800`) | Val NLL (`s1200`) | Val NLL (`s1600`) | **Final NLL (`s1907`)** | **$\Delta$ vs Std** | **$K8 - K4$ Drift** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard Qwen3-4B` | `0` | 1.00582 | 0.99356 | 0.98330 | 0.97075 | **0.95603** | `0.00 mnat` | — |
| `Original TR` (Cai et al., 2026) | `2,776` | 1.00535 | 0.99205 | 0.98008 | 0.96606 | **0.95112** | `−4.91 mnat` | `+0.029 mnat` |
| **`2D-AttnRes` (Ours)** | **`189,956` (`0.0047%`)** | **1.00026** | **0.98686** | **0.97547** | **0.96255** | **0.94793** | **`−8.10 mnat` (`1.65×`)** | **`+0.076 mnat`** |

Exact `K1 → K8` fixed-point trajectory at `0.50B`: `K1=0.98443 → K2=0.95054 → K3=0.94808 → K4=0.94793 → K6=0.94798 → K8=0.94800` (**`−36.5 mnat`** cross-token lift; **`+0.020 mnat`** from `K6` to `K8`).

---

### 4. Mechanistic X-Ray: Inside Trained `2D-AttnRes` Checkpoints

Inspecting the actual trained weights reveals three clear structural properties across both architectures:

<p align="center">
  <img src="assets/fig5_mechanistic_anatomy.png" width="98%" alt="Mechanistic X-Ray of Trained 2D-AttnRes Weights" />
</p>

1. **Core-focused reading, readout-zone silence (Panel A):** On 26.4B MoE, learned cross-token gates $|g_h|$ surge in the reasoning Core (`L6–L12`, peak `1.09` at Layer 10, `|tanh(g_h_msg0)| = 0.68` at Layer 8) and drop to `~0.01` across the Postlude vocabulary readout (`L18–L23`).
2. **Autonomous mid-deep write discovery (Panel B):** On 36-layer Dense `Qwen3-4B`, `w_write` (initialized uniformly at `1.0` across the 5 depth blocks $\le 3L/4$) suppresses shallow lexical embeddings (`-0.43` on `L0–5`) and concentrates writes in the **mid-deep reasoning band (`+1.89` on `L12–17`, `+1.55` on `L18–23`)**.
3. **Multi-timescale contractive spectrum (Panel C):** Initialized uniformly across $[0.25, 0.95]$, $\lambda = \sigma(\theta_\lambda)$ retains a broad multi-timescale spectrum on short MoE runs (`mean=0.60, p10–90=0.31–0.88`, half-lives `0.5–5.4` tokens) and adapts over `0.50B` dense 4B training into a peaked reasoning-horizon distribution (`mean=0.53, p10–90=0.21–0.76`).

---

### 5. Official Day-0 `vLLM` (`NVFP4 + MXFP8`, `B = 1`) Speed on NVIDIA H200

`loop2d/vllm_plugin.py` integrates Unified `2D-AttnRes` directly into Official Day-0 `vLLM` (`v0.35.0.dev0`, `19 GB` `NVFP4 + MXFP8` Humming + `FlashAttention` + fused Triton `sconv`/`attn_res_2d` + `CUDAGraph`) with **`+0 B` extra KV cache** (packing `[H_t, ws_blk0, ws_blk1]` into the unused head-padding channels `[832:976)` of `layers[0..5].conv_state`):

<p align="center">
  <img src="assets/fig6_inkling_cudagraph_speed.png" width="98%" alt="Official Day-0 vLLM B=1 Decode Speed and End-to-End AIME Solve Time on H200" />
</p>

| Configuration (`26.4B Inkling VarLoop`, Official Day-0 `vLLM`, `B = 1` on `H200`) | KV Cache | Decode `TPS` (`gen_2048` / `gen_4096`) | **AIME 24/25/26** | **GPQA-Diamond** | **Mean Wall-Clock / AIME Problem** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Stock P=1` | `1.0×` | `369.6` / `368.9 tok/s` | `66.81%` | `52.78%` | `44.8 s` (`16,565 tok`) |
| **`Loop-2D Pure 1×D P=1`** (`55M SFT`, `has_ws=False`, `+9.4 KB`, `+0 B` KV) | **`1.0×`** | **`352.8` / `352.3 tok/s` (`95.5%`)** | **`75.69%`** (`+8.88%`) | **`62.63%`** (`+9.85%`) | **`38.8 s`** (`13,675 tok`, **`-6.0 s` faster**) |
| **`Loop-2D Pure 1×D + Lerp P=1`** (`55M SFT`, fused PDL `Lerp`, `+147.7 KB`, `+0 B` KV) | **`1.0×`** | **`350.5` / `351.0 tok/s` (`94.8%`)** | `74.58%` | `61.74%` | `38.4 s` (`13,450 tok`) |
| `Loop-2D 3×D P=1` (`has_ws=True`, `+9.8 KB`, `+0 B` KV) | `1.0×` | `272.6 tok/s` | `80.28%` *(55M)* | `66.92%` *(26M)* | `45.9 s` (`12,522 tok`) |
| `Stock P=2` | `1.5×` | `229.3` / `229.2 tok/s` | `84.44%` | `70.96%` | `52.5 s` (`12,038 tok`) |
| **`Loop-2D Pure 1×D P=2`** (`55M SFT`, `has_ws=False`, `+9.7 KB`, `+0 B` KV) | **`1.5×`** | **`222.6` / `222.5 tok/s` (`97.1%`)** | **`86.11%`** *(MATH-500: `98.20%`)* | **`71.59%`** *(26M: `71.72%`)* | **`50.7 s`** (`11,293 tok`, **`-16.9 s` vs `Stock P=3`**) |
| **`Loop-2D Pure 1×D + Lerp P=2`** (`55M SFT`, fused PDL `Lerp`, `+148.0 KB`, `+0 B` KV) | **`1.5×`** | **`222.1` / `221.8 tok/s` (`96.9%`)** | **`85.69%`** (`+1.25%`) | **`73.23%`** (`+2.27%`, `6,491 tok`) | **`51.3 s`** (`11,393 tok`) |
| `Stock P=3` | `2.0×` | `167.1` / `166.7 tok/s` | `85.97%` | `75.38%` | `67.6 s` (`11,291 tok`) |
| **`Loop-2D Pure 1×D P=3 Warmstart`** (`55M SFT`, `has_ws=False`, `+10.0 KB`, `+0 B` KV) | **`2.0×`** | **`162.1` / `161.8 tok/s` (`97.0%`)** | **`87.08%`** (`+1.11%`, Pooled `90.96%`) | **`75.51%`** (`6,021 tok`) | **`67.6 s`** (`10,953 tok`) |
| **`Loop-2D 2D-Grid P=3`** (`55M SFT`, `has_ws=False`, `+28.4 KB`, `+0 B` KV) | **`2.0×`** | **`161.9` / `161.7 tok/s` (`96.9%`)** | **`87.50%`** (`+1.53%`, Pooled `91.25%`) | **`76.26%`** (`+0.88%`, `6,153 tok`) | **`66.9 s`** (`10,831 tok`, **`-0.7 s` faster**) |

- **Single-Checkpoint Elastic `Omni-VarLoop` (`P ∈ {1, 2, 3}`, `55M SFT`):** One unified `Pure 1×D + Lerp` checkpoint (`+0 B` KV) dynamically gears across `P = 1, 2, 3` at inference without reloading weights, achieving **`71.25%` AIME (`+4.44%` vs `Stock P=1`) & `59.47%` GPQA-Diamond (`+6.69%` vs `Stock P=1`) at `P=1` (`350.5 tok/s`)**, **`85.42%` AIME (`+0.98%` vs `Stock P=2`) / `89.62%` Pooled & `73.48%` GPQA-Diamond (`+2.52%` vs `Stock P=2`) at `P=2` (`222.1 tok/s`)**, and **`87.22%` AIME (`+1.25%` vs `Stock P=3`) / `90.96%` Pooled & `74.49%` GPQA-Diamond at `P=3` (`161.9 tok/s`)**.
- **ResearchBoost-Agent Verified Fast Paths (`B -> C -> B` & `numerics.judge`):** Validated with [DAGroup-PKU/ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) (`status = PASS, measured_tier = N0, checked = 2,478/2,478, bitwise_identical = 2,478/2,478, violations = 0`): custom Triton softcap-SwiGLU, zero-copy BHSD sliding-ring `torch.bmm` decode (`288 → 48` `direct_copy` launches, `-83.3%`), `T = 1` DynamicShortConv unfold-elimination, fused RMSNorm, fused Triton ShortConv / DynamicShortConv / ScaledL2Clip / 2D-AttnRes decode kernels, FSDP2 multi-forward core hold, and sequential page-cache prefetch deliver **`1.5207×` (`+52.1%`)** CUDAGraph decode speedup (`46.66 → 30.68 ms/step`, `342.9 → 521.4 tok/s` at `B=16`), **`1.1948×` (`+19.5%`)** `8×H200` FSDP2 training speedup (`17.29 → 14.47 s/step`), **`10.0×–55×`** multi-rank distributed BF16 checkpoint load speedup from shared storage (`690.7 → 11.5–69.2 s`), and **`95.5%–97.1%`** of untouched Official Day-0 `vLLM` speed across `P = 1, 2, 3`.

---

### 6. Deep-Loop `P = 3` Paired On-Policy `GRPO` Outcome RL (`Stock + GRPO` vs `Loop-2D + GRPO`)

Starting directly from untouched `Stock P=3` (**zero SFT warmstart, zero science data**) under identical prompts, group size (`G=8`), and random seeds (`16×H200` per arm), adding `2D-Grid` (`7,104` scalars = `+28.4 KB`, `+0 B` KV) amplifies outcome-RL gains across both competition math and out-of-distribution PhD science:

| Paired `P = 3` Configuration *(Zero SFT, Identical Prompts & Seeds)* | Added Params | KV Cache | AIME 24 | AIME 25 | AIME 26 | **AIME Mean** | AMC 23 | **Comp Pooled** | **GPQA-Diamond** *(Zero-Shot OOD)* | Mean AIME / GPQA Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock P=3` *(Pre-RL Baseline)* | `0` | `2.0×` | 92.92 | 83.75 | 81.25 | **85.97%** | 100.00 | **90.29%** | 75.38% | `11,291` / `6,306 tok` |
| `Stock P=3 + GRPO` (`step 20`) | `0` | `2.0×` | 92.08 | 85.42 | 82.08 | **86.53%** | 99.69 | **90.58%** | 74.49% | `11,304` / `6,399 tok` |
| **`Loop-2D 2D-Grid P=3 + GRPO` (`step 20`)** | **`7,104` (`28.4 KB`)** | **`2.0×`** | **93.33** | **84.17** | **85.83** | **87.78%** | **99.69** | **91.44%** | **76.14%** | **`10,784` / `4,446 tok`** |
| **Gain vs `Stock P=3 + GRPO`** | **`+28.4 KB`** | **`+0 B`** | **`+1.25%`** | `−1.25%` | **`+3.75%`** | **`+1.25%`** | `0.00%` | **`+0.86%`** | **`+1.65%`** | **`−520` / `−1,953 tok` (`−30.5%`)** |

- **Paired on-policy rollout dominance (`5,120` rollouts/arm across 40 steps):** `Loop-2D 2D-Grid P=3 + GRPO` outperforms `Stock P=3 + GRPO` in **paired on-policy training rollout accuracy (`76.17%` vs `74.88%`, `+1.29%`, `25` step wins, `3` ties, `12` losses)** while monotonically amplifying deeper loop passes (`g_h_core_att = [0.550, 0.559, 0.590]`, `Pass 1 < Pass 2 < Pass 3`) and growing the zero-initialized inter-pass message gate `g_h_msg_pool_max` from `0.000` to `0.217` purely from binary outcome rewards.
- **3.2× larger AIME RL lift + OOD reasoning compression:** Outcome RL lifts `Stock P=3` by `+0.56%` on AIME (`85.97% → 86.53%`), whereas `Loop-2D 2D-Grid P=3` gains **`+1.81%` (`85.97% → 87.78%`, `Comp Pooled = 91.44%`)** and simultaneously improves zero-shot `GPQA-Diamond` to **`76.14% ± 2.55%` (`+1.65%` over `Stock + GRPO`)** while compressing science CoT length by **`−30.5%` (`6,399 → 4,446 tok`)**.

---

## Quickstart & Usage

### Install Dependencies

```bash
pip install -r requirements.txt
pip install -e .  # installs `loop2d-chat` and `loop2d-serve` entrypoints
```

### 0. Interactive Streaming CLI (`loop2d-chat`) & OpenAI Server (`loop2d-serve`)

```bash
# Interactive streaming CLI with live /p <1..5> zero-reload gear shifting & /cut on|off causal toggle
PYTHONPATH=. python3 -m loop2d.chat --ckpt /path/to/ckpt --mode attnres_2d --loop-passes 2

# Zero-dependency OpenAI-compatible /v1/chat/completions server (maps reasoning_effort low|medium|high -> P=1|2|3)
PYTHONPATH=. python3 -m loop2d.serve --ckpt /path/to/ckpt --mode attnres_2d --port 8000
```

### 1. Run Self-Contained Verification & Unit Tests (CPU, `<15s`)

Verifies step-0 `0.00e+00` bit-identity, `O(1)` step-0 gradient flow, exact `K=T` Jacobi parallel vs. token-by-token sequential parity (`<1e-4`), zero cross-document carry bleed, `--carry-cut` behavior, elastic `VarLoop` depth shifting, and exact production parameter counts across all modes:

```bash
PYTHONPATH=. pytest -v tests/
PYTHONPATH=. python3 examples/quickstart_2d_attnres.py
```

### 2. Train `2D-AttnRes` (Standard `AdamW`, Exact Sub-Readout Jacobi)

Training scripts read memory-mapped packed NumPy arrays (`{split}_ids.npy`, `{split}_labels.npy` with `-100` mask on prompt tokens, and `{split}_docstarts.npy` boolean document-start mask) from `--data-dir`.

**Dense Transformer (`Qwen3-4B-Base`, multi-GPU DDP):**

```bash
PYTHONPATH=. torchrun --nproc_per_node=8 scripts/train_dense.py \
  --model Qwen/Qwen3-4B-Base \
  --data-dir /path/to/packed_sft_data \
  --out-dir runs/qwen3_4b_2d_attnres \
  --mode attnres_2d --attn-impl flash_attention_2 \
  --passes 4 --backprop-last 2 \
  --total-tokens 500000000
```

**26.4B Looped MoE (`TML-d24-varloop`, single-root FSDP2):**

```bash
PYTHONPATH=. torchrun --nproc_per_node=8 scripts/train_looped_moe.py \
  --model /path/to/tml_d24_bf16 \
  --data-dir /path/to/packed_math_data \
  --out-dir runs/tml_d24_p1_2d_attnres \
  --mode attnres_2d --loop-passes 1 \
  --passes 4 --backprop-last 2
```

### 3. Exact Autoregressive Evaluation & Causal Wire-Cut (`--carry-cut`)

```bash
# Competition math (n=8 samples/problem = 1,040 rollouts)
PYTHONPATH=. python3 scripts/eval_looped_moe.py \
  --ckpt runs/tml_d24_p1_2d_attnres/ckpt_final \
  --bench-dir /path/to/benchmarks \
  --mode attnres_2d --loop-passes 1 --samples-per-prob 8 \
  --benchmarks aime24,aime25,aime26,amc23 \
  --out-dir evals/p1_2d_attnres_comp

# MATH-500 (n=2 = 1,000 rollouts)
PYTHONPATH=. python3 scripts/eval_looped_moe.py \
  --ckpt runs/tml_d24_p1_2d_attnres/ckpt_final \
  --bench-dir /path/to/benchmarks \
  --mode attnres_2d --loop-passes 1 --samples-per-prob 2 \
  --benchmarks math500 --out-dir evals/p1_2d_attnres_m500

# Zero-Shot OOD GPQA-Diamond (n=4 = 792 rollouts)
PYTHONPATH=. python3 scripts/eval_looped_moe.py \
  --ckpt runs/tml_d24_p1_2d_attnres/ckpt_final \
  --bench-dir /path/to/benchmarks --gpqa-path /path/to/gpqa_diamond.jsonl \
  --mode attnres_2d --loop-passes 1 --samples-per-prob 4 \
  --benchmarks gpqa_diamond --out-dir evals/p1_2d_attnres_gpqa

# Causal wire-cut ablation on the EXACT same checkpoint (add --carry-cut)
PYTHONPATH=. python3 scripts/eval_looped_moe.py \
  --ckpt runs/tml_d24_p1_2d_attnres/ckpt_final \
  --bench-dir /path/to/benchmarks \
  --mode attnres_2d --loop-passes 1 --samples-per-prob 8 --carry-cut \
  --benchmarks aime24,aime25,aime26,amc23 \
  --out-dir evals/p1_2d_attnres_cut

# Problem-paired Delta +/- SE and z-score aggregation
PYTHONPATH=. python3 scripts/score_eval.py \
  --arms stock=evals/stock_p1 ours=evals/p1_2d_attnres_comp cut=evals/p1_2d_attnres_cut \
  --ref stock
```

### 4. Official Day-0 `vLLM` Export, ResearchBoost-Agent Judge & Publication Figures

```bash
python3 scripts/export_vllm_nvfp4.py --base-nvfp4 /path/to/stock_nvfp4 --hf-dir /path/to/ckpt_final --out-dir /path/to/loop2d_nvfp4
python3 scripts/bench_vllm_h200.py --model /path/to/loop2d_nvfp4 --tag grid2d_p3 --num-passes 3 --out-json speed_vllm_b1.json
python3 scripts/rba_bench.py --ckpt /path/to/tml_d24_bf16 --rba-dir /path/to/ResearchBoost-Agent --out-dir rba_report
python3 scripts/generate_figures.py --out-dir assets
```

---

## Repository Structure

```text
├── loop2d/
│   ├── __init__.py              # Public API exports
│   ├── pool.py                  # Core 2D-AttnRes unified pool + contractive write gates
│   ├── dense_qwen3.py           # AttnRes2DDense wrapper for dense Transformers (e.g. Qwen3-4B)
│   ├── looped_moe.py            # AttnRes2DLoopedMoE 26.4B Looped MoE + RBA Triton / CUDAGraph engine
│   ├── vllm_plugin.py           # Zero-KV Official Day-0 vLLM (NVFP4 + MXFP8 + CUDAGraph) plugin
│   ├── chat.py                  # Interactive streaming CLI (`/p 1..5` gear shift, `/cut` toggle)
│   └── serve.py                 # Zero-dependency OpenAI-compatible `/v1/chat/completions` server
├── scripts/
│   ├── train_dense.py           # Multi-GPU DDP Jacobi SFT trainer (pure AdamW)
│   ├── train_looped_moe.py      # Multi-node FSDP2 trainer (`--varloop-passes`, `--freeze-backbone`)
│   ├── train_grpo_looped_moe.py # Multi-GPU selective-DDP on-policy GRPO RL trainer for deep loops
│   ├── eval_dense_math.py       # Exact FlashDecoding math evaluator (+ --carry-cut)
│   ├── eval_looped_moe.py       # Exact 32k math & GPQA-Diamond evaluator (+ `--extra`, `--carry-cut`)
│   ├── export_vllm_nvfp4.py     # Exports Loop-2D checkpoints into Day-0 NVFP4 + MXFP8 vLLM format
│   ├── bench_vllm_h200.py       # Official Day-0 vLLM B=1 throughput & solve-latency benchmark
│   ├── bench_inkling2_h200.py   # Reproducible Eager vs. CUDAGraph 31k TPS & parity benchmark
│   ├── rba_bench.py             # ResearchBoost-Agent numerics.judge, B->C->B & kernel_util harness
│   ├── score_eval.py            # Multi-rank shard aggregator + paired Delta +/- SE & z-score
│   └── generate_figures.py      # Standalone 300-DPI figure generator for all 7 figures
├── examples/
│   └── quickstart_2d_attnres.py # Self-contained <5s CPU/GPU invariant walkthrough
├── tests/
│   ├── test_2d_attnres.py           # Complete unit test suite (identity, parity, isolation, counts)
│   └── test_2d_attnres_ablations.py # Grid, Lerp, elastic VarLoop & vLLM extra-state unit tests
├── assets/
│   ├── fig0_hero_accuracy_vs_tps.png
│   ├── fig1_2d_attnres_architecture.png
│   ├── fig2_moe_pareto_and_ood.png
│   ├── fig3_causal_wire_cut.png
│   ├── fig4_dense_4b_scaling.png
│   ├── fig5_mechanistic_anatomy.png
│   └── fig6_inkling_cudagraph_speed.png
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Limitations & Scope

- The `55M SFT` rows do not have a separate `55M` matched `Std SFT` control; controlled architectural attribution is established via `Matched Std SFT` on `26M SFT` (`+8.89%` AIME, `+9.60%` GPQA-Diamond), the paired 40-step on-policy `GRPO` control at `P=3` (`25W / 3T / 12L` on identical prompts and seeds), and the causal `--carry-cut` wire-cut on identical weights (`-12.50%` AIME at `P=1`, `-1.39%` AIME / `-1.25%` Comp Pooled at `P=2`).
- At `P=1`, `Pure 1×D` (`has_ws=False`, `95.5%` Day-0 `vLLM` TPS, `75.69%` AIME) trades ~`4.6%` AIME accuracy relative to `3×D` (`has_ws=True`, `73.8%` TPS, `80.28%` AIME) by omitting Pass-0 `MessageGate` evaluation; at `P=2` and `P=3`, `has_ws=False` variants (`Pure 1×D`, `Pure 1×D + Lerp`, and `2D-Grid`) achieve both `96.9%–97.1%` TPS and peak accuracy.
- While the single-checkpoint `Omni-VarLoop` (`P ∈ {1, 2, 3}`) enables zero-reload elastic depth shifting, it trails dedicated single-depth `55M SFT` checkpoints at `P=1` (`71.25%` vs `75.69%` AIME) and `P=3` (`74.49%` vs `76.26%` GPQA-Diamond).

## Acknowledgments

Built on top of and inspired by **Thinking Machines Lab's `TML-d24-varloop-research`** (Looped MoE + Block/Message Attention Residuals), **Temporal Residuals** (Cai et al., 2026), **Qwen3-4B-Base**, and **[DAGroup-PKU/ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)** (`numerics.judge`, `kernel_util.py`, and `B -> C -> B` performance validation).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
