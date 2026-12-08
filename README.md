# Loop-2D: Contractive Two-Dimensional Recurrence with Anti-Diagonal Wavefront Decoding

**Algorithm-hardware co-designed 2D recurrent depth (`Time × Loop-Depth`) combining unconditionally contractive Factored Householder Gated-DeltaNet, Anchor-State Halting with Winner-Masked Multi-Loop Supervision, and Triton-Fused Zero-Copy Ring Anti-Diagonal Wavefront Decoding — plus Zero-KV `2D-AttnRes` Retrofitting up to `26.4B` Looped MoE.**

> **Abstract / TL;DR** — Recurrent-depth language models promise test-time reasoning without expanding parameter memory, yet existing looped transformers suffer from depth-wise representation drift, $\mathsf{TC}^0$ state-tracking collapse, and linear $P\times$ decode latency. **`Loop-2D`** resolves all three bottlenecks via a unified two-dimensional (`Time t × Loop-Pass p`) recurrence and serving architecture:
> 1. **Factored Householder Gated-DeltaNet ($\|e^g(I - \beta k k^\top)\|_2 \le 1$, $\beta \in (0, 2)$)**: Decoupling exponential decay $e^{g_t^{(p)}} \le 1$ from negative-eigenvalue Householder reflections ($\beta_t^{(p)} \to 2$) eliminates `L=2048` spectral blowup (**`0 NaNs`** across all `16× B300` runs) while unlocking non-solvable $S_5$ group tracking (**`87.65%` vs `32.76%` for $\beta \le 1$ [`+54.89 pp`]** and **`31.79%` for `1D-Loop`**).
> 2. **Anchor-State Contractive Halting & Monotonic Winner-Masked Multi-Loop Supervision**: Decoupling token anchor $x_0$ from zero-initialized latent refinement state $s^{(p)}$ ($s^{(0)}=0$) under an energy-modulated contractive gate $\alpha^{(p)}$ and **multi-loop intermediate supervision across every pass $p=1\dots P$** eliminates double-shift manifold drift—delivering **strict monotonic refinement `P=1 → 2 → 3 → 4` across `129M`, `269M`, and `684M` real `32K`-vocab pretraining** (`-0.24` to `-0.34 NLL` = `22%–40%` lower perplexity vs iso-param `1D-Loop`, concentrating **`5.4×` greater NLL reduction [`-0.1573 NLL` at `684M`]** onto top-5% high-entropy reasoning bottlenecks) and **`+51.39 pp` (`94.78%` vs `43.39%` terminal-loss-only)** on `2×`-OOD multi-hop pointer dereferencing (`T=64, k=3`).
> 3. **Triton-Fused Zero-Copy Ring Anti-Diagonal Wavefront Decoding (`loop2d/triton_wavefront_ring.py`, `loop2d/wavefront_2d.py`)**: Scheduling $B_{\text{diag}} = P$ diagonal `(token, pass)` lanes in **one HBM weight load** (`934–1,196 µs/tick` on NVIDIA Blackwell `B300` `CUDAGraph`, **`+3.3%` tick latency for `P=2 → 8`**) with exact greedy/speculative verification achieves **`96.84%–99.21%` wavefront match on held-out `32K`-vocab Math+Code prompts** (`12/12` bit-exact BF16 sequences on `269M`), yielding **`2.27×–3.47×` end-to-end wall-clock speedup (incl. prefill)** and **`3.37×–6.23×` steady-state `B_seq=1` decode speedup**—and executing **`0%`-CoT silent Python programs (`PySilent-CoT`) at `100.0%` accuracy in `26.6 ms/prob` (`9.68×` faster, `+76.25 pp` over `3.4×`-larger `83.9M` 26-layer Hybrid, and `+44.53 pp` over `1D-Loop` past the $2^4=16$ $\mathsf{TC}^0$ circuit cliff)**.
> 4. **Native Pretraining vs. Industrial `26.4B` Frozen-MoE Retrofit (`2D-AttnRes`, `b300_wave6_anyp`)**: Same-weight `Wire-Cut` ($S_{t-1} \leftarrow 0$) reveals a fundamental dichotomy—retrofitting a frozen `26.4B` `1D-Loop` dominates the fast `P=1, 2` B300 `vLLM` frontier (`13/14` wins + `1` parity across 28 cells, `+0 B` extra KV cache) before saturating against frozen `P=3, 4` 1D attractors, whereas **Native `Loop-2D`** relies deeply on 2D recurrence across all depths (`+1.48–1.71 NLL` / `-48.05 pp` collapse under `Wire-Cut`).

<p align="center">
  <img src="assets/fig_native_loop2d_hero.png" width="99%" alt="Native Contractive Loop-2D Anti-Diagonal Wavefront Schedule and B300 Triton Latency & Speedup" />
</p>

<p align="center">
  <img src="assets/fig_native_loop2d_mechanistic.png" width="99%" alt="Native Loop-2D Mechanistic Phase Transitions: Householder beta<2, Multi-Loop Supervision, Zero-Token Depth Scaling, and PySilent-CoT" />
</p>

<p align="center">
  <img src="assets/fig_native_loop2d_scaling.png" width="99%" alt="3-Scale 129M-684M Monotonic Refinement, Entropy-Stratified NLL Audit, and Native vs Frozen 26.4B Wire-Cut Profile" />
</p>

---

## Part I — Native Contractive `Loop-2D` & Anti-Diagonal Wavefront Decoding (`16× NVIDIA B300`)

### 1. Core Formulation (`loop2d/native_loop2d.py`, `loop2d/triton_wavefront_ring.py`, `loop2d/wavefront_2d.py`)

1. **Unconditionally Contractive Factored Householder Gated-DeltaNet (`0 NaNs` at `L=2048`)**:
   Unfactored gated delta updates $S_t = \alpha_t S_{t-1} + \beta_t k_t(v_t - S_{t-1}^\top k_t)^\top$ carry eigenvalue $\alpha_t - \beta_t \in (-2, 1]$ along $k_t$, diverging whenever $\beta_t > 1 + \alpha_t$. Factoring decay prior to the rank-1 Householder reflection guarantees $\|e^{g_t^{(p)}}(I - \beta_t^{(p)} k_t^{(p)} k_t^{(p)\top})\|_2 \le e^{g_t^{(p)}} \le 1$ everywhere across $(g_t^{(p)}, \beta_t^{(p)}) \in (-\infty, 0] \times (0, 2)$ while preserving exact $\det = -1$ orthogonal parity inversions at $g_t^{(p)} \to 0, \beta_t^{(p)} \to 2$:

   $$\tilde{S}_{t-1}^{(p)} = e^{g_t^{(p)}} S_{t-1}^{(p)}, \qquad S_t^{(p)} = \tilde{S}_{t-1}^{(p)} + \beta_t^{(p)} k_t^{(p)}\!\left(v_t^{(p)} - \big(\tilde{S}_{t-1}^{(p)}\big)^\top k_t^{(p)}\right)^\top$$

2. **Anchor-State Split & $C^\infty$ Energy-Modulated Contractive Halting**:
   Under tied input/output embeddings, feeding normalized loop outputs $h^{(p-1)}$ directly back into the shared `Core` induces double-shift manifold drift ($\mathcal{M}(x_t) \to \mathcal{M}(x_{t+1}) \to \mathcal{M}(x_{t+2})$). We decouple the static token anchor $x_0 = \mathrm{Prelude}(e_t)$ from a zero-initialized latent refinement state $s^{(p)}$ ($s^{(0)} = 0$):

   $$u_{\text{in}}^{(p)} = \mathrm{RMSNorm}_x(x_0) + \tanh(\gamma_{\text{fb}})\, W_{\text{fb}}\!\big(\mathrm{RMSNorm}(s^{(p-1)})\big), \qquad s^{(p)} = (1 - \alpha^{(p)}) s^{(p-1)} + \alpha^{(p)} \hat{s}^{(p)}$$

   where $\alpha^{(p)} = \sigma\!\big(b_\alpha^{(p)} + \gamma_e \log(1 + \tfrac{1}{D}\|\hat{s}^{(p)} - s^{(p-1)}\|_2^2)\big)$ ($\alpha^{(1)} \approx 0.95$, $\alpha^{(p\ge 2)} \approx 0.15$ at rest) and $h_{\text{out}}^{(p)} = x_0 + s^{(p)}$.

3. **Monotonic Winner-Masked Multi-Loop Intermediate Supervision (`多中间监督`)**:
   Every active loop pass $p = 1 \dots P$ is supervised simultaneously, combining monotonic depth-weighted cross-entropy, a token-wise non-degradation hinge, and winner-masked reverse self-distillation (preventing noisy early deep passes from corrupting $p=1$ while aligning $q_t^{(p)}$ toward strictly better $q_t^{(p+1)}$ fixed points):

   $$\mathcal{L}_{\text{2D}} = \sum_{p=1}^P w_p \overline{\mathrm{CE}}^{(p)} + 0.25 \cdot \frac{1}{P-1}\sum_{p=1}^{P-1}\overline{\mathrm{ReLU}\!\big(\mathrm{CE}_t^{(p+1)} - \mathrm{sg}(\mathrm{CE}_t^{(p)})\big)} + \lambda_{\text{sd}} \cdot \frac{1}{P-1}\sum_{p=1}^{P-1}\overline{\mathbb{I}[\mathrm{CE}_t^{(p+1)} < \mathrm{CE}_t^{(p)}]\, D_{\mathrm{KL}}\!\big(\mathrm{sg}(q_t^{(p+1)}) \,\|\, q_t^{(p)}\big)}$$

4. **Triton-Fused Zero-Copy Ring Anti-Diagonal Wavefront Decoding**:
   Because pass $p$ at token $t$ depends only on $(s_t^{(p-1)}, S_{t-1}^{(p)})$, all $P$ cells along anti-diagonal $d = t + p$ are mutually independent and execute as a single `B_diag = P` micro-batch per HBM weight load (`idx_t = t mod M` zero-copy ring buffers in SRAM; `fused_ring_conv1d_silu` + `fused_ring_factored_householder` inside `torch.cuda.CUDAGraph`), verified losslessly against exact sequential $P$-pass decoding (operating in the memory-bandwidth-bound regime $B_{\text{seq}} \cdot P \le I_{\text{ridge}}$; standard speculative rejection sampling extends exact greedy verification to $T > 0$).

### 2. Sealed `16× B300` Results (See [`results/native_loop2d_b300_summary.json`](results/native_loop2d_b300_summary.json))

#### A. Multi-Scale `32K`-Vocab Math+Code+Reasoning Stability, Wavefront Speedup & Entropy-Stratified Refinement (`8× B300` DDP, `L=2048`)

*Scope Note*: Trained on `206.4M / 147.5M / 68.8M` packed Math+Code+Reasoning tokens (`1.60 / 0.55 / 0.10` tok/param; `85%` of steps at `P=4`, `15%` at `P ∈ {5,6}`, `0%` at `P=8`). In low token-to-parameter regimes, raw corpus NLL favors wider unshared `1D-IsoFLOP` embedding/FFN memorization tables (`354M: 2.1884`, `781M: 2.2400`), whereas as tok/param rises (`129M` at `1.60` tok/param), `Native Loop-2D` (`2.2088`) closes within `0.020 NLL` of `2.74×`-larger `354M` `1D-IsoFLOP` while dominating iso-parameter `1D-Loop` across every scale and remaining near-equilibrium even on zero-shot `P=6`:

| Model Tier & Architecture | Params | `P=1` NLL | `P=2` NLL | `P=3` NLL | **`P=4` NLL** | `P=6` *(0-shot)* | **`Wire-Cut P=4`** | **Top-5% Hard $\Delta\text{NLL}_{1\to 4}$** | **WF `P=4` Match** | **E2E / Pure-Decode Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`125M` Native `Loop-2D`** | `129.2M` | `2.2256` | `2.2138` | `2.2095` | **`2.2088`** | `2.2145` | **`3.9157` (`+1.707`)** | **`-0.0336`** *(vs `-0.0150` easy)* | **`98.60%`** (`1.075` t/tok) | **`2.27×` E2E / `3.71×` (`993 tok/s`)** |
| `125M` Iso-Param `1D-Loop` / `1D-IsoParam` | `129.2M` | `2.4713` / `2.6494` | `2.4627` | `2.4592` | `2.4583` (`+0.250`) | `2.4620` | `2.4583` (`+0.000`) | — | `98.16%` | (`P=8` `Loop-2D`: **`3.47×` E2E / `6.23×`**) |
| **`350M` Native `Loop-2D`** | `268.5M` | `2.4766` | `2.4605` | `2.4545` | **`2.4542`** | `2.4660` | **`4.0382` (`+1.584`)** | **`-0.0608`** *(vs `-0.0195` easy)* | **`99.21%` (`12/12` exact)** | **`2.31×` E2E / `3.78×` (`968 tok/s`)** |
| `350M` Iso-Param `1D-Loop` / `1D-IsoParam` | `268.4M` | `2.8107` / `2.4517` | `2.7960` | `2.7912` | `2.7909` (`+0.337`) | `2.8031` | `2.7909` (`+0.000`) | — | `97.81%` | (Triton `P=4/8` tick: **`975 / 1,014 µs`**) |
| **`1B` Native `Loop-2D`** | `683.6M` | `3.4678` | `3.4411` | `3.4332` | **`3.4302`** | `3.4353` | **`4.9126` (`+1.482`)** | **`-0.1573` (`5.4×` hard/easy!)** | **`96.84%`** (`1.130` t/tok) | **`2.29×` E2E / `3.37×` (`763 tok/s`)** |
| `1B` Iso-Param `1D-Loop` / `1D-IsoParam` | `683.6M` | `3.7086` / `3.4414` | `3.6828` | `3.6738` | `3.6690` (`+0.239`) | `3.6667` | `3.6690` (`+0.000`) | — | `97.72%` | (Triton `P=4/8` tick: **`1,159 / 1,196 µs`**) |

#### B. Mechanistic Phase Diagrams (`DynGraphExec` & Executable Python `PySilent-CoT`)

- **`DynGraphExec` Causal Ablations (`25.0M` Looped Models vs `83.5M–83.9M` 26-Layer Unshared Baselines)**:
  - **Non-Solvable $S_5$ Group State Tracking (`T=8, k=1`)**: **`Native Loop-2D (β ∈ (0,2)) = 87.65%`** (`92.04%` in Phase-2) vs **`Loop-2D (β ≤ 1) = 32.76%` (`-54.89 pp`)**, `1D-Loop = 31.79%`, and `26L IsoFLOP-Attn (83.5M) = 32.37%`.
  - **Multi-Loop Supervision (`多中间监督`) Causal Proof on `2×`-OOD Horizon `T=64, k=3 (P=5)` & `T=32, k=5 (P=7)`**: **`Native Loop-2D = 94.78%`** (`T=64, k=3`) and **`76.93%`** (`T=32, k=5`, `32.34%` all-step beating `3.4×`-larger `83.9M` `26L IsoFLOP-DeltaNet`'s `27.31%` all-step by **`+5.03 pp`**), crushing terminal-loss-only **`No-DeepSup` (`43.39%` [`-51.39 pp`] & `35.27%` [`-41.66 pp`])**, `β ≤ 1` (`41.26%` & `34.11%`), and `1D-Loop` (`24.27%` & `32.06%`).
  - **Same-Weight `Wire-Cut` & Zero-Token Test-Time Depth Extrapolation**: Cutting $S_{t-1}$ at `T=32, k=5 @ P=8` collapses accuracy from **`76.49% → 28.44%` (`-48.05 pp`)**; holding weights fixed on OOD `T=32, k=6` and increasing test-time `P = 1 → 2 → 4 → 6 → 8` scales accuracy monotonically **`39.69% → 40.44% → 52.51% → 52.84% → 53.33%` (`+13.64 pp`)** with zero extra tokens.
- **Executable Python `PySilent-CoT` (`24.8M` `Loop-2D` vs `83.9M` `26L IsoFLOP-DeltaNet`)**:
  - **Controlled CoT Compression (`N=8`)**: `Native Loop-2D` maintains **`100.0%`** exact Python execution accuracy across `<TR_100> (257.0 ms) → <TR_50> (162.4 ms) → <TR_25> (91.5 ms) → <TR_0> (0% CoT Silent Execution: 100.0% in 26.56 ms/prob = 9.68× speedup, 95.58% Wavefront match)`, whereas `3.4×`-larger `26L IsoFLOP-DeltaNet (P=1)` collapses **`77.50% → 55.00% → 26.25% → 23.75%` (`+76.25 pp` lead at `0%` CoT)**.
  - **Breaking the $2^4 = 16$ $\mathsf{TC}^0$ Circuit Cliff (`<TR_0>` Zero-Shot OOD Program Length `N = 8, 10, 12, 16`)**: `Native Loop-2D` achieves **`100.0% → 100.0% → 81.25% → 50.78%`**, whereas `Iso-Param 1D-Loop` hits the $P=4$ pure-attention $\mathsf{TC}^0$ depth wall at `N=16` and collapses **`100.0% → 99.22% → 92.97% → 6.25%` (`+44.53 pp`)** (`26L Hybrid`: `1.56%`, `+49.22 pp`).

---

## Part II — Industrial `26.4B` Looped-MoE Zero-KV `2D-AttnRes` Retrofit & Unified `Any-P` `vLLM` Frontier

When full native pretraining is unavailable, **`2D-AttnRes`** retrofits existing pretrained models (`26.4B` `TML-d24-varloop` and `Qwen3-4B-Base`) by feeding token $t-1$'s Core `[L/4, 3L/4]` hidden carry $H_{t-1}$ into token $t$'s shared RMSNorm-key softmax residual pool through a 1-line contractive forgetting gate $\lambda$ (`+0 B` extra KV cache). On **NVIDIA Blackwell `B300`**, **one single unified end-to-end `Any-P` (`P = 1, 2, 3, 4`) `VarLoop-2D` checkpoint (`b300_wave6_anyp_nvfp4`, `19.0 GB` NVFP4 + `35.14 KB` `attnres_2d_extra.pt`, exact `Zero-ws` at `P >= 2` retaining `94.5%–97.1%` of `Stock` decode `tok/s`)** dominates the fast `P = 1, 2` Pareto frontier (`13/14` wins + `1` parity across all 28 cells, surpassing `Stock`'s all-`P` multi-turn agentic macro-mean peak at `P = 2` at `1.31×` faster decode speed) while illustrating why frozen `P = 3, 4` 1D attractors motivate Part I's native 2D pretraining.

<p align="center">
  <img src="assets/fig0_b300_pareto_frontier.png" width="99%" alt="Unified Any-P VarLoop-2D Paired Same-GPU B300 & H200 Pareto Frontier" />
</p>

<p align="center">
  <img src="assets/fig1_b300_official_agentic_benchmarks.png" width="99%" alt="Unified Any-P VarLoop-2D on Official Long-Context and Multi-Turn Agentic Benchmarks on NVIDIA B300" />
</p>

<p align="center">
  <img src="assets/fig2_b300_elastic_varloop2d.png" width="99%" alt="Unified Elastic VarLoop-2D Train Once Serve Any P=1..4 on NVIDIA B300" />
</p>

<p align="center">
  <img src="assets/fig1_2d_attnres_architecture.png" width="98%" alt="2D-AttnRes Architecture Comparison" />
</p>

---

## Key Highlights (All Numbers Disk-Verified, Strictly Fair Same-Engine Baselines)

| Scale & Backbone | Added Params | Extra KV Cache | Optimizer | Headline Verified Result |
| :--- | :---: | :---: | :---: | :--- |
| **26.4B Looped MoE** (`TML-d24`, $P=1$ Max-Acc / `480 B` Min) | **2,448 scalars** (`9.8 KB`) / **120 scalars** (`480 B`) | **`+0 B`** (`1.0×`) | Standard `AdamW` | **AIME 24/25/26: `66.81% → 83.75%` (`+16.94%` vs Stock `P=1`, beats `Stock P=2` on AIME 25)** at **`321.8 tok/s`** (`38.6 s/prob`); **`480 B` (`K=8`): `83.33%` AIME (`81.67%` AIME 26 > `Stock P=3`) @ `323.4 tok/s` (`37.4 s/prob`, `79.5 ms` TTFT)** |
| **26.4B Looped MoE** (`TML-d24`, $P=2$ Max-Acc / Zero-`ws` / `96 B`) | **2,520** (`10.1 KB`) / **4,728** (`18.9 KB`) / **24** (`96 B`) | **`+0 B`** (`1.5×`) | Standard `AdamW` | **Max-Acc: `87.36%` AIME (`90.83 / 86.25 / 85.00`) & `100.00%` AMC 23** (`> Stock P=3` by `+1.39%` at `1.30×` faster TPS); **Zero-`ws` Grid: `86.39%` AIME (`> Stock P=3`) @ `226.5 tok/s` (`98.2%` of `Stock P=2`)**; **`96 B` (`PF=1`): `84.86%` AIME (`> Stock P=2`) @ `64.1 ms` TTFT (`+3.2 ms` vs `Stock P=2`)** |
| **26.4B Looped MoE** (`TML-d24`, $P=3$ Max-Acc / `144 B` Ultra-Min) | **7,104 scalars** (`28.4 KB`) / **36 scalars** (`144 B`) | **`+0 B`** (`2.0×`) | Standard `AdamW` | **Max-Acc: `88.61%` AIME (`92.92 / 87.08 / 85.83`) / `100.00%` AMC 23 / Pooled `92.12%`** (`> Stock P=4` at `1.27×` faster TPS, `99.3%` of `Stock P=3`); **`144 B` (`PF=1`): `87.50%` AIME / `100.00%` AMC 23 @ `165.6 tok/s` (`99.3%` of `Stock P=3`) & `86.1 ms` TTFT (`+3.8 ms` vs `Stock P=3`)** |
| **26.4B Looped MoE** (`TML-d24`, $P=1$, **Zero-Shot OOD Science**) | **2,448 scalars** (`9.8 KB` fp32) | **`+0 B`** (`1.0×`) | Standard `AdamW` | **GPQA-Diamond (`792/792`): `52.78% → 66.92%` (`+14.14%` vs Stock, `+9.60%` vs Matched Std)** with **zero science training data** |
| **Dense 4B** (`Qwen3-4B-Base`, `0.50B` tokens) | **189,956 params** (`0.0047%`) | **`+0 B`** (`1.0×`) | Standard `AdamW` | **Held-out Val NLL `-8.10 mnat` vs Std (`1.65×` Original TR's `-4.91 mnat`)**, dead-flat `K4→K8: +0.076 mnat` |

---

## Method: One Shared 2D Pool + 1-Line Contractive Gate $\lambda$ + Core-Only Minimalist Reduction

Everything in **`2D-AttnRes`** reduces to **two equations** and **exact Core-Only Half-Model Jacobi parallel training**:

1. **Unified 2D-AttnRes Read (Core sublayers $\ell \in [L/4, 3L/4)$):**
   Token $t$'s sublayer attends with one shared RMSNorm-key softmax over its vertical depth blocks **and** the previous token's deep carry $H_{t-1}$, gated by a zero-initialized scalar $g_h$:

   $$\mathcal{P}_{\ell}(t) = \big[\,\text{VerticalBlocks}_{\le \ell}(t)\;\cup\;\{H_{t-1}\}\,\big], \qquad \text{AttnRes}_{2\text{D}}\big(q_\ell,\, \mathcal{P}_{\ell}(t),\, g_{h,\ell}\big)$$

   - **Exact `0.00e+00` bit-identity at step 0** when $g_h = 0$, with full $O(1)$ non-vanishing gradients from the very first backward pass.
   - **Mean-centered vertical log-partition** (`center_ref=True`: referencing $z_H$ against $\text{LSE}_v - \log S$) prevents deep vertical blocks from exponentially starving horizontal gate gradients.

2. **1-Line Contractive Write strictly at $L_{\text{out}} = \lfloor 3L/4 \rfloor$:**

   $$H_t = \mathrm{RMSNorm}\!\Big(\lambda \odot H_{t-1} + \mathrm{RMSNorm}\big(u_{3L/4}(t)\big)\Big)$$

   - **Zero-Parameter Fixed Analytic Spectrum (`94%–97%` fewer extra params):** Freezing $\lambda = \mathrm{linspace}(0.25, 0.95, D)$ (`--fixed-lambda`, **0 trainable parameters**) matches `2,304–6,912` learned $\sigma(\theta_\lambda)$ scalars within `< 0.14 mnat` across all $P \in \{1, 2, 3\}$ (`-0.003 mnat` at $P=1$, `-0.056 mnat` at $P=3$) while enforcing strict fixed-radius multi-timescale contraction across 32k-token rollouts.
   - **Constant $O(1)$ per-sequence carry (`+0 B` per-token KV cache):** At $P=2, 3$, carrying a single $1 \times D$ vector $H_{t-1}$ read **only** at Core Attention sublayers (`24` scalars = `96 B` at $P=2$; `36` scalars = `144 B` at $P=3$) beats `Stock` while enabling single-pass prefill (`PF = 1`, matching untouched `Stock` TTFT within `3.2–3.8 ms` with `0.00%` AIME loss). At $P=1$ (and max-accuracy $P=2$), Pass 0 additionally wakes the pretrained Core `MessageGate` via `ws_state` (`120` scalars = `480 B` Core-Only at $P=1$, using `PF = 2` [`79.5 ms` TTFT] to populate prompt `ws_state`).
   - **Exact Core-Only `[L/4, 3L/4]` Half-Model Jacobi (`50%` of layers on passes $1 \dots K{-}1$):** Because Prelude $[0, L/4)$ and Postlude $[3L/4, L)$ gates (`--lock-prelude-gates --lock-postlude-gates`) contribute `0.00 mnat`, Prelude runs **once** before the Jacobi loop and Postlude + 200k LM head run **once** after pass $K$. Passes $1 \dots K{-}1$ execute **only the middle 50% Core layers** (`-34 GiB` VRAM, `+36%` faster training throughput `13.4k vs 9.8k tok/s`, unlocking `K = 8–10` on `2×8` H200).

3. **Deep-Loop-to-Temporal Folding & Progressive 2D Cascade (`P_{\text{teacher}} \to P_{\text{student}}$):**
   - A frozen stationary deeper teacher ($P_{\text{teacher}} \in \{4, 5\}$) or 2D-aware teacher (`Loop-2D P=3/P=2`) supervises a shallower `Loop-2D` student ($P \in \{1, 2, 3\}$) under `K = 4–8` Jacobi unrolls (`--teacher-model`, pure token KL `--distill-hid-beta 0.0` or dual KL + $3L/4$ cosine).
   - **Why End-to-End Clean `Any-P` Training (`--ws-p1-only`) & Stock-Router-Anchored Freezing Beat Post-Hoc Souping:** Linearly averaging full checkpoints whose 128-expert Top-K routers drifted apart degrades AIME (`86.81%` naive soup vs `87.36%` cascade at $P=2$; `85.97%` vs `88.61%` at $P=3$). In `Wave-6` (`b300_wave6_anyp`), we train **one single checkpoint end-to-end** on `33.03M` 100% native `Stock` on-policy tokens across cyclic `P = 1..4` steps while **freezing 100% of quantized MoE experts, Top-K routers, Prelude/Postlude attention, and Global Full-Attention layers `{5, 11, 17, 23}` bit-exact to `Stock`** and locking Pass-0 `ws_state` strictly to `P=1` (`--ws-p1-only`, exact `g_h_msg0 = 0` at `P = 2, 3, 4`) — eliminating the `-15%` multi-pass `ws` decode tax while jointly advancing multi-turn coding/tool use, 512K 8-needle recall, and competition math.

### Core PyTorch Recipe (See [`loop2d/pool.py`](loop2d/pool.py) & [`loop2d/vllm_plugin_minimal.py`](loop2d/vllm_plugin_minimal.py))

```python
# 1. Unified 2D-AttnRes Read (Core sublayers [L/4, 3L/4); g_h=0 -> exact 0.0 step-0 identity)
h_in = attnres_2d_pool(q, vertical_blocks, h_carry=H_prev, gamma_h=g_h, center_ref=True)

# 2. 1-Line Contractive Write strictly at layer 3L/4 (+0 B KV, 0-param fixed analytic lambda)
lam = torch.linspace(0.25, 0.95, D, device=u_3l4.device, dtype=u_3l4.dtype)
H_next = rmsnorm_unweighted(lam * H_prev + rmsnorm_unweighted(u_3l4))
```

### Why `2D-AttnRes` vs. Original TR & 1D Vertical Loops

| Property | 1D Vertical Loop (`TML-d24 P=2/3`) | Original TR (Cai et al., 2026) | **`2D-AttnRes` / Core-Only Minimalist (Ours)** |
| :--- | :---: | :---: | :---: |
| **Cross-token deep-to-shallow carry** | No (resets each token) | Yes (dual `a/b` streams) | **Yes (unified 2D softmax pool)** |
| **Extra KV cache cost** | `+50%` to `+100%` (`1.5×–2.0×`) | `+0 B` (`1.0×`) | **`+0 B` (`1.0×`)** |
| **Minimum added params on 26.4B MoE** | N/A | Dual-stream gates across $2L$ | **`96–480 Bytes` (`24–120` scalars, `0`-param $\lambda$)** |
| **Separate dual residual stream (`r_a/r_b/s_b/dB`)** | No | Yes (all $2L$ sublayers) | **No (eliminated — one shared pool)** |
| **Active recurrence zone** | Core `[L/4, 3L/4]` (1D only) | `[0, L]` (readout interference) | **Core-Only `[L/4, 3L/4]` (pure reasoning)** |
| **Jacobi passes $1 \dots K{-}1$ compute** | N/A | `100%` of layers | **`50%` of layers (`[L/4, 3L/4]` Half-Model, exact)** |
| **Contractive multi-timescale forgetting ($\lambda$)** | No | No ($\lambda = 1$) | **Yes (`linspace(0.25, 0.95, D)`, `0` params)** |
| **Dense 4B gain over Std (`0.50B` val NLL)** | N/A | `-4.91 mnat` | **`-8.10 mnat` (`1.65×` Original TR)** |

---

## Experimental Results

### 0. Unified `Any-P` (`P = 1, 2, 3, 4`) Blackwell `B300` Frontier: One End-to-End Checkpoint Across All 28 Authoritative Cells

On `16× NVIDIA B300 SXM6` (`SM100`, Day-0 `vLLM`), **one single end-to-end unified `Any-P` checkpoint (`b300_wave6_anyp_nvfp4`, zero post-hoc souping)** serves every deployment loop budget `P = 1, 2, 3, 4` via `--loop-passes P` (`PF = 2`), using **`+0 B` extra KV cache** (`PIECEWISE` CUDAGraph APC carry stored inside unused Prelude `conv_state` padding channels) and a **`35.14 KB`** `attnres_2d_extra.pt` sidecar (`--ws-p1-only`: `ws_state` active strictly at `P=1`, exact `g_h_msg0 = 0` `Zero-ws` at `P = 2, 3, 4`, with Core SWA layers co-adapted while keeping `100%` of quantized MoE experts, Top-K routers, and Global Full-Attention layers `{5, 11, 17, 23}` bit-exact to `Stock`). Note: `eos` denotes accuracy over non-truncated EOS completions, `det` denotes deterministic tool-state pass rate on `τ²-bench v2`, and `Figure 2` Row 1 (`N = 198×4, 100×4, 100×4`) plots steady-state decode `tok/s` with problem-clustered `±1 SE` over unique prompts:

| Checkpoint (`19.0 GB` NVFP4, Paired Same-GPU `a1` GPU 0) | `P` | Decode `tok/s` | `TTFT_2k` | Comp Math (`1,040`) | BFCL v4 (`N=800`) | τ²-bench v2 (`N=278`) | SWE-bench (`N=155`) | **Agentic Mean** | GPQA (`131K`) | GraphWalks (`256K`) | MRCR 8n (`512K`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Untouched Official `Stock` (`TML-d24-varloop`) | `1` | `383.18` | `16.66 ms` | `74.71%` (`65.56%` AIME) | `35.75%` | `53.60%` | `51.61%` (`80/155`) | `46.99%` | `69.57%` | `20.20%` | `21.52%` |
| Untouched Official `Stock` (`TML-d24-varloop`) | `2` | `356.61` | `25.39 ms` | `88.08%` (`83.33%` AIME) | `46.25%` | `80.22%` | `74.84%` (`116/155`) | `67.10%` | `78.28%` | `55.51%` | `68.24%` |
| Untouched Official `Stock` (`TML-d24-varloop`) | `3` | `256.43` | `34.15 ms` | `90.10%` (`85.83%` AIME) | `45.62%` | `84.53%` | `76.13%` (`118/155`) | `68.76%` | `83.46%` | `62.24%` | `90.14%` |
| Untouched Official `Stock` (`TML-d24-varloop`) | `4` | `200.43` | `42.63 ms` | `90.96%` (`87.22%` AIME) | `44.12%` | `86.33%` | `74.19%` (`115/155`) | `68.21%` | `82.58%` | `65.24%` | `95.45%` |
| **`Wave-6 Clean Any-P` (`b300_wave6_anyp`, `35.14 KB`)** | `1` | **`372.18`** | **`31.39 ms`** | **`82.79%` (`76.39%` AIME, `+10.83%`)** | **`41.25%` (`+5.50%`)** | **`70.86%` (`+17.26%`)** | **`65.81%` (`+14.20%`)** | **`59.31%` (`+12.32%`)** | **`75.38%` (`+5.81%`)** | **`38.99%` (`+18.79%`)** | **`47.60%` (`+26.08%`)** |
| **`Wave-6 Clean Any-P` (`b300_wave6_anyp`, `35.14 KB`)** | `2` | **`337.11`** | **`44.66 ms`** | **`89.23%` (`84.72%` AIME, `+1.39%`)** | **`47.12%` (`> Stk` peak)** | **`83.81%` (`+3.59%`)** | **`75.48%` (`+0.64%`)** | **`68.81%` (`> Stk P=1..4`)** | **`81.94%` (`+3.66%`)** | **`55.81%` (`+0.30%`)** | `68.14%` (`68.48%` eos) |
| **`Wave-6 Clean Any-P` (`b300_wave6_anyp`, `35.14 KB`)** | `3` | **`242.28`** | **`62.53 ms`** | `89.23%` (`84.44%` AIME) | `43.88%` (`base=54.5%`) | **`85.97%` (`+1.44%`)** | **`74.84%` (`> Stk P=4`)** | `68.23%` | `82.07%` | `62.20%` (`62.36%` eos) | **`87.89%` (`400/400`)** |
| **`Wave-6 Clean Any-P` (`b300_wave6_anyp`, `35.14 KB`)** | `4` | **`189.72`** | **`80.18 ms`** | **`90.96%` (`86.94%` AIME)** | `42.12%` (`base=54.0%`) | `84.53%` (`85.97%` det) | **`74.84%` (`+0.65%`)** | `67.16%` | **`83.84%` (`> Stk` peak)** | `64.02%` (`64.50%` eos) | **`89.97%` (`400/400`)** |

---

### 1. Controlled H200 Per-`P` Specialist, Minimalist Cartridge (`96–480 B`) & Zero-Shot Science Ablations

All evaluations use exact autoregressive decoding (`n=8` samples/problem on competition math = `1,040` rollouts; `n=2` on MATH-500 = `1,000` rollouts; `n=4` on GPQA-Diamond = `792` rollouts) at `32,768` max tokens for math and `16,384` max tokens for GPQA-Diamond (`T=1.0, top_p=0.95, pp=0.0`).

<p align="center">
  <img src="assets/fig2_moe_pareto_and_ood.png" width="98%" alt="26.4B MoE KV Pareto and Zero-Shot OOD GPQA-Diamond" />
</p>

| Model Configuration (`TML-d24`, 26.4B MoE) | Added Params | KV Cache | AIME 24 | AIME 25 | AIME 26 | **AIME Mean** | AMC 23 | **Comp Pooled** | MATH-500 | **GPQA-Diamond** *(Zero-Shot OOD)* | Mean AIME Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock P=1` | `0` | `1.0×` | 73.75 | 62.08 | 64.58 | **66.81%** | 93.44 | **75.00%** | 96.30 | **52.78%** *(9,145t)* | 16,565 |
| `Matched Std SFT (P=1, 26M SFT)` | `0` | `1.0×` | 75.83 | 63.75 | 68.75 | **69.44%** | 95.94 | **77.60%** | 96.60 | **57.32%** *(8,234t)* | 14,802 |
| **`P=1 + 2D-AttnRes` (`26M SFT`)** | **`2,448` (`9.8 KB`)** | **`1.0×`** | **84.58** | **76.67** | **73.75** | **78.33%** | **98.44** | **84.52%** | **97.70** | **66.92%** *(7,587t)* | **13,385** |
| **`P=1 + 2D-AttnRes` (`55M SFT`)** | **`2,448` (`9.8 KB`)** | **`1.0×`** | **85.00** | **79.17** | **76.67** | **80.28%** | **98.44** | **85.87%** | **98.50** | — | **12,522** |
| **`Loop-2D P=1` (`120s = 480 B` Core-Only, 0-Retrain)** | **`120` (`480 B`)** | **`1.0×`** | **89.17** | **82.92** | **77.08** | **83.06%** | **98.12** | **87.69%** | — | — | **12,661** |
| **`Loop-2D P=1` (`120s = 480 B` Core-Only, `K=8` Tuned)** | **`120` (`480 B`)** | **`1.0×`** | **87.08** | **81.25** | **81.67** | **83.33%** | **98.44** | **87.98%** | — | — | **12,082** |
| **`Loop-2D P=1` (`2D P=3 → P=1` Cascade)** | **`2,448` (`9.8 KB`)** | **`1.0×`** | **88.75** | **82.92** | **79.58** | **83.75%** | **98.75** | **88.37%** | — | — | **12,421** |
| **`Loop-2D P=1` (`120s = 480 B` Core-Only `K=10`, Champion)** | **`120` (`480 B`)** | **`1.0×`** | **87.92** | **81.67** | **82.08** | **83.89%** | **98.12** | **88.27%** | — | — | **11,931** |
| `Stock P=2` | `0` | `1.5×` | 90.83 | 81.67 | 80.83 | **84.44%** | 99.38 | **89.04%** | 98.30 | 70.96% *(6,794t)* | 12,038 |
| **`Loop-2D P=2` (`24s = 96 B` `1×D` Core-Att, `PF=1`)** | **`24` (`96 B`)** | **`1.5×`** | **89.58** | **82.92** | **82.08** | **84.86%** | **99.38** | **89.33%** | — | — | **11,690** |
| `Matched Std SFT (P=2, 26M SFT)` | `0` | `1.5×` | 91.67 | 80.83 | 83.75 | **85.42%** | 100.00 | **89.90%** | — | — | 11,660 |
| **`Loop-2D P=2` (`168s = 672 B` Core-Only, `PF=1`, 0-Retrain)** | **`168` (`672 B`)** | **`1.5×`** | **92.50** | **84.58** | **81.67** | **86.25%** | **99.06** | **90.19%** | — | — | **11,255** |
| **`Loop-2D P=2` (Zero-`ws` Speed Grid, `98.2%` Stock TPS)** | **`4,728` (`18.9 KB`)** | **`1.5×`** | **92.50** | **84.17** | **82.50** | **86.39%** | **98.75** | **90.19%** | — | — | **11,546** |
| **`Loop-2D P=2` (Progressive 2D Cascade, Max-Acc)** | **`2,520` (`10.1 KB`)** | **`1.5×`** | **90.83** | **86.25** | **85.00** | **87.36%** | **100.00** | **91.25%** | — | — | **11,407** |
| `Stock P=3` | `0` | `2.0×` | 92.92 | 83.75 | 81.25 | **85.97%** | 100.00 | **90.29%** | 98.30 | 75.38% *(6,306t)* | 11,291 |
| **`Loop-2D P=3` (`36s = 144 B` `1×D`, `PF=1`, 0-Retrain)** | **`36` (`144 B`)** | **`2.0×`** | **92.50** | **85.42** | **84.17** | **87.36%** | **100.00** | **91.25%** | — | — | **11,004** |
| **`Loop-2D P=3` (`36s = 144 B` `1×D`, `PF=1` Tuned)** | **`36` (`144 B`)** | **`2.0×`** | **91.25** | **85.42** | **85.83** | **87.50%** | **100.00** | **91.35%** | — | — | **10,967** |
| **`Loop-2D P=3` (`168s = 672 B` Core-Only, `PF=1`)** | **`168` (`672 B`)** | **`2.0×`** | **92.92** | **86.67** | **84.17** | **87.92%** | **99.38** | **91.45%** | — | — | **11,004** |
| **`Loop-2D P=3` (`P=4 → P=3` Folded, Max-Acc)** | **`7,104` (`28.4 KB`)** | **`2.0×`** | **92.92** | **87.08** | **85.83** | **88.61%** | **100.00** | **92.12%** | — | **76.26%** *(6,153t)* | **10,954** |
| `Stock P=4` | `0` | `2.5×` | 93.33 | 85.83 | 85.00 | **88.06%** | 100.00 | **91.73%** | — | — | 10,998 |

---

### 2. Causal Wire-Cut Proof (`--carry-cut`: $H_t \leftarrow 0$ on Identical Weights)

<p align="center">
  <img src="assets/fig3_causal_wire_cut.png" width="96%" alt="Causal Wire-Cut Proof" />
</p>

| Exact Same `P=1 + 2D-AttnRes (26M SFT)` Weights | AIME 24 | AIME 25 | AIME 26 | **AIME Mean** | AMC 23 | **Comp Pooled** | **GPQA-Diamond** *(Zero-Shot OOD)* | Mean AIME / GPQA Tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2D-AttnRes` ON** (carry active) | 84.58% | 76.67% | 73.75% | **78.33%** | 98.44% | **84.52%** | **66.92%** | `13,385` / `7,587 tok` |
| **Wire-Cut OFF** (`--carry-cut`, carry ← 0) | 73.75% | 62.50% | 61.25% | **65.83%** | 91.56% | **73.75%** | **52.65%** | `16,664` / `9,154 tok` |
| **Causal Effect of Cutting Carry** | **−10.83%** | **−14.17%** | **−12.50%** | **−12.50%** | **−6.88%** | **−10.77%** | **−14.27%** *(z = −7.96)* | **`+3,279` / `+1,567 tok`** |

---

### 3. Dense `Qwen3-4B-Base` (`0.50B` Tokens): `1.65×` Original TR & Dead-Flat $K=4\to 8$ Stability

<p align="center">
  <img src="assets/fig4_dense_4b_scaling.png" width="98%" alt="Dense Qwen3-4B Scaling and K-Pass Convergence" />
</p>

| Method (`Qwen3-4B-Base`, `0.50B` Tokens) | Added Params | Val NLL (`s400`) | Val NLL (`s800`) | Val NLL (`s1200`) | Val NLL (`s1600`) | **Final NLL (`s1907`)** | **$\Delta$ vs Std** | **$K8 - K4$ Drift** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard Qwen3-4B` | `0` | 1.00582 | 0.99356 | 0.98330 | 0.97075 | **0.95603** | `0.00 mnat` | — |
| `Original TR` (Cai et al., 2026) | `2,776` | 1.00535 | 0.99205 | 0.98008 | 0.96606 | **0.95112** | `−4.91 mnat` | `+0.029 mnat` |
| **`2D-AttnRes` (Ours)** | **`189,956` (`0.0047%`)** | **1.00026** | **0.98686** | **0.97547** | **0.96255** | **0.94793** | **`−8.10 mnat` (`1.65×`)** | **`+0.076 mnat`** |

---

### 4. Mechanistic X-Ray & 28-Arm Surgical Knock-Out (`96–480 B` Core-Only Minimalist Reduction)

<p align="center">
  <img src="assets/fig5_mechanistic_anatomy.png" width="98%" alt="Mechanistic X-Ray of Trained 2D-AttnRes Weights" />
</p>

1. **Core-focused reading, Prelude & Postlude silence:** Across a 28-arm (`769,700` held-out tokens/arm) surgical knock-out, zeroing both Prelude `[0, L/4)` and Postlude `[3L/4, L)` gates changes NLL by `< 0.05 mnat`, enabling **Core-Only `[L/4, 3L/4]` Half-Model Jacobi** (`50%` of layers per Jacobi step, `+36%` training speed, `-34 GiB` VRAM).
2. **Zero-parameter analytic $\lambda$ spectrum:** Freezing $\lambda = \mathrm{linspace}(0.25, 0.95, D)$ (`0` trainable params) removes `2,304–6,912` parameters (`-94%` to `-97%` of all added scalars) with `-0.003 mnat` NLL change at `P=1` (`120` scalars = `480 B`) and `-0.056 mnat` at `P=3` (`36` scalars = `144 B`).
3. **Exact Prefill (`PF`) Parity with Native `Stock` TTFT:** Zero-`ws` `1×D` models (`P=2 24s`, `P=3 36s`) suffer **`0.00%` AIME loss at `PF = 1`** (`84.86%` at `PF=1` == `84.86%` at `PF=2`; `87.50%` at `PF=1` == `87.50%` at `PF=2`), matching untouched `Stock` single-pass prefill TTFT within `3.2–3.8 ms` (`64.1 ms` vs `60.9 ms` at `P=2`; `86.1 ms` vs `82.3 ms` at `P=3`) instead of incurring multi-pass Jacobi prefill overhead. Models with Pass-0 `ws_state` (`P=1 120s`) use `PF = 2` (`79.5 ms` TTFT).

---

### 5. Official Day-0 `vLLM` (`NVFP4 + MXFP8`, `B = 1`) Speed & Solve Latency on NVIDIA H200

All throughput and TTFT measurements below compare **untouched Official Day-0 `vLLM`** (`v0.35.0.dev0`, `19 GB` `NVFP4 + MXFP8` + `CUDAGraph`) against `Loop-2D` under identical `layer.blend` kernels and thermal-isolated `B = 1` execution (`+0 B` extra KV cache, **`64/64` exact greedy token parity**):

<p align="center">
  <img src="assets/fig6_inkling_cudagraph_speed.png" width="98%" alt="Official Day-0 vLLM B=1 Decode Speed and End-to-End AIME Solve Time on H200" />
</p>

| Configuration (`26.4B Inkling VarLoop`, Official Day-0 `vLLM`, `B = 1` on `H200`) | Added Params | `2048`-tok TTFT | Decode `TPS` (`gen_4096`) | **AIME 24/25/26** | **Comp Pooled** | **Mean Wall-Clock / AIME Problem** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock P=1` | `0 B` | `42.1 ms` | `368.1 tok/s` | `66.81%` | `75.00%` | `45.0 s` (`16,565 tok`) |
| **`Loop-2D P=1` (`2D P=3 → P=1` Cascade)** | **`9.8 KB`** | `79.5 ms` *(`PF=2`)* | **`321.8 tok/s` (`87.4%`)** | **`83.75%`** (`+16.94%`) | **`88.37%`** | **`38.6 s`** (`12,421 tok`, **`1.17×` faster**) |
| **`Loop-2D P=1` (`120s` Core-Only `K=10`, Champion)** | **`480 B`** | `79.5 ms` | **`323.4 tok/s` (`87.9%`)** | **`83.89%`** (`82.08` A26 > `Stock P=3`) | **`88.27%`** | **`36.9 s`** (`11,931 tok`, **`1.22×` faster**) |
| `Stock P=2` | `0 B` | `60.9 ms` | `230.6 tok/s` | `84.44%` | `89.04%` | `52.2 s` (`12,038 tok`) |
| **`Loop-2D P=2` (`24s` `1×D` Ultra-Min, `PF=1`)** | **`96 B`** | **`64.1 ms` (`95.0%` parity)** | **`226.5 tok/s` (`98.2%`)** | **`84.86%`** (`> Stock P=2`) | **`89.33%`** | **`51.6 s`** (`11,690 tok`) |
| **`Loop-2D P=2` (Zero-`ws` Speed Grid)** | **`18.9 KB`** | `64.1 ms` *(`PF=1`)* | **`226.5 tok/s` (`98.2%`)** | **`86.39%`** (**beats `Stock P=3`**) | **`90.19%`** | **`51.0 s`** (`11,546 tok`, **`1.33×` faster vs `Stock P=3`**) |
| **`Loop-2D P=2` (Progressive 2D Cascade, Max-Acc)** | **`10.1 KB`** | `98.4 ms` *(`PF=2`)* | **`216.5 tok/s` (`93.9%`)** | **`87.36%`** (**`100%` AMC 23**) | **`91.25%`** | **`52.7 s`** (`11,407 tok`, **`1.28×` faster vs `Stock P=3`**) |
| `Stock P=3` | `0 B` | `82.3 ms` | `166.8 tok/s` | `85.97%` | `90.29%` | `67.7 s` (`11,291 tok`) |
| **`Loop-2D P=3` (`36s` `1×D` Ultra-Min, `PF=1`)** | **`144 B`** | **`86.1 ms` (`95.6%` parity)** | **`165.6 tok/s` (`99.3%`)** | **`87.50%`** (**`100%` AMC 23**) | **`91.35%`** | **`66.2 s`** (`10,967 tok`, **`1.27×` faster vs `Stock P=4`**) |
| **`Loop-2D P=3` (`P=4 → P=3` Folded, Max-Acc)** | **`28.4 KB`** | `86.1 ms` *(`PF=1`)* | **`165.6 tok/s` (`99.3%`)** | **`88.61%`** (**beats `Stock P=4`**) | **`92.12%`** | **`66.1 s`** (`10,954 tok`, **`1.27×` faster vs `Stock P=4`**) |
| `Stock P=4` | `0 B` | `109.5 ms` | `130.9 tok/s` | `88.06%` | `91.73%` | `84.0 s` (`10,998 tok`) |

**Paired Same-GPU NVIDIA Blackwell `B300 SXM6` (`a1` GPU 0, 5-Trial Median, `SM100` + `FA4` + `CUDAGraph`, Day-0 `vLLM`, `+0 B` Extra KV Cache, `64/64` Exact Token Parity):**
- **`Stock` (`TML-d24-varloop`, `P = 1, 2, 3, 4`)**: Decode **`383.18` *(pre-EOS; `358.37` post-EOS `ignore_eos=True`)* / `356.61` / `256.43` / `200.43 tok/s`**, `2048`-tok TTFT **`16.66` / `25.39` / `34.15` / `42.63 ms`**.
- **Unified `Wave-6 Clean Any-P VarLoop-2D` (`35.14 KB` `extra.pt`, `PF = 2`, `Zero-ws` at `P >= 2`, `P = 1, 2, 3, 4`)**: Decode **`372.18` (`97.1%` of `Stock P=1`, `1.04×` faster than `Stock P=2`) / `337.11` (`94.5%` of `Stock P=2`, `1.31×` faster than `Stock P=3`) / `242.28` (`94.5%` of `Stock P=3`, `1.21×` faster than `Stock P=4`) / `189.72 tok/s` (`94.7%` of `Stock P=4`)**, `2048`-tok TTFT **`31.39` / `44.66` / `62.53` / `80.18 ms`** (`saved_prelude` skipping `L0..5` on pass 2).
- **Minimalist `1×D` Zero-`ws` Cartridges (`PF = 1`)**: `P = 2` (`96 B`) runs at **`328.6 tok/s`** (`27.6 ms` `TTFT_2k`); `P = 3` (`144 B`) runs at **`241.6 tok/s`** (`36.8 ms` `TTFT_2k`).
- **Single-Node `8× B300` FSDP2 Training (`--micro-seqs 2`, `RBA_FSDP_HOLD`)**: **`24.4k tok/s` (`5.4 s/step`)** on 26.4B `TML-d24` (`1.8×` faster than `2×8` H200).

---

## Quickstart & Usage

```bash
pip install -r requirements.txt && pip install -e .
bash REPRODUCE_BEST_PRACTICES.sh check

# (Optional) Materialize 52.1 GB sharded BF16 base weights from Official 19 GB NVFP4 TML-d24-varloop-research
# and download all 6 standard benchmarks (AIME 24/25/26, AMC 23, MATH-500, GPQA-Diamond):
PYTHONPATH=. python3 scripts/prepare_base_bf16.py --src-nvfp4 /path/to/TML-d24-varloop-research --out-bf16 /path/to/TML-d24-varloop-bf16
PYTHONPATH=. python3 scripts/prepare_benchmarks.py --out-dir /path/to/benchmarks

# Pack raw JSONL/Parquet math trajectories into memory-mapped .npy shards with benchmark decontamination:
PYTHONPATH=. python3 scripts/pack_sft_data.py \
  --input-jsonl raw_math.jsonl --out-dir packed_math_sft_55m \
  --tokenizer /path/to/TML-d24-varloop-bf16 --only-fitting \
  --decontaminate-bench-dir /path/to/benchmarks --decontaminate-gpqa /path/to/benchmarks/gpqa_diamond.jsonl

# Export any trained Loop-2D checkpoint into a 96 B / 144 B / 480 B / 672 B Core-Only Minimalist checkpoint:
PYTHONPATH=. python3 scripts/export_surgical_minimal.py \
  --src-ckpt runs/pareto_p4_to_p3_grid/ckpt_step170 \
  --out-ckpt runs/surgical_p3_36s --preset p3_36s

# Audit & generate SHA256 checkpoint provenance manifest (and optional ModelScope release upload):
PYTHONPATH=. python3 scripts/package_checkpoints.py --runs-dir runs --out-manifest provenance.json

# Run Official Day-0 vLLM minimal & full-grid benchmarks (or see REPRODUCE_BEST_PRACTICES.sh):
python3 scripts/bench_vllm_minimal.py --model /path/to/nvfp4_ckpt --tag ultramini_p3_36s_pf1 --num-passes 3 --minimal-plugin --prefill-passes 1 --out-json speed_min.json
python3 scripts/generate_figures.py --out-dir assets
```

See [`REPRODUCE_BEST_PRACTICES.sh`](REPRODUCE_BEST_PRACTICES.sh), [`RECIPES.md`](RECIPES.md), and [`BLOG_ZH.md`](BLOG_ZH.md) for complete training recipes, ablations, and engineering best practices.

## Acknowledgments

Built on top of and inspired by **Thinking Machines Lab's `TML-d24-varloop-research`**, **Temporal Residuals** (Cai et al., 2026), **Qwen3-4B-Base**, and **[DAGroup-PKU/ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)**.

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
