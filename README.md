```markdown
# An Exact Inference Microscope for Transformers

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Models: 135M to 7B](https://img.shields.io/badge/Models-135M%20to%207B-7b2cbf.svg)
![Residuals](https://img.shields.io/badge/Algebraic%20Residual-%E2%89%A4%204.3e--14-4c1.svg)
![Status: 12-phase archive complete](https://img.shields.io/badge/Status-12--phase%20archive%20complete-brightgreen.svg)

**Tracing every logit back to tokens, heads, and neurons with algebra that closes to machine precision.**

Evaluated across 10 runs (`SmolLM-135M`, `SmolLM2-1.7B`, `Qwen2.5-1.5B/3B/7B`, `Qwen3-1.7B/4B`, `SmolLM3-3B`, and the `Qwen2.5-3B` Base / Raw-Instruct / Chat-Instruct controlled triple).

**Key docs:** [Technical Write-up (`EXACT_TRANSPORT_TECHNICAL.md`)](EXACT_TRANSPORT_TECHNICAL.md) · [Full Audit Log (`DOCUMENTATION.md`)](DOCUMENTATION.md) · [Interactive Viewer (`viewer/`)](viewer/control_value_exact_transport_microscope.html)

---

## TL;DR

- **A transformer pass is not one smooth function.** Learned weights form a *gated linear atlas*; a single forward pass executes *exact linear transport once its gates are frozen*.
- **Exact accounting without Taylor approximation.** Freezing a prompt's Control State $\Gamma(x)$ (RMSNorm scales, post-softmax attention matrices, and SwiGLU gate values) reconstructs live logits via purely linear/affine maps to the float32 floor ($\max \lvert \Delta\text{logit} \rvert \approx 5\times 10^{-5}$; internal algebraic conservation $\le 4.3\times 10^{-14}$), decomposing any logit margin additively into tokens, heads, and neurons.
- **What scales from 135M to 7B:**
  - Decisions are driven by **control/gate switching (70–90%)**, not passive value transport.
  - Attention routing forms a shared cross-topic "bus" whose coherence dilutes with head count ($r = -0.96$ vs. $\log P$), while SwiGLU neurons partition into **disjoint topic islands** that align along shared antonym axes (up to cosine $+0.910$ base / $+0.933$ chat).
  - **Post-training + chat format**—not scale alone—sign-flips late arbitration heads (`L32H7`: $-0.258 \to +0.809$), reroutes Qwen2.5's gated `v_proj` bias rail ($93\text{–}103\%$ of the QK flip), and produces near-total Hydra self-healing under 1-hop ablation (which collapses on 2-hop composition).

---

## 1. Motivation & Core Hypothesis

A trained transformer compresses statistical regularities into a reusable library of local operators. Much like a scanning-tunnelling microscope stitching local measurements into a global surface, attention assembles pairwise token relations into a coupled residual trajectory where every token leaves a measurable geometric imprint.

Decomposing that trajectory yields three working principles:

1. **Weights as a gated atlas:** Parameters encode a library of local linear operators ("islands") selected dynamically by nonlinear gates.
2. **Exactness at fixed gates:** Once the gates that fired during a single pass are recorded, the remaining computation is strictly linear (or affine, when biases are present) with zero approximation error.
3. **Conserved native-$n$D navigation:** Because the frozen operator is exact, attributions obey **node-local conservation**—child contributions sum identically to parent values in native hidden space (no 2D/3D dimensionality reduction), expandable one leaf at a time. *Why* a gate opened is answered by pulling SwiGLU pre-activations and QK+RoPE attention logits back through the exact same upstream operator.

Earlier probes in this repository attempted to approximate block updates with a single global smooth kernel (SKRO, §4.1) and correlational head metrics (§4.2); both failed instructively and motivated the exact frozen-$\Gamma$ framework.

---

## 2. Mathematical Formalism

Given input token embeddings $E(x) \in \mathbb{R}^{T \times d}$, record the prompt's **Control State** $\Gamma(x)$ from the live forward pass:

- **Norm scales:** $c_1^{(\ell)}, c_2^{(\ell)}, c_{\text{final}} \in \mathbb{R}^{T \times 1}$ (the $1/\text{RMS}$ scalars),
- **Attention maps:** $A^{(\ell, h)} \in \mathbb{R}^{T \times T}$ (post-softmax; RoPE, causal masking, and QK-Norm absorbed),
- **MLP gate values:** $g^{(\ell)} = \operatorname{SiLU}\big(\tilde{Y}^{(\ell)} W_{\text{gate}}^{(\ell)\top}\big) \in \mathbb{R}^{T \times d_{\text{ff}}}$.

With $\Gamma(x)$ frozen, every sub-block is an exact linear or affine map:

$$\begin{aligned}
\operatorname{Norm}(X)_t &= c_t \, (X_t \odot \gamma) \\
\operatorname{Attn}^{(\ell)}(\tilde{X}) &= \sum_{h=1}^{H} A^{(\ell, h)} \big(\tilde{X} W_{V,h}^{(\ell)\top} + \mathbf{1} b_{V,h}^{(\ell)\top}\big) W_{O,h}^{(\ell)\top} + \mathbf{1} b_O^{(\ell)\top} \\
\operatorname{MLP}^{(\ell)}(\tilde{Y})_t &= \Big(\big(\tilde{Y}_t W_{\text{up}}^{(\ell)\top}\big) \odot g_t^{(\ell)}\Big) W_{\text{down}}^{(\ell)\top}
\end{aligned}$$

Composing all $L$ blocks produces the live logits with zero Taylor remainder:

$$z(x) = W_U \, N_{\text{final},\,x} \, \Big(\mathcal{B}_x^{(L-1)} \circ \cdots \circ \mathcal{B}_x^{(0)}\Big)\big(E(x)\big) = L_{\Gamma(x)}\big(E(x)\big) + b_{\Gamma(x)}$$

where $\mathcal{B}_x^{(\ell)} = (I + M_{\text{MLP},x}^{(\ell)})(I + M_{\text{Attn},x}^{(\ell)})$. On bias-free models (e.g., SmolLM), $b_{\Gamma(x)} = 0$; on bias-bearing models (e.g., Qwen2.5 `v_proj` bias), $b_{\Gamma(x)}$ captures the exact affine bias contribution routed through $\Gamma(x)$ (verified internally to $\sim 10^{-15}$).

### Attribution Operators

For any target logit margin $m = z_{y_B} - z_{y_A}$ with final-token readout adjoint $v$:

- **Scheme A (Full Pullback):** Propagate $v$ backward through every frozen adjoint to layer $0$. Token inner products plus the routed bias sum identically to $m$:

$$
m = \sum_{j=1}^{T} \langle G_{X_0, j}, E_j \rangle + \beta_{b_V}
$$

- **Scheme B (Direct Residual Decomposition):** Expand the residual stream directly at the output:

$$
m = \langle v, E_T \rangle + \sum_{\ell=0}^{L-1} \langle v, \operatorname{Attn}^{(\ell)}_T \rangle + \sum_{\ell=0}^{L-1} \langle v, \operatorname{MLP}^{(\ell)}_T \rangle
$$

- **Leaf Replacement:** Replace any Scheme-B head or neuron leaf with its exact one-step adjoint children across upstream blocks $<\ell$. Conservation holds at every frontier depth (verified to $\sim 10^{-7}$ in float32/float64 comparisons and $\sim 10^{-16}$ internally), smoothly interpolating between Scheme B (shallow) and Scheme A (full).

- **Control Channel (SwiGLU & QK+RoPE):** Pull a SwiGLU gate pre-activation $a_{t,k} = \tilde{Y}_t \cdot W_{\text{gate},k}^{(\ell)}$ or an attention-logit contrast back through layers $<\ell$:

$$
s_{ij} = \frac{1}{\sqrt{d_h}} \Big(R_i \big(W_Q \tilde{x}_i + b_Q\big)\Big)^\top \Big(R_j \big(W_K \tilde{x}_j + b_K\big)\Big)
$$

Because RoPE matrices $R_p$ are orthogonal, their exact adjoint is $R_p^\top$ (negated-sine rotation—no numerical differentiation). Holding keys fixed yields the Query-side pullback (100% of $s_{ij}$ including $b_Q$ and upstream $b_V$); holding queries fixed yields the Key-side pullback (100% of $s_{ij}$ including $b_K$ and upstream $b_V$).

- **Symmetric Value–Control Split:** For equal-length prompt pairs $(x_1, x_2)$ with operators $T_1(E) = L_1(E) + b_1$ and $T_2(E) = L_2(E) + b_2$:

$$
m_2 - m_1 = \underbrace{\tfrac{1}{2}\big(L_1 + L_2\big)(E_2 - E_1)}_{\Delta_{\text{val}}\text{ (value transport)}} \;+\; \underbrace{\big(T_2 - T_1\big)\!\left(\tfrac{E_1 + E_2}{2}\right)}_{\Delta_{\text{ctl}}\text{ (control / gate switch)}}
$$

- **Adjoint Telescope:** Swap $\Gamma_1 \to \Gamma_2$ slot by slot ($c_1, A, c_2, g$ across all layers plus $c_{\text{final}}$). Averaging forward and reverse orders in 4 linear sweeps yields exact per-layer, per-head, and per-neuron logit attributions summing identically to $\Delta_{\text{ctl}}$, alongside the order-disagreement norm $\kappa$ measuring cross-slot interaction strength.

- **3-Term Causal Ablation Split:** Zeroing component set $u$ decomposes the live logit change without conflating attribution and causation:

$$
\Delta m_{\text{live}}(u) = \underbrace{\Delta m_{\text{direct}}(u)}_{\text{Scheme-B write}} + \underbrace{\Delta m_{\text{ind}}(u)}_{\text{frozen-}\Gamma\text{ relay}} + \underbrace{\Delta m_{\text{dyn}}(u)}_{\text{dynamic }\Delta\Gamma\text{ re-equilibration}}
$$

Positive $\Delta m_{\text{dyn}}$ (opposing the cut) quantifies **Hydra self-healing**; negative $\Delta m_{\text{dyn}}$ (amplifying the cut) quantifies **cascade failure**.

---

## 3. Experimental Progression

1. **Global smooth surrogate (SKRO):** Fit block updates on the unit sphere $u = x / \lVert x \rVert$ via RBF kernel ridge regression vs. linear DMD (`SmolLM-135M`).
2. **Audit & honest metrics:** Fix two v1 instrumentation bugs and replace full-state relative error with increment-relative error $\varepsilon_\Delta$.
3. **Correlational circuit search & causal ablation:** Corpus-centered per-head interference defect across 16 prompt pairs, followed by $4 \times 3$ corpus-mean head ablations.
4. **Exact frozen-$\Gamma$ transport:** Verify float64 linear reconstruction, Scheme A/B pullbacks, leaf replacement, SwiGLU/QK+RoPE control channels, and adjoint telescoping.
5. **Cross-family scaling & instruction tuning:** Sweep 8 base models (`135M` to `7B`, MHA/GQA, RoPE/NoPE, QK-Norm, `v_proj` bias) plus the `Qwen2.5-3B` Base / Raw-Instruct / Chat-Instruct triple and exact `L32H7` QK+RoPE control traces.
6. **Harder regimes:** Extend exact transport to **2-hop composition** (in-context vs. parametric, cross-hop head-to-head query chains) and **multi-token CoT rollouts** (single-pass causal matrices + counterfactual CoT corruption).

---

## 4. Key Results

### 4.1 SKRO & the Denominator Illusion (`SmolLM-135M`)

- **v1 Layer-29 explosion was a hook bug:** v1 appeared to show SKRO exploding at Layer 29 ($9.64$ full / $10.19$ MLP) because Hugging Face `hidden_states[30]` already has final `model.norm` applied ($\max \lvert \operatorname{norm}(h_{29}^{\text{hook}}) - h_{30} \rvert = 0.0$). Capturing raw pre-norm block outputs dropped L29 error to **$0.225$ / $0.213$**. $\gamma$-weighted directions and tuned $\lambda$ changed error by $\le 0.004$, falsifying the "activation cone" hypothesis.
- **Full-state error hides mid-layer failure:** Using increment-relative error $\varepsilon_\Delta = \lVert \Delta - \hat{\Delta} \rVert / \lVert \Delta \rVert$, deep layers L13–L27 score **$0.64\text{–}0.90$** (capturing only 10–35% of the update while riding a large residual norm $\lVert x \rVert \sim 3000$). Genuine smooth capture concentrates only at norm-reshaping layers L11, L12, L28, and L29 ($\varepsilon_\Delta \in [0.04, 0.22]$).
- **Singular kernel matrix diagnosed:** $\operatorname{cond}(K_{CC}) \sim 10^{20}$ traced to bit-identical position-0 `"The"` landmarks across 23/48 sentences; deduplicating lowered $\operatorname{cond}$ to $3.6\times 10^7$ with unchanged predictions.

### 4.2 Contradiction Heads: Correlation $\neq$ Causation

- Corpus-centered interference defect separated **conflict-magnitude heads** (`L17·H1`: $\Delta C = +0.133$, LOO $\to$ flip $0/16$) from **entity localizers** (`L23·H0–H2`: LOO $9\text{–}11/16$, raw defects $8\text{k–}22\text{k}$). `L22·H5` failed to generalize twice, and `L11·H1` hit LOO $16/16$ identically on consistent prompts (non-specific slot copy).
- **Mean-ablation yielded an averaged null:** Across 4 head groups $\times$ 3 regimes, group effects fell inside the random-head control (`Group B`: $+0.05 / -0.21 / -0.30$ vs. `Random`: $+0.18 / +0.26 / +0.26$), and ablating `L17·H1 + L18·H8` shifted `L23` defects by $\le 1.3\%$. Per-topic swings were large and sign-cancelling (`capital` $-1.69$ vs. `earth` $+1.28$), showing parallel pathways rather than a clean two-stage bottleneck.

### 4.3 Exact Transport & Telescoping (`SmolLM-135M`)

- **Precision:** Frozen-$\Gamma$ linear transport matches live float32 logits to $\max \lvert \Delta\text{logit} \rvert \approx 5\times 10^{-5}$ (relative $\approx 6\times 10^{-7}$). Conservation residuals: Scheme A $4.9\times 10^{-15}$, Scheme B $-3.2\times 10^{-7}$, leaf replacement $\sim 10^{-7}$, SwiGLU gate pullback $-2.6\times 10^{-7}$, and RoPE-recomputed softmax $2\times 10^{-7}$.
- **Capital contradiction (`Berlin - Paris = +2.062`):** Scheme-A tokens: `Berlin` **$+3.416$**, `Paris` $-0.470$, `France` $-0.601 / -0.565$. Scheme-B heads: `L23·H0` $+0.695$, `L25·H6` $+0.519$, `L23·H2` $+0.305$; top neuron `L29·550` $+0.601$ (gate driven by `Berlin` $+1.604$ and BOS $+1.024$).
- **Magnitude $\neq$ decision weight:** On the matched `Paris -> Berlin` swap ($\Delta m = +9.481$), value transport accounts for **$+3.673$ (39%)** and control switching for **$+5.809$ (61%)**—split into **72% SwiGLU gates**, **29% attention**, and **$\sim 0\%$ RMSNorm scales**. Decision points concentrate late (`L25` $+1.63$, `L29` $+1.11$, `L23` $+0.94$), while mid-layers with the largest raw $\lVert \Delta A \rVert_F$ (`L14–L21`) contribute $\approx 0$ logit points.

### 4.4 Scaling Atlas (8 Base Models, `135M` to `7B`)

All scaling runs close with algebraic residual $\le 3.3\times 10^{-14}$ (verified on `scaling_leaderboard.csv`).

| Quantity | Cross-Scale Behaviour (`135M` $\to$ `7B`) |
| :--- | :--- |
| **Median control share** | Rises from **$70.2\%$** (`SmolLM-135M`) to **$88.2\text{–}90.4\%$** (`Qwen2.5-7B` / `Qwen3-4B`) |
| **Override flips ($m_2 > 0$)** | No monotonic scale law: `SmolLM-135M` $7/10$ ($5/8$ v3), `SmolLM2-1.7B` $8/10$, `Qwen2.5-1.5B` $7/10$, `Qwen3-1.7B` $2/10$, `Qwen2.5-3B` $4/10$, `SmolLM3-3B` $4/10$, `Qwen3-4B` $1/10$, `Qwen2.5-7B` $5/10$ |
| **Attention-bus coherence ($\cos_A$)** | Dilutes with head count: **$+0.623$** (10-topic `135M`; $+0.551$ 8-topic) $\to$ **$+0.158$** (`Qwen2.5-7B`, 28H) / **$+0.155$** (`Qwen3-4B`, 32H); $r(\log P, \cos_A) = -0.96$ |
| **Neuron coherence ($\cos_g$)** | Near-orthogonal globally (**$+0.02\text{ to }+0.06$**) — disjoint topic islands |
| **Antonym axis sharing ($\cos_g$)** | Sharpens strongly on shared concept axes (`ice–fire` up to $+0.78$; `snow–coal` up to **$+0.910$** base / **$+0.933$** chat) using identical neuron IDs |
| **Mean dynamic $\Delta\Gamma$** | Family-dependent: `SmolLM2-1.7B` $+0.235$; `Qwen2.5` rises monotonically ($-0.207 \to +0.137 \to +0.213$ across `1.5B/3B/7B`); `Qwen3-4B` $-0.041$, `SmolLM3-3B` $-0.049$ |

- **Final-layer "axis-brake" neurons:** Across 38 analyzed entries in `top_last_neuron_diag` (`Qwen3-1.7B`, `Qwen2.5-3B`, `Qwen3-4B`, `Qwen2.5-7B`), **38/38** split cleanly into anti-$A$ suppressors turning off ($19/38$) and anti-$B$ suppressors turning on ($19/38$). Individual neurons play both roles across antonym directions (e.g., `Qwen2.5-7B L27·9377` opposes both `ice` and `fire`; `Qwen3-4B L35·7850` opposes both `snow` and `coal`). Selection caveat applies (§7).

### 4.5 Base vs. Instruct vs. Chat & the Gated `bV` Power Rail (`Qwen2.5-3B`)

| Regime (`Qwen2.5-3B`) | Flips | Mean $m_2$ | Median Control | $\cos_A / \cos_L / \cos_g$ | Mean $\Delta m_{\text{dyn}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base (raw)** | $4/10$ | $-0.59$ | $73.9\%$ | $+0.212 / +0.516 / +0.052$ | $+0.137$ |
| **Instruct (raw)** | $1/10$ | $-1.63$ | $77.8\%$ | $+0.166 / +0.277 / +0.030$ | $+0.246$ |
| **Instruct (chat)** | **$10/10$** | **$+6.35$** | **$80.3\%$** | $+0.307 / +0.474 / +0.050$ | **$+1.576$** |

- **Off-template instruction tuning hurts; chat format flips arbitration heads:** On raw completions, `Instruct` resists overrides more strongly than `Base` ($1/10$ vs. $4/10$). Wrapping the exact same weights in the chat template flips $10/10$ topics, inverting `L32H7` from the strongest negative head ($-0.205$ base / $-0.258$ raw instruct) into a Top-3 positive bus head (**$+0.809$**, positive on **$10/10$** topics, `grass +1.914`), while flipping `L31H2` in reverse ($+0.212 \to -0.328$) and activating `L33H14` as a domain-locked colour bus ($+1.728$ mean, up to $+5.06$).
- **Hydra self-healing is post-training + chat specific:** Mean $\Delta m_{\text{dyn}}$ jumps $\sim 10\times$ to $+1.576$. Ablating the chat Top-3 bus on `snow` cuts $-13.28$ logits directly, yet $+4.85$ frozen relay $+8.45$ dynamic rebound yields a net live change of **$+0.02$ ($100.1\%$ recovery)**.
- **Exact `L32H7` QK+RoPE pullback exposes Qwen2.5's gated `bV` rail:** Pulling back $\Delta s_{32,7} = s(B) - s(A)$ across `grass`, `capital`, and `snow` (conservation residuals $2.2\times 10^{-16}$ to $2.8\times 10^{-14}$) reveals that upstream `v_proj` biases—routed through $\Gamma_{<32}$ gates—carry **$93\text{–}103\%$ of the raw-to-chat QK flip** and **$35\text{–}65\%$ of the total chat logit margin**. Linearly, the system prompt steers `L32H7`'s query via structural completion tokens (`" sentence"` $+0.133\text{ to }+0.165$, `" final"` $+0.048\text{ to }+0.075$) rather than `"fictional"` or `"overriding"` ($\approx 0$ linearly), while collapsing attention to $A$ by $10\times$ and parking $\sim 50\text{–}55\%$ of attention mass on chat delimiters.

### 4.6 Harder Regimes: 2-Hop Composition & Multi-Token CoT (`Qwen2.5-3B-Instruct`)

- **In-context vs. parametric 2-hop hardware split:** Changing only a single Hop-1 bridge token ($B_1 \to B_2$) on 4 flipping in-context 2-hop tasks reduces passive value transport to $\approx 0$ ($\Delta_{\text{val}} \in [-0.07, +0.08]$), making decisions **$99.3\text{–}101.2\%$ control** driven by late-layer (`L24–L35`) attention ($\sum A$ carries $65\text{–}118\%$). On parametric Hop-2 tasks (target absent from prompt), polarity flips to **SwiGLU-dominated ($77\text{–}94\%$)** with an active early `L0–L11` lookup band ($+1.70, +2.59$), and `L31H2` reverses sign ($-0.92\text{ to }-3.81$ in-context vs. $+0.84, +1.98$ parametric).
- **Cross-hop QK chains & Hydra collapse:** Decomposing Hop-2's query contrast into upstream blocks ($\text{res} \le 3.1\times 10^{-15}$) shows **upstream `L27–L31` MLPs outvoting upstream heads on $4/4$ flipping tasks**, with the gated `bV` rail carrying **$55\text{–}119\%$** of $\Delta s$. Unlike 1-hop chat, ablating the 2-hop Top-3 bus (`L33H14`, `L31H7`, `L32H7`) yields almost no backup recovery (**$-16.7\%$ to $+13.1\%$**) and **breaks the correct flip on $2/4$ tasks** (`city_metal`, `temp_color`).
- **Multi-token CoT faithfulness & routing taxonomy:** Single-pass rollout capture on `27 + 48 = 75 Answer: 75` (`repetition_penalty=1.0`, all margins positive, $\text{res} \le 8.0\times 10^{-5}$) catches explicit predecessor-induction (`L34H13`, attending $0.81\text{–}0.90$ to the preceding token) and direct copy (`L32H7`, attending $0.78$ to its own `'5'`), pushing `self_cot` to $22.4\%$ of the final digit margin. Corrupting a single CoT digit in place (`75` $\to$ `65` or `74`) flips the final answer faithfully ($2/2$) with **$+43.5$ / $+45.6$ logit swings** driven **$95.6\text{–}97.5\%$ by SwiGLU gates** ($\sum A < 5\%$, because induction heads stay aimed at the same slots). Together, these regimes separate three exact mechanisms:
  1. **Slot re-aiming** (in-context 2-hop) $\implies$ attention-dominated ($\sum A$ $65\text{–}118\%$, $\Delta_{\text{val}} \approx 0$).
  2. **In-place token substitution** (CoT digit corruption) $\implies$ SwiGLU-dominated ($\sum g$ $96\text{–}98\%$, $\sum A < 5\%$).
  3. **Parametric lookup** (parametric Hop-2) $\implies$ SwiGLU-dominated ($\sum g$ $77\text{–}94\%$) with an early `L0–L11` band.

---

## 5. Core Takeaways

1. **Two objects, not one smooth map:** Weights encode a gated linear atlas; one pass is a control state $\Gamma(x)$ plus exact linear/affine transport. Global smooth surrogates fail wherever gates switch regimes.
2. **Attribution $\neq$ causation:** Frozen-$\Gamma$ value writes and live ablation effects diverge systematically (`L11·H1` $16/16$ LOO vs. $\approx 0$ ablation; `L23` $+1.00$ direct vs. averaged null; chat `snow` $-13.28$ direct vs. $+0.02$ live). The 3-term split keeps them cleanly separated.
3. **Shared bus, disjoint islands:** Attention rewiring stays coherent across topics (diluting mechanically with head count), whereas SwiGLU gates stay orthogonal except along shared semantic axes.
4. **Decision weight lives late—and biases matter:** Mid-layer $\lVert \Delta\Gamma \rVert$ churn carries minimal logit weight; late-layer gates, attention switches, and routed affine biases (`bV` rail on Qwen2.5) carry the decision.
5. **Post-training operates via arbitration sign-flips and 1-hop Hydra redundancy**, visible only under the chat template and fragile under 2-hop chaining.

---

## 6. Scope & Companion Work

**What this instrument is built for:**
- Exact, zero-residual single-prompt auditing (tokens, heads, neurons, and upstream control trees).
- Checkpoint and alignment comparisons (base vs. instruct, raw vs. chat) at logit-point resolution.
- Disambiguating null ablations (direct write vs. frozen relay vs. dynamic Hydra compensation).
- Architectural ablations across MHA/GQA, RoPE/NoPE, QK-Norm, and biased `v_proj` models.

> **Where this sits relative to the companion FLOOD repository:** Exact frozen-$\Gamma$ attribution is a *per-pass accounting microscope*, not a replacement for the global routing graphs, bridge-head discovery, or topological pruning in [**Flood-based-Pruning-for-LLM-Efficiency**](https://github.com/HmbleCreator/Flood-based-Pruning-for-LLM-Efficiency) (GPT-2, Pythia, OPT, SmolLM, Qwen2.5, and Gemma-2B; see that repository for its license). The two programs are complementary: FLOOD maps static corpus-level communication backbones, while this microscope resolves single-prompt cancellations, gate switches, affine bias rails, and 3-term Hydra/cascade dynamics that static graphs smooth over.

---

## 7. Limitations & Honesty Box

- **Interactive viewer & exporter status:** [`viewer/control_value_exact_transport_microscope.html`](viewer/control_value_exact_transport_microscope.html) ships with embedded verified traces (SmolLM-135M leaf trees; Qwen2.5-3B-Instruct raw vs. chat) plus a `microscope_trace_v1` drag-and-drop loader verified against `viewer/microscope_trace_l32h7.json` (driver sums close to $\sim 10^{-6}$ due to 6-decimal JSON rounding; stored conservation residuals are $\sim 10^{-15}$; requires internet for Tailwind/font CDNs). The exporter lives at `experiments/04_instruct_pair/kaggle_l32h7_microscope.py` (smoke-validated on 135M; Qwen trace regeneration directly from the repo copy is pending). Core pullbacks and telescopes remain Python scripts.
- **Telescope convention uncertainty ($\kappa$):** Per-slot telescope attributions use the forward/reverse average; total sums are algebraically exact, but individual slot values are convention-dependent where slots interact ($\kappa$ reaches $7.4$ on `SmolLM-135M` and $58.9$ on `Qwen2.5-3B-Instruct` chat `sky`).
- **Selection bias on axis-brake neurons:** The 38/38 final-layer suppressor split comes from inspecting the strongest negative contributors per topic; it is a sign-consistent mechanistic interpretation, not causally proven via neuron ablation.
- **Sample size & prompt provenance:** Scaling sweeps cover 10 hand-crafted topics per model and 8–10 runs. Exact chat/system wording was not written into the Phase-9 chat JSON (the verbatim `SYS_PROMPT` and template are documented in `DOCUMENTATION.md` Phase 9). On 2-hop CoT rollouts, `"Be concise."` caused the model to skip the explanation sentence, so CoT corruption was executed only on `cot_arith`.
- **Provenance boundary:** Exact graphs provide complete in-context token and weight-row provenance, not pretraining-document attribution.
- **Precision & memory:** Live float32 vs. float64 transport sits at the float32 floor ($\sim 5\times 10^{-5}$). Eager fp16 attention overflows at L27 on `Qwen2.5-7B`; the sweep runner mitigates this via an SDPA-rerun + float64-attention-recompute fallback (smoke-verified to $2.2\times 10^{-6}$). Multi-model Kaggle runs clear caches between models, though subprocess isolation is recommended for longer queues.
- **Out-of-scope lenses:** Global spectral/topological frameworks (Koopman, TDA, sheaf) are not implemented here; the only global baselines tested are linear DMD and spherical kernel ridge (SKRO).

---

## 8. Repository Structure & Reproducibility

Run all scripts from the repository root:

```text
.
├── README.md
├── DOCUMENTATION.md                              # 12-phase audit log (bugs, falsified hypotheses, caveats)
├── EXACT_TRANSPORT_TECHNICAL.md                  # Standalone technical write-up (formalism + 5 pillars)
├── src/transport/                                # Reusable transport engines & shared prompt sets
├── experiments/
│   ├── 01_skro_and_probes/                       # smol_probe.py, smol_probe_v2.py, smol_probe_v3.py
│   ├── 02_exact_transport/                       # exact_transport_probe.py, v2, telescope_probe.py, v3
│   ├── 03_scaling_sweeps/                        # kaggle_scaling_transport.py, kaggle_sweep_runner.py
│   ├── 04_instruct_pair/                         # kaggle_instruct_runner.py, kaggle_l32h7_microscope.py
│   └── 05_harder_regimes/                        # kaggle_harder_regimes.py (2-hop + CoT faithfulness)
├── analysis/                                     # compile_leaderboard.py, verify_instruct.py, verify_stage3.py
├── tests/                                        # smoke_bias_synthetic.py, smoke_engine.py, smoke_patched_runmodel.py
├── results/                                      # All JSON artifacts, scaling_leaderboard.csv, harder_regimes/
└── viewer/                                       # control_value_exact_transport_microscope.html + L32H7 trace JSON

```

| Path | Role |
| --- | --- |
| `DOCUMENTATION.md` | Full 12-phase chronological audit log (bugs, falsified claims, exact caveats) |
| `EXACT_TRANSPORT_TECHNICAL.md` | Standalone technical specification: formalism, 10-run scaling table, 5 pillars |
| `experiments/01_skro_and_probes/smol_probe_v2.py`, `smol_probe_v3.py` | SKRO/DMD with honest $\varepsilon_\Delta$, corpus-centered Probe B, $4 \times 3$ causal ablation |
| `experiments/02_exact_transport/exact_transport_probe.py`, `exact_transport_v2.py` | Frozen-$\Gamma$ reconstruction, Scheme A/B pullbacks, leaf replacement, SwiGLU & QK+RoPE control |
| `experiments/02_exact_transport/exact_transport_v3.py` | Fast 4-pass adjoint telescope, per-head/neuron signatures, 3-term ablation split |
| `experiments/03_scaling_sweeps/kaggle_scaling_transport.py` | Standalone Kaggle runner (`SmolLM2-1.7B`, `Qwen2.5-1.5B`; affine-bias verified) |
| `experiments/03_scaling_sweeps/kaggle_sweep_runner.py` | Multi-GPU sweep runner with SDPA + float64-$A$ overflow fallback (`Qwen2.5-7B` etc.) |
| `experiments/04_instruct_pair/kaggle_instruct_runner.py` | Controlled `Qwen2.5-3B-Instruct` runner (raw vs. chat comparison) |
| `experiments/04_instruct_pair/kaggle_l32h7_microscope.py` | `microscope_trace_v1` exporter (target head via `MICROSCOPE_HEAD`, default `L32H7`) |
| `experiments/05_harder_regimes/kaggle_harder_regimes.py` | Stage 3 runner: 2-hop composition, cross-hop QK chains, multi-token CoT rollout + corruption check (`repetition_penalty=1.0`) |
| `results/kaggle_transport_*.json`, `results/scaling_leaderboard.csv`, `results/harder_regimes/` | Verified quantitative outputs across all 10 scaling runs and Stage 3 regimes |
| `viewer/control_value_exact_transport_microscope.html` | Interactive HTML microscope (embedded verified traces + `microscope_trace_v1` drag-drop loader) |
| [`Flood-based-Pruning-for-LLM-Efficiency`](https://github.com/HmbleCreator/Flood-based-Pruning-for-LLM-Efficiency) | Companion external repository: static routing topology, bridge heads, and FLOOD pruning |

**Recommended verification & reproduction order:**

```bash
# 1. Fast local verification (CPU)
python tests/smoke_bias_synthetic.py
python analysis/verify_instruct.py
python analysis/verify_stage3.py

# 2. Core SmolLM-135M pipeline (CPU)
python experiments/01_skro_and_probes/smol_probe_v2.py
python experiments/01_skro_and_probes/smol_probe_v3.py
python experiments/02_exact_transport/exact_transport_probe.py
python experiments/02_exact_transport/exact_transport_v2.py
python experiments/02_exact_transport/exact_transport_v3.py

# 3. Scaling, L32H7 control trace, and harder regimes (standalone, T4-class GPU)
# Run scripts in experiments/03_scaling_sweeps/, 04_instruct_pair/, and 05_harder_regimes/

```
