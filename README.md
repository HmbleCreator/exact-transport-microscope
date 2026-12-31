# An Exact Inference Microscope for Transformers

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Models: 135M to 7B](https://img.shields.io/badge/Models-135M--7B-purple.svg)]()
[![Status: 12-phase archive complete](https://img.shields.io/badge/Status-12--phase%20archive%20complete-success.svg)]()

**Tracing every logit back to tokens, heads, and neurons: with algebra that closes to machine precision.**

Experiments on SmolLM-135M, SmolLM2-1.7B, Qwen2.5-1.5B/3B/7B, Qwen3-1.7B/4B, SmolLM3-3B,
and Qwen2.5-3B-Instruct (base / raw / chat). Companion audit log: [`DOCUMENTATION.md`](DOCUMENTATION.md).

---

## TL;DR

- A transformer pass is **not** one smooth function. What weights learned is a *gated linear atlas*;
  what one inference does is *exact linear transport once the gates are frozen*.
- Freezing a prompt's Control State Γ (norm scales, attention matrices, SwiGLU gate values) lets us
  recompute its logits with purely linear maps to float32 rounding error (max |Δlogit| ≈ 5e-05),
  and decompose any logit margin into **exact** additive contributions from tokens, heads, and neurons.
- Scaling the measurement to 8 models (135M→7B) reveals: decisions are dominated by **gate/control
  switching (70–90%)**, not passive value transport; attention routing stays a shared "bus" across
  topics while SwiGLU neurons form **disjoint topic islands** that sharpen into exact semantic axes
  (antonym pairs reach cosine **+0.933** - Qwen2.5-3B-Instruct chat, snow–coal; Qwen2.5-1.5B +0.910);
  and post-training + chat format - not scale alone - produces
  near-total Hydra self-healing under ablation.

---

## 1. Hypothesis - where the idea came from

The starting intuition (user's, refined over a long conversation):

> A trained model is a statistical compression of its data. Like a scanning-tunnelling microscope
> sweeping point-by-point and stitching details into a whole, attention assembles local relations
> into a global representation. The residual stream is an *n*-dimensional "water bed": each token's
> vector walks a coupled trail through layers, leaving measurable impressions - and those trails can
> be studied, classified, and perturbed without first decoding every weight.

For a specialist (e.g. 20 years of hourly weather, fixed columns), the learned representation factors
into two axes: **cross-variable coupling** (how columns move together now) and **temporal dynamics**
(how the past shapes the next state). Generalising to LLMs, the hypothesis became:

1. **What is learned** (weights) = a library of local linear operators ("islands") selected by nonlinear gates.
2. **What happens in one pass** = once the gates that fired are recorded, the rest is *strictly linear and exact*.
3. If (2) holds, every decision can be traced with **graphical conservation**: child contributions
   sum identically to parent values, in native *n*-D (no 2D/3D projection), navigable by expanding
   one leaf at a time. "Why the gates opened" is itself answerable by pulling gate pre-activations
   and attention logits back through the same operator.

Earlier attempts in this repo tried to approximate the whole map with one global smooth kernel
(SKRO, §4.1) and with correlational head metrics - both taught us where the real structure is.

## 2. Formalisation

For a prompt with embeddings `E(x) ∈ R^{T×d}`, define its **Control State** Γ(x) from the live pass:

- norm scales `c1, c2, c_final` (the `1/RMS` scalars),
- post-softmax attention `A^(l,h)` (RoPE, causal mask, QK-norm all absorbed),
- SwiGLU gate values `g = SiLU(Ỹ·Wg)`.

Frozen-Γ blocks are exact linear maps:

```
Norm(X)_t      = c_t · (X_t ⊙ γ)
Attn^(l)(X̃)   = Σ_h A^(l,h) · (X̃·Wv_hᵀ) · Wo_hᵀ
MLP^(l)(Ỹ)_t   = ((Ỹ_t·Wu) ⊙ g_t) · Wdᵀ
z(x) = W_U · N_final,x [ Π_l (I + M_MLP,x^(l))(I + M_Attn,x^(l)) ] E(x)     (exact, no Taylor term)
```

Models with biases (Qwen2.5 `v_proj`) become affine `T(E) = L(E) + b_Γ`; the value term uses `L`
only, the control term keeps the bias - verified to ~1e-15 internally.

**Attribution machinery.** For a margin `m = logit(B) − logit(A)` with final adjoint `v`:

- *Scheme A (full pullback):* propagate `v` through every frozen adjoint; token terms `GX₀·Eⱼ` alone sum to `m`.
- *Scheme B (direct residual):* `m = v·E + Σ v·AttnOut + Σ v·MLPOut` (residual telescoping).
- *Leaf replacement:* replace any Scheme-B leaf by its one-step pullback children - conservation holds
  at every frontier/depth (verified ~1e-7), interpolating B → A.
- *Control channel:* pull a SwiGLU pre-activation `a_tk = Ỹ_t·Wg[:,k]` or an attention logit
  `s_ij = (R_i q_i)ᵀ(R_j k_j)/√d_h` (RoPE as exact orthogonal matrices; adjoint is `R_posᵀ`, i.e.
  negated-sine rotation - no derivatives needed) back through layers `< ℓ`. The QK pullback is
  bias-aware (`q_proj`/`k_proj` biases included, as in Qwen2.5-style logits; exercised end-to-end
  by the float64 A-recompute fallback on Qwen2.5-7B). Each side of the bilinear form sums to 100%
  of `s_ij` (½-weighting joins them, Euler identity).
- *Symmetric split:* for equal-length prompt pairs, `z₂−z₁` splits exactly into value transport
  `½(T₁+T₂)(E₂−E₁)` and control/gate-switch `½(T₂−T₁)(E₁+E₂)`.
- *Telescope:* swap Γ₁→Γ₂ slot by slot (`c1,A,c2,g` × layers + final norm); forward+reverse average
  gives per-slot logit points summing identically to the control term. The adjoint (4-pass) version
  computes the identical decomposition including per-head (270) and per-neuron (46,080) values.
- *3-term causal split:* live ablation effect `Δz_live(u) = direct (Scheme B) + indirect frozen-Γ
  relay + dynamic ΔΓ`. This separates what a component writes, what it feeds downstream with gates
  frozen, and how downstream gates re-equilibrate when it's removed (Hydra `>0` vs cascade `<0`).

## 3. Approach (in order)

1. **Global-function attempt (SKRO):** fit each block update by direction only (`u=x/||x||`) + RBF ridge vs linear DMD.
2. **Audit & honest metrics:** fix instrumentation bugs (below); switch to increment-relative error `ε_Δ`.
3. **Correlational circuit hunting:** per-head interference defect on matched consistent/contradictory pairs; corpus-centered variant.
4. **Causal ablation:** corpus-mean head ablation × 3 regimes + downstream-defect check.
5. **Exact transport:** freeze Γ, verify reconstruction, pullback conservation, leaf replacement, QK/RoPE + SwiGLU control.
6. **Scaling & atlas:** adjoint telescope on 8 models (135M→7B, MHA/GQA, RoPE/NoPE/QK-Norm/bias families);
   decision-weighted gate signatures; base-vs-instruct controlled triple.

## 4. Experiments and results

### 4.1 SKRO and the denominator illusion (SmolLM-135M)

- v1 appeared to show SKRO beating linear DMD everywhere and exploding at Layer 29 (9.64/10.19).
  **Both were artifacts:** Layer 29's target came from `hidden_states[30]`, which already has final
  `model.norm` applied (verified: `model.norm(hooked L29 out) ≡ hidden_states[30]`, diff 0.0).
  After hook-fixing the target: L29 SKRO-full **0.225**, SKRO-MLP **0.213**. γ-weighted directions
  and spectrum-scaled λ changed ≤0.004 - the "activation cone" hypothesis was falsified.
- With honest `ε_Δ`: deep layers L13–27 score 0.64–0.90 (only ~10–35% of the increment captured;
  full-state error 0.004–0.02 was riding a huge residual norm). Genuine capture concentrates at
  L11/L12/L28/L29 (0.04–0.22) - the norm-reshaping layers. At L18, scaling train tokens 677→3,018
  (templated corpus) moved ε_Δ only 0.81→0.71 within-pool: approaching a plateau, not pure data starvation.
- `cond(K_CC) ~1e20` everywhere was traced to duplicate position-0 landmarks (23/48 sentences start
  with "The"; causal attention ⇒ identical vectors). Dedup: cond → 3.6e7, predictions unchanged.

### 4.2 Contradiction heads: correlation ≠ causation

- Corpus-centered defect flags L17·H1 as a conflict-*magnitude* head (ΔC +0.133 both with and
  without an explicit connective) that never localizes the entity token (LOO 0/16); L23·H0–H2 are
  entity *localizers* (LOO 9–11/16, defects ~10⁴). L22·H5 failed to generalize across pairs (twice).
  L11·H1 hits LOO→flip 16/16 but is present identically on consistent prompts (slot/copy head).
- **Mean-ablation (4 groups × 3 regimes): averaged null.** Effects were within a random-head control
  (e.g. group B +0.05/−0.21/−0.30 vs random +0.18/+0.26/+0.26); ablating L17·H1+L18·H8 changed L23
  defects by ≤1.3% - no wired two-stage circuit demonstrated. Per-topic effects are large and
  sign-cancelling (capital −1.69 vs earth +1.28). Crisp example of value-vs-causal divergence:
  on SmolLM-135M `earth`, zeroing L23·H0–H2 moved the margin −0.13 → +0.79 (removal *helps*
  `flat` - those heads were writing against it), whereas in Qwen2.5-3B-Instruct **chat** mode
  `snow` showed 100.1% Hydra recovery (direct −13.28 → live +0.02) under top-3 bus ablation.

### 4.3 Exact transport (the core positive result)

- Frozen-Γ reconstruction: max |Δlogit| ≈ 5e-05, relative ≈ 6e-07 (float32 floor) on SmolLM-135M.
- Conservation: Scheme A residual 4.9e-15; Scheme B residual −3.2e-07; leaf replacements ~1e-7;
  SwiGLU-gate decomposition residual −2.6e-07; RoPE-recomputed softmax matches captured A to 2e-07.
- Capital contradiction margin (Berlin−Paris = +2.062): pullback tokens Berlin **+3.416**,
  Paris −0.470, France −0.60/−0.57; direct heads L23·H0 +0.695, L25·H6 +0.519, L23·H2 +0.305;
  top neuron L29·550 +0.601, whose gate is driven by Berlin (+1.604) and BOS (+1.024).

### 4.4 Telescope: where decisions actually come from

Matched pair differing in one token (Paris→Berlin): Δmargin +9.481 = **value +3.673 (39%) +
control +5.809 (61%)**. Decomposed: SwiGLU gates **72%**, attention 29%, RMSNorm scales ~0%.
Logit points concentrate late (L25 +1.63, L29 +1.11, L23 +0.94); the largest raw ΔΓ layers
(L14–L21 attention rewiring) contribute ≈0 decision points - magnitude ≠ decision weight.

### 4.5 Scaling atlas (8 models, 135M→7B)

| Quantity | Trend |
|---|---|
| Median control share | 70% (135M) → 88–90% (4B/7B) |
| Flips (m2>0) | no scale law - SmolLM-135M 7/10 (10-topic smoke; 5/8 in the earlier 8-topic run), SmolLM2-1.7B 8/10, Qwen2.5-1.5B 7/10, Qwen3-1.7B 2/10, Qwen2.5-3B 4/10, SmolLM3-3B 4/10, Qwen3-4B 1/10, Qwen2.5-7B 5/10 |
| cos_A (head-switch coherence) | +0.623 (135M, 10-topic; +0.551 in the 8-topic run, layer profile +0.596) → +0.158 (Qwen2.5-7B, 28H) / +0.155 (Qwen3-4B, 32H), r(log params) = −0.96 |
| cos_g (neuron-switch coherence) | ≈ +0.02…+0.06 everywhere (disjoint islands) |
| Antonym cos_g (ice–fire / snow–coal) | up to +0.78 / +0.91 at 1.5B+ bases, +0.933 snow–coal for Qwen2.5-3B-Instruct chat (shared concept axes, identical neuron IDs) |
| Mean dynamic ΔΓ | SmolLM2 +0.235, Qwen2.5 −0.21→+0.14→+0.21 (1.5B→3B→7B), Qwen3/SmolLM3 ≈ −0.04…+0.12 |

Final-layer "axis-brake" neurons (strongest negative last-layer contributors, e.g. Qwen2.5-7B
L27·7338/2513, SmolLM2 L23·4272) oppose the flip in *both* directions of an antonym pair while
distributed earlier neurons drive the override - sign-consistent with token-suppression damping
(see caveat in §7). The `top_last_neuron_diag` audit over Qwen3-1.7B/Qwen2.5-3B/Qwen3-4B/Qwen2.5-7B
(38 analyzed of 40 logged diag entries) splits **38/38** into two symmetric roles: anti-A suppressors
that relax when B arrives (g1>g2, out1>0; 19/38) and anti-B suppressors that fire when B arrives
(g2>g1, out2<0; 19/38). Same neuron, both roles by direction: Qwen2.5-7B L27·9377
(ice: g 7.62→5.58, out +4.34→+3.07, sym −1.16; fire: g 2.22→5.24, out −0.15→−2.41, sym −0.80 - the
"cold" suppressor) and Qwen3-4B L35·7850 (snow: +3.31→+1.50; coal: +0.01→−1.39 - the "white"
suppressor). Selection caveat applies (§7): these were picked as strongest negatives.

### 4.6 Base vs Instruct vs Chat (Qwen2.5-3B controlled triple)

| Regime | Flips | Mean m2 | Mean dyn_ΔΓ |
|---|---|---|---|
| Base (raw) | 4/10 | −0.59 | +0.137 |
| Instruct (raw) | 1/10 | −1.63 | +0.246 |
| Instruct (chat) | **10/10** | +6.35 | **+1.576** |

- Instruction tuning alone (raw prompts) *hurts* - it does not transfer off-template.
- Chat template flips L32H7 from strongest negative (−0.205 base / −0.258 raw-inst) to Top-3 bus
  (+0.809; grass +1.914), while L31H2 flips opposite (+0.212 → −0.328): system context steers by
  **sign-flipping arbitration heads**, not bypassing them.
- L33H14 becomes a domain-locked colour bus in chat (+1.728 mean; only colour topics, up to +5.06).
- Hydra self-healing appears only here: mean dyn +1.576; snow's −13.28 direct cut is absorbed by
  +4.85 frozen relay +8.45 dynamic rebound → net +0.02 (100.1% recovered). Naive ablation on snow
  sees "+0.02, heads irrelevant" - the 3-term split proves they wrote +13.28 points.

### 4.7 Harder Regimes (2-Hop Composition & Multi-Token CoT)

Two regimes beyond single-token contradiction (Qwen2.5-3B-Instruct):

- **2-hop composition:** in-context flips are ~100% control with attention carrying 65–118%
  (value transport ≈ 0 - the bridge swap has no linear overlap with the answer), while parametric
  Hop-2 tasks flip polarity to SwiGLU-dominated (77–94%) with an early-layer lookup band.
  Cross-hop QK decomposition shows upstream **MLPs outvote upstream heads** into the Hop-2 query
  on all flipping tasks, with the **bV rail again carrying 55–119%** of Δs. Hydra self-healing
  collapses here (−17%…+13% recovery; flips destroyed on 2/4 tasks) - multi-hop bottlenecks
  through a narrow late head set without the 1-hop backup pool.
- **Multi-token CoT rollout:** single-pass capture gives exact per-step attributions
  (system / user / self-CoT / bV-rail split). The model computes `75` bV-dominated, then at
  `Answer:` switches to reading its own CoT (self_cot 22% at the final digit, its own '5'
  the largest single driver). **Faithfulness patch:** corrupting the CoT digit in place
  (`75`→`65`/`74`) flips the answer faithfully - induction heads (L34H13) stay aimed at the
  same slots, so sum_A barely moves (2.5–4.4%) while a +39–40-logit SwiGLU cascade stamps the
  corrupted digit in. Regime-B quirks found & patched in-repo: answer-step selection drift,
  generation_config `repetition_penalty` artifact, and a CoT prompt swap (see §7).
  Artifacts: `results/harder_regimes/*.json` (verified from file; the Kaggle-side faithfulness
  patch script itself is not in this repo - equivalent corruption check now in the runner).

## 5. Interpretations

1. **Two objects, not one function.** Learned weights = gated atlas of local linear operators;
   a single pass = control state + exact linear transport. Global smooth surrogates (SKRO) fail
   precisely where gates switch regimes, and succeed (ε_Δ ≈ 0.04–0.2) only on stereotyped
   norm-reshaping layers.
2. **Attribution ≠ causation.** Value flow (who supplied the vector under frozen Γ) and causal
   effect (what removal does once Γ re-equilibrates) routinely disagree - L11·H1 (16/16 LOO,
   ~0 ablation), L23 value +1.00 vs averaged ablation ≈0, chat snow +13.28 direct vs +0.02 live.
   The 3-term split (direct / frozen-relay / dynamic) is the accounting that keeps them separate.
3. **Shared bus, disjoint islands.** Attention rewiring coherence stays moderate-to-high across
   topics (and dilutes only mechanically with head count), while neuron-switch signatures are
   near-orthogonal except when topics share a concept axis - then the *same neurons* fire.
4. **Where the decision lives:** late layers and SwiGLU gates, not mid-layer attention churn.
   Raw ‖ΔΓ‖ magnitude is a poor proxy for decision weight; decision-weighted telescoping fixes that.
5. **Post-training is a sign-flip on arbitration heads + Hydra capacity**, visible only under the
   chat format it was trained for. Base models resist single-sentence contradictions on truisms
   (chat m1 down to −16.83 on japan; raw-instruct min −9.46) because parametric priors outvote one "However".

## 6. Usefulness - what this is good for

- **Auditing a single decision exactly:** for any prompt/margin, get token/head/neuron contributions
  that *sum to the logit* (no saliency-map hand-waving), plus the control trees explaining why those
  gates fired. Useful for debugging surprising outputs, comparing two prompts (value vs gate-switch),
  and regression-testing prompt changes.
- **Base-vs-instruct / checkpoint comparisons:** which heads flipped sign, which islands lit up,
  whether behaviour changed via rewiring or new writes - at logit-point resolution.
- **Ablation done right:** the 3-term split prevents false "this head does nothing" conclusions
  when frozen relay + dynamic rebound compensate (chat snow is the extreme case), and vice versa.
- **Architecture/family questions:** KV-bottleneck vs scale (Hydra sign), NoPE/QK-Norm/bias handling,
  head-count dilution of the bus - answered with internal residuals ≤1e-12 rather than vibes.
- **Teaching/research instrument:** a native-*n*-D microscope - navigate by decision-directed
  pullbacks and leaf replacement instead of 3D projections that destroy the geometry.

> **What this does *not* replace.** Exact frozen-Γ attribution is a per-pass accounting microscope,
> not a replacement for the separate structural work on global routing graphs, bridge heads, or
> FLOOD pruning in the companion repository
> [**Flood-based-Pruning-for-LLM-Efficiency**](https://github.com/HmbleCreator/Flood-based-Pruning-for-LLM-Efficiency)
> (global communication topology + topological pruning across GPT-2, Pythia, OPT, SmolLM, Qwen2.5,
> and Gemma-2B; proprietary research-only license - see that repo). It complements those methods by
> resolving single-prompt cancellations, gate switches, and 3-term Hydra/cascade dynamics that
> static corpus graphs smooth over.

## 7. Limitations and honesty box

- **Explorer: prototype + v1 loader + exporter present.** `viewer/control_value_exact_transport_microscope.html`
  (~62 KB) ships embedded verified datasets (SmolLM-135M leaf trees; Qwen2.5-3B-Instruct raw-vs-chat
  incl. L32H7 flip), drag-drop import of `microscope_trace.json`, and a `microscope_trace_v1` loader
  branch (verified against `viewer/microscope_trace_l32h7.json`: leaf/driver sums close to ~1e-6,
  limited by 6dp rounding in the trace). The exporter now lives in-repo at
  `experiments/04_instruct_pair/kaggle_l32h7_microscope.py` (schema-identical output, smoke-validated
  on SmolLM-135M; Qwen trace regeneration from it is pending). Leaf replacement/pullbacks/telescopes
  here remain numeric scripts.
  Koopman/TDA/sheaf/brain-inspired
  lenses discussed in conversation were **not implemented or tested** here; the only spectral
  baseline actually run was linear DMD (and kernel SKRO), both superseded by exact transport.
- **Attribution conventions:** telescope per-slot values are a forward/reverse average (κ reached
  7.4 points/topic on SmolLM-135M and up to **58.9 on sky** in the Qwen2.5-3B-Instruct chat run -
  interactions are large); sums are exact, individual slot values are
  convention-dependent. "Axis brake/suppressor" labels are sign-consistent interpretations of
  *selected* strongest-negative neurons - no neuron ablation has proven causality.
- **Statistics:** 10 hand-made topics/model, 8–10 models, one prompt family ("However" template);
  several earlier claims (L22·H5, two-stage L17→L23 circuit) did not survive cross-pair or causal
  tests. Chat-template exact wording was not stored in its JSON.
- **Provenance boundary:** graphs give exact in-context-token and weight-row provenance.
  Which pretraining documents shaped a given SwiGLU row cannot be recovered from weights alone.
- **Cost:** per prompt ≈ a few forward/backward frozen transports (seconds on GPU at 7B,
  minutes on CPU at 135M full sweeps). Exactness is float64-vs-float32 (~5e-05 max logit diff),
  and fp16 live forwards can overflow (Qwen2.5-7B eager NaN at L27) - mitigated by the
  SDPA-rerun + float64-A-recompute fallback, smoke-verified to 2.2e-06.
- **Memory/cleanup (Kaggle sweeps):** multi-model runs accumulate host RAM via glibc arena retention
  and HF-cache bloat. The sweep runner mitigates with per-model `del` + `gc.collect()` +
  `empty_cache()` and wiping its HF cache dir between models; per-model **subprocess isolation**
  (`malloc_trim(0)` on return to OS) is the standard further step for long queues - recommended,
  not implemented in these runners.

## 8. Reproducibility

Repo layout (Stage 2 reorganization; run scripts from repo root):
`src/transport/` (engines), `experiments/01_skro_and_probes/`, `02_exact_transport/`,
`03_scaling_sweeps/`, `04_instruct_pair/`, `analysis/`, `tests/`, `results/`, `viewer/`
(HTML microscope + `microscope_trace_l32h7.json`, schema `microscope_trace_v1`).

| File | Role |
|---|---|
| `DOCUMENTATION.md` | Phase-by-phase audit log (bugs, falsified claims, caveats) |
| `EXACT_TRANSPORT_TECHNICAL.md` | Standalone technical write-up: formalism, 5-pillar results, scaling table, limitations |
| `exact_transport_probe.py` / `exact_transport_v2.py` | Frozen-Γ reconstruction, pullbacks, leaf replacement, QK/RoPE control |
| `exact_transport_v3.py` | Adjoint telescope (4 passes/topic) + per-head/neuron signatures + 3-term split |
| `smol_probe_v2.py` / `smol_probe_v3.py` | SKRO/DMD with honest ε_Δ; corpus-centered Probe B; causal ablation |
| `kaggle_scaling_transport.py` | Standalone Kaggle runner (1.5B/1.7B; affine-bias verified) |
| `kaggle_sweep_runner.py` | Multi-GPU sweep runner (+ SDPA/float64-A fallback; queue trimmed to Qwen2.5-7B) |
| `experiments/04_instruct_pair/kaggle_instruct_runner.py` | Standalone runner, queue = Qwen2.5-3B-Instruct fp32 only |
| `experiments/04_instruct_pair/kaggle_l32h7_microscope.py` | `microscope_trace_v1` exporter (target head via `MICROSCOPE_HEAD`, default L32H7 on Qwen2.5-3B-Instruct) |
| `experiments/05_harder_regimes/kaggle_harder_regimes.py` | Stage 3 runner: 2-hop composition + cross-hop QK chain + multi-token CoT rollout attribution (prepared, not yet run) |
| `kaggle_transport_*.json`, `scaling_leaderboard.csv` | All scaling/atlas/instruct results (8 models + base/raw/chat triple) |
| [github.com/HmbleCreator/Flood-based-Pruning-for-LLM-Efficiency](https://github.com/HmbleCreator/Flood-based-Pruning-for-LLM-Efficiency) | Companion repo (external): routing graphs, bridge heads, FLOOD pruning - see §6 callout |
| `viewer/control_value_exact_transport_microscope.html` | Interactive explorer (embedded datasets A/B + `microscope_trace_v1` loader branch for L32H7 raw/chat traces incl. bV-rail QK drivers; needs CDN for Tailwind/fonts) |
| `experiments/05_harder_regimes/kaggle_harder_regimes.py` | Stage 3 runner: 2-hop composition + cross-hop QK chain + multi-token CoT attribution (Regime B patched: repetition_penalty=1.0, per-digit answer heads, CoT-corruption check) |

Run order for the full story: `smol_probe_v2.py` → `smol_probe_v3.py` →
`exact_transport_probe.py` → `exact_transport_v2.py` → `exact_transport_v3.py` →
Kaggle runners above (standalone, T4-class GPU).
