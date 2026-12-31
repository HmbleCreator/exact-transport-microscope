# Exact Frozen-Γ Transport for Transformers

## A technical account of twelve phases of experiments (SmolLM-135M → Qwen2.5-7B)

*Companion documents: `README.md` (narrative overview), `DOCUMENTATION.md` (phase-by-phase audit log
with bugs, falsified claims, and caveats). This file is the self-contained technical record:
formalism, methods, results tables, and limitations. All numbers trace to JSON artifacts in
`results/` (see §8).*

---

## Abstract

We show that a single transformer forward pass decomposes exactly into (i) a **Control State** Γ -
per-token RMSNorm scales, post-softmax attention matrices, and SwiGLU gate activations recorded
during the live pass - and (ii) a **strictly linear transport** that reproduces the model's logits
to its floating-point floor. Freezing Γ converts attribution into algebra: any logit margin
decomposes exactly (residuals ≤ 3.3e-14 internally) over tokens, heads, and neurons, along both a
value channel and a control channel (why the gates fired). Applied across 8 models (135M→7B),
three Qwen2.5-3B regimes (base/raw-instruct/chat), a 2-hop composition regime, and multi-token
autoregressive rollouts, this yields a consistent picture: decisions are dominated by gate/control
switching (70–90%), attention routing is shared while SwiGLU neurons partition into topic islands
that sharpen onto semantic axes, control switches are late-layer even when raw gate churn is
mid-layer, the `v_proj` bias rail carries most of one head's QA flip, multi-hop composition
bottlenecks without Hydra backup, and CoT faithfulness is mediated by induction heads feeding a
SwiGLU cascade on fixed attention slots.

---

## 1. Formalism

### 1.1 Frozen-Γ linear transport

For a prompt `x` with embeddings `E(x) ∈ R^{T×d}`, record during one live forward pass:

- `c1^(l)_t, c2^(l)_t, c_final,t > 0` - RMSNorm inverse-RMS scales per token/layer,
- `A^(l,h) ∈ R^{T×T}` - post-softmax attention (RoPE, causal mask, sliding window, QK-Norm absorbed),
- `gR^(l) = SiLU(Ỹ^(l) Wg^(l))` - SwiGLU gate activations.

With Γ fixed, every block is an exact affine map (linear when no biases):

```
Norm(X)_t    = c_t · (X_t ⊙ γ)
Attn^(l)(X̃) = Σ_h A^(l,h) · (X̃ Wv_hᵀ + bv_h) · Wo_hᵀ  (+ bo)
MLP^(l)(Ỹ)_t = ((Ỹ_t Wuᵀ) ⊙ g_t) · Wdᵀ
T_Γ(E)       = L_Γ(E) + b_Γ          (affine when QKV/o biases exist)
z(x)         = W_U · N_final,x [ Π_l (I + M_MLP,x^(l))(I + M_Attn,x^(l)) ] E(x)
```

Verification: max |Δlogit| ≈ 5e-05 (float32 floor) on SmolLM-135M; internal telescoping residuals
≤ 3.3e-14 on every model 135M→7B including fp16 runs (live-vs-reconstructed `res_live` ~1e-2 at
fp16 reflects live rounding, not algebra error). Qwen2.5 `v_proj` bias makes the map affine;
the symmetric split below handles it by evaluating the value term on the pure linear part `L`
(`include_bias=False`) and the control term on the full affine `T`.

### 1.2 Attribution channels

For margin `m = logit(B) − logit(A)` at the final token, with final adjoint
`v = c_final · γ_final ⊙ (W_U[B] − W_U[A])`:

- **Scheme A (full pullback):** propagate `v` through all frozen adjoints; token terms
  `GX₀·Eⱼ` plus bias-rail terms sum to `m` exactly.
- **Scheme B (direct residual):** `m = v·E + Σ_l,h v·AttnOut^(l,h) + Σ_l,k v·MLPOut^(l,k)`.
- **Leaf replacement:** any Scheme-B leaf expands via its one-step adjoint pullback into children
  summing to the parent; conservation holds at every frontier (verified ~1e-7–1e-16).
- **Control channel:** SwiGLU pre-activations `a_tk = Ỹ_t·Wg[:,k]` and attention logits
  `s_ij = (R_i q_i)ᵀ(R_j k_j)/√d_h` are bilinear in upstream states; with RoPE as exact orthogonal
  matrices (`R_iᵀ` = negated-sine rotation), each side's pullback sums to 100% of `s_ij`
  (½-weighting joins query/key per Euler's identity for bilinear forms). Bias-aware (`bq/bk/bv`)
  throughout.

### 1.3 Symmetric split and telescoping

For equal-length prompt pairs (runs 1, 2):

```
z₂ − z₁ = ½(T₁+T₂)(E₂−E₁)  +  ½(T₂−T₁)(E₁+E₂)
          └ value transport ┘   └ control / gate switch ┘
```

The control term telescopes exactly over Γ slots (`c1, A, c2, g` per layer + final norm):
the adjoint 4-pass method (2 forward + 2 backward sweeps on `E_avg`) computes the identical
decomposition to 242-pass slot swapping, including per-head (270–768) and per-neuron
(46,080–537k) values. Forward/reverse asymmetry κ measures slot interaction strength.

### 1.4 Three-term causal split

Ablating component set `u` (live Δz) decomposes exactly as

```
Δz_live(u) = direct (Scheme-B write)
           + indirect frozen-Γ relay (downstream frozen transport of the removal)
           + dynamic ΔΓ (downstream gate/attention re-equilibration; >0 Hydra, <0 cascade)
```

---

## 2. Scaling atlas (10 runs, 135M→7B)

Median control share = median over topics of `d_ctl/d_tot` from the symmetric split.
cos_A/cos_g = mean pairwise cosine of decision-weighted per-head / per-neuron control signatures.

| Model | Arch (L/Q/KV) | Flips | Med. ctl | cos_A | cos_L | cos_g | ice–fire | snow–coal | Mean dyn_ΔΓ |
|---|---|---|---|---|---|---|---|---|---|
| SmolLM-135M | 30/9/3 | 7/10 | 73.0% | +0.623 | +0.652 | +0.035 | +0.291 | +0.240 | +0.088 |
| Qwen2.5-1.5B | 28/12/2 | 7/10 | 72.5% | +0.323 | +0.765 | +0.056 | +0.779 | +0.910 | −0.207 |
| SmolLM2-1.7B | 24/32/32 | 8/10 | 88.4% | +0.221 | +0.443 | +0.049 | +0.603 | +0.878 | +0.235 |
| Qwen3-1.7B-Base | 28/16/8 | 2/10 | 84.3% | +0.218 | +0.534 | +0.024 | +0.092 | +0.307 | +0.116 |
| Qwen2.5-3B | 36/16/2 | 4/10 | 73.9% | +0.212 | +0.516 | +0.052 | +0.510 | +0.897 | +0.137 |
| SmolLM3-3B | 36/16/4 | 4/10 | 83.4% | +0.210 | +0.275 | +0.023 | +0.166 | +0.268 | −0.049 |
| Qwen3-4B-Base | 36/32/8 | 1/10 | 90.4% | +0.155 | +0.504 | +0.050 | +0.653 | +0.770 | −0.041 |
| Qwen2.5-7B | 28/28/4 | 5/10 | 88.2% | +0.158 | +0.492 | +0.041 | +0.651 | +0.749 | +0.213 |
| Qwen2.5-3B-Inst (raw) | 36/16/2 | 1/10 | 77.8% | +0.166 | +0.277 | +0.030 | +0.354 | +0.329 | +0.246 |
| Qwen2.5-3B-Inst (chat) | 36/16/2 | 10/10 | 80.3% | +0.307 | +0.474 | +0.050 | +0.263 | +0.933 | +1.576 |

(135M row: unified 10-topic run; its earlier 8-topic run gave cos_A +0.551, flips 5/8.
Source: `results/scaling_leaderboard.csv`, compiled by `analysis/compile_leaderboard.py`.)

**Reading:** control share climbs with scale (73% → 88–90%); cos_A dilutes smoothly with head
count (r(log params) = −0.96, N=8 sweep models) while cos_L (layer-depth profile) stays locked
(0.44–0.77, except NoPE SmolLM3 at 0.275); cos_g mean stays ~0.03–0.06 everywhere (disjoint
islands) while antonym pairs sharing a concept axis spike to +0.51…+0.93. Flips show no scale
law - newer/larger bases carry stronger parametric priors (m1 to −16.8) that resist single-sentence
contradictions even as d_ctl swings grow. Dynamic compensation sign is family-specific
(SmolLM2/Qwen2.5 positive at ≥3B; Qwen3/SmolLM3 ≈ 0/negative), not a universal scaling law.

## 3. The five pillars

### Pillar I - Exact transport and the two-object picture

Frozen-Γ reconstruction is exact to the floating-point floor on every family tested (MHA/GQA,
RoPE/NoPE, QK-Norm, affine-bias). Global smooth surrogates fail this test by 9–10 orders of
magnitude in relative terms (SKRO increment error 0.64–0.90 in mid layers vs ~1e-6 relative
logit error for exact transport), and capture only the stereotyped norm-reshaping layers
(ε_Δ 0.04–0.22 at L11/L12/L28/L29 on 135M). Learned weights are an atlas of gated local linear
operators; a pass is a walk through it.

### Pillar II - Post-training & chat steering (Qwen2.5-3B triple, verified from JSONs)

| Regime | Flips | Mean m2 | Mean dyn |
|---|---|---|---|
| Base (raw) | 4/10 | −0.59 | +0.137 |
| Instruct (raw) | 1/10 | −1.63 | +0.246 |
| Instruct (chat) | 10/10 | +6.35 | +1.576 |

Instruction tuning without its template *hurts* (1/10). With template+system prompt, the same
weights flip 10/10 with 6.1× the swing. Mechanism: late arbitration heads invert sign
(L32H7: strongest negative head in both raw regimes, −0.205/−0.258 → Top-3 bus +0.809 in chat,
positive on 10/10 topics, earth +0.311 to grass +1.914; L31H2 flips opposite +0.212 → −0.328),
a domain-locked colour bus L33H14 emerges (+1.728 mean, only colour topics), and Hydra
self-healing switches on (mean dyn +1.576; snow recovery 100.1%).

### Pillar III - The gated bV power rail (L32H7 QK+RoPE audit)

Qwen2.5's constant `v_proj` bias, transported through upstream gates Γ<32, carries **93–103% of
L32H7's QK flip** (query-side bV delta vs Δs: grass +2.278/+2.218, capital +2.213/+2.184,
snow +3.948/+4.229) and **35–65% of the final chat margin** (value-channel bv_bias share).
Linear steering by system tokens is structural, not semantic: dominant query drivers are
" sentence" (+0.13…+0.17) and " final" (+0.05…+0.08); "fictional"/"overriding" contribute
≈0 linearly and act nonlinearly by flipping upstream gates. Attention reallocation accompanies
it: A-mass collapses ~10× onto chat delimiters (~50–55%), and on snow surges onto B
(3.1%→21.4%). Any attribution that drops affine biases misses most of this decision.

### Pillar IV - 2-hop composition and Hydra collapse

In-context 2-hop flips are ~100% control (d_val ≈ 0: the bridge swap has no linear overlap with
the answer contrast) and attention-dominated (sum_A 65–118% of control, late bands L24–35);
parametric Hop-2 tasks invert to SwiGLU-dominated (77–94%) with an early L0–11 lookup band.
Cross-hop QK decomposition into the Hop-2 query shows upstream MLPs outvoting upstream heads
4/4 flipping tasks, again with the bV rail carrying 55–119% of Δs and bridge-token linear terms
tiny (+0.01…+0.10). Unlike 1-hop chat, Hydra backup collapses (−17%…+13% recovery; flips
destroyed on city_metal/temp_color): multi-hop chains bottleneck through a narrow late head set.

### Pillar V - Multi-token CoT faithfulness and the routing taxonomy

Single-pass capture over a greedy rollout yields exact per-step attributions
(system/user/self_cot/bV-rail decomposition, residuals ≤7.1e-05 at fp32). On `27+48`:
first computation is bV-dominated (73–80%); at `Answer:` the model reads its own CoT
(self_cot 22.4% at the final digit, own '5' the largest single driver +4.263).
In-place CoT corruption (`75`→`65`/`74`) flips the answer faithfully (2/2, d_tot +43.5/+45.6)
via induction heads (L34H13 predecessor-tracking 0.81–0.90; L32H7 copy 0.78) whose attention
slots don't move (sum_A 2.5–4.4% of control) while a +39–40-logit SwiGLU cascade stamps the
corrupted digit (sum_g 96–98% of control). Taxonomy: **slot re-aiming** ⇒ attention-dominated;
**in-place substitution on a fixed slot** ⇒ SwiGLU-dominated; **parametric lookup** ⇒
SwiGLU-dominated with early band. Live 2-hop rollouts additionally exposed a Hop-1 parametric
slip (retrieving 'Tokyo' against the in-context Berlin, driven by L32H13/L31H1) followed by
faithful Hop-2 chaining (L34H14/L33H14/L31H7/L32H7 → 'gold').

## 4. What this does not replace

Exact frozen-Γ attribution is a per-pass accounting microscope, not a replacement for separate
structural work on global routing graphs, bridge heads, or FLOOD pruning (companion repo:
https://github.com/HmbleCreator/Flood-based-Pruning-for-LLM-Efficiency - global communication
topology and topological pruning; proprietary research-only license). Static corpus graphs map
the permanent plumbing; this framework resolves single-prompt cancellations, gate switches, and
3-term Hydra/cascade dynamics that corpus averages smooth over.

## 5. Limitations

- Attribution ≠ causation: frozen-Γ value flow and removal effects routinely disagree (SmolLM-135M
  L11·H1: 16/16 LOO, ~0 ablation; chat snow: +13.28 direct write, +0.02 live effect).
  The 3-term split is the correct accounting; most other literature conflates the two.
- Telescope per-slot values are a 2-order (forward/reverse) average - sums exact, individual
  slots convention-dependent (κ up to 58.9/topic in chat mode).
- Final-layer "axis-brake" suppressor labels are sign-consistent interpretations of neurons
  *selected* as strongest negatives; no neuron ablation has proven causality.
- Statistics: 10 hand-made topics/model, one "However" prompt family, 8 sweep models + 1 triple.
  Per-topic heterogeneity dominates several averages; cross-model cosine levels are confounded
  by differing head counts/dimensions.
- Cost: a few frozen transports per prompt (seconds on T4 at 7B for the adjoint telescope;
  minutes on CPU at 135M for full sweeps). fp16 live forwards can overflow (Qwen2.5-7B eager
  NaN at L27) - mitigated by SDPA-rerun + float64 A-recompute fallback (verified 2.2e-06 vs eager).
- Provenance boundary: exact graphs give in-context token and weight-row provenance.
  Linking a firing SwiGLU row to pretraining documents is impossible from weights alone.
- Chat-template exact wording for the Phase-9 chat run is recorded in `DOCUMENTATION.md`
  (SYS_PROMPT + user/prefill construction); the Kaggle-side v1 trace exporter script itself
  now lives at `experiments/04_instruct_pair/kaggle_l32h7_microscope.py` (smoke-validated).

## 6. Reproducibility map

| Path | Contents |
|---|---|
| `src/transport/` | Exact-transport engines + telescope (135M→7B verified math) |
| `experiments/01_skro_and_probes/` | SKRO/DMD probes, honest ε_Δ, corpus-centered Probe B, causal ablation |
| `experiments/02_exact_transport/` | Activation-space SVD check (Blueprint-5 verdict) |
| `experiments/03_scaling_sweeps/` | Standalone Kaggle scaling runners (affine-bias + SDPA/float64 fallback) |
| `experiments/04_instruct_pair/` | Instruct runner + `microscope_trace_v1` exporter (`kaggle_l32h7_microscope.py`) |
| `experiments/05_harder_regimes/` | 2-hop composition + cross-hop QK chain + CoT rollout & corruption check |
| `analysis/` | Leaderboard compiler + all claim-verification scripts |
| `tests/` | Smoke tests (bias algebra, engine cross-checks, Regime-B patch paths) |
| `viewer/` | Interactive HTML microscope (embedded datasets A/B + v1 loader; needs CDN) |
| `results/` | All JSON/CSV/log artifacts (incl. `harder_regimes/` Stage-3 JSONs) |
| `DOCUMENTATION.md` | Phase-by-phase audit log (Phases 0–12b) with bugs and falsified claims |

Run from repo root, e.g. `python experiments/05_harder_regimes/kaggle_harder_regimes.py`
(Kaggle T4×2), `python src/transport/exact_transport_v3.py` (adjoint telescope),
`python tests/smoke_bias_synthetic.py` (affine algebra check, seconds).
