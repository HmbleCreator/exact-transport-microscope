# Exact Inference Microscope + FLOOD Audit — Complete Honest Research Log (135M→7B)

**Models:** SmolLM-135M (30L, d=576, 9Q/3KV) → SmolLM2-1.7B, Qwen2.5-1.5B/3B/7B, Qwen3-1.7B/4B,
SmolLM3-3B, Qwen2.5-3B-Instruct (raw+chat); plus audit of the companion FLOOD repo (`NewArch`).
**Status of this document:** A faithful record of what was actually run, what the numbers said, which
hypotheses survived, and which were falsified — including our own bugs and mid-course corrections.
Where a claim in earlier discussion was a *hypothesis proposed by the user* rather than a measured
result, it is labelled as such. "Exact" below means algebraically exact in float64 reconstruction
against a float32 model (observed max logit deviation ~5e-05), not bitwise identity.

All quantitative claims trace to a script + output JSON/log in this directory (file index at the end).
**Maintenance rule: update this document after every new phase/result — do not let it drift from the JSONs.**

---

## Phase 0 — SKRO probe v1: two apparent discoveries, both contaminated

**Script:** `smol_probe.py` → `smol_probe_results.json`
**Idea:** Fit a kernel ridge model (SKRO) of each block update `Δ(x)` as a function of direction
`u = x/||x||` only (spherical-domain assumption), vs a linear DMD baseline; separately, measure a
per-head "interference defect" `C` on consistent vs contradictory prompt pairs.

**Headline v1 results (later revised):**
- SKRO beat DMD at most layers, dramatically in deep layers (full-state error ~0.004–0.02 at L13–27).
- Layer 29 exploded: SKRO-full **9.64**, SKRO-MLP **10.19** (in-distribution). Rollouts crossing L29 blew up (8.12).
- Probe B flagged L17·H1 / L17·H7 / L22·H5 by ΔC_centered; token 0 was an attention sink (~0.49).

**Two instrumentation bugs (found by auditing v1 code + results, then confirmed):**

1. **Layer-29 target was post-final-norm.** `collect()` used `out.hidden_states[l+1]`; in HF
   Llama/SmolLM, `hidden_states[30]` is after `model.norm`, while `hidden_states[0..29]` are raw
   residual states. Verified directly: `max|model.norm(hooked L29 output) − hidden_states[30]| = 0.0`
   (hooked norm ~1364 vs hs[30] norm ~33 on the test sentence). SKRO was asked to synthesize
   `Δ ≈ −X` through a fixed `X + Δ(u)` skip — impossible, hence 9.64/10.19. This was **not** a
   breakdown of spherical geometry, and not primarily an activation-cone problem.
2. **`C_centered` LOO was invariant.** Prompt-mean centering subtracts a constant vector; the defect
   `D(V,a) = ½Σ aⱼa_k||vⱼ−v_k||²` is translation-invariant, so numerator and every LOO drop are
   unchanged. Hence `loo_cent_top_token == loo_top_token` in all 270 cells. Only the denominator
   changed. One of the two "confirmations" in v1 was therefore the same number printed twice.

**Cross-pair audit of v1 JSON (capital vs sky):** L22·H5 did not generalize (+0.415 on capital,
−0.021 on sky); L17·H1 did (+0.318/+0.252); L23 KV-group 0 (H0–H2) had the strongest raw flip-token
LOO drops on both pairs (1850–6842) but was masked by the ΔC_centered ranking. Late-layer sink
mass is 0.98–0.9999 with value-norm ratios 0.02–0.08× (near-zero-vector no-op sink), stronger than
the early-layer 0.49 figure suggested.

## Phase 1 — v2 fixes: hook target, honest metric, corpus centering

**Script:** `smol_probe_v2.py` → `smol_probe_results_v2.json`, `.log`

Three surgical changes plus two tests proposed in discussion:
1. Per-layer forward hooks capture raw block outputs **before** final norm.
2. Increment-relative error `ε_Δ = ||Δ−Δ̂||/||Δ||` logged alongside full-state error (zero-updater = 1.000).
3. Corpus per-head mean `μ_h` fit on TRAIN_TEXTS only (629 non-sink tokens/head/layer; zero prompt leakage).
4. Test: γ-weighted direction `RMSNorm_γ(x)/||·||` + validation-tuned λ scaled to `tr(ΦᵀΦ)/M`
   (the "activation cone" hypothesis), with `cond(K_CC)` printed at L15 vs L29.
5. Probe B expanded to 16 pairs (8 explicit connective, 8 implicit).

**Results:**
- **L29 fixed by the hook alone:** SKRO-full 9.64 → **0.225**, SKRO-MLP 10.19 → **0.213** (raw-u).
  γ-u + tuned λ: 0.227 / 0.217 — **no improvement**. The cone hypothesis was falsified as the cause.
  `cond(K_CC)` remained 1e19–1e21 at both L15 and L29 (see Phase 2 for why).
- **Rollout from L25 now survives L28/L29:** 0.019, 0.029, 0.037, 0.233, 0.430 (DMD 0.858; v1 blew up).
- **Honest metric splits the curve into regimes:** L13–27 full-state ~0.004–0.02 but ε_Δ **0.64–0.90**
  (SKRO captures only ~10–35% of the increment; it rides the residual highway). Genuine increment
  capture at L11 (0.053), L12 (0.100), L28 (0.039), L29 (0.204). L4–L6 ε_Δ ≈ 1.02–1.04 — worse than
  predicting no update at all, despite respectable full-state error.
- **Corpus-centered Probe B:** L17·H1 ΔC_corpus +0.133 (explicit +0.131 / implicit +0.135) but
  LOO→flip 0/16; L22·H5 explicit +0.185 vs implicit +0.034, LOO 2/16 (**does not generalize**, again);
  L23·H0/H1/H2 LOO→flip 9/16, 11/16, 11/16 with raw defects 8k–22k. ΔC and LOO measure different
  things (conflict magnitude vs entity localization) and dissociate. New: **L11·H1 LOO→flip 16/16**
  but ΔC ≈ 0 — a slot/copy head present in both consistent and contradictory prompts.

**Lesson recorded:** full-state relative error is meaningless as a competence measure when
`||x||` is 2500–3400; always report `ε_Δ`.

## Phase 2 — Why cond(K_CC) was ~1e20 everywhere; scaling check at L18

**Script:** `smol_probe_v3.py` (Part A) → `smol_probe_v3_results.json`

- **Duplicates:** 23/48 TRAIN sentences start with `"The"`; causal attention makes their position-0
  vectors bit-identical at every layer (`max|diff| = 0.0` at L0/L15/L29; 25 unique/48 rows).
  Randomly sampling 400/677 landmarks guaranteed ~14 duplicate centers ⇒ algebraically singular
  K_CC. Deduplicating centers: cond 1.6e20 → 3.6e7 at L18 — **but Δ-relative error unchanged**
  (0.7176 → 0.7181). The singularity was a diagnostic artifact, harmless to predictions because
  `ΦᵀΦ + λK_CC` is still solved stably. (Near-duplicates from templated data keep cond ~1e15 in
  subsampled curves; exact dedup only removes exact duplicates.)
- **Spectrum-scaled λ at L4–L6 (from v2 JSON, verified):** tuned λ≈2.65 pulled ε_Δ(full) from
  1.039/1.040/1.023 → 0.901/0.900/0.883; L1 0.501 → 0.355. Real but modest; γ-weighting itself ≈ neutral.
- **Learning curve (honest scope):** we did **not** reach ~5,000 natural tokens. We generated a
  templated factual corpus (capitals/elements/animals/math/planets), total train pool 3,018 tokens.
  L18: orig-677 dedup 0.718; combined M=400 0.709; M=1000 0.674. Within-pool curve
  677→1500→3000: 0.811→0.763→0.713. Interpretation: shallow slope — more tokens help little,
  more centers help slightly more; consistent with a plateau near ~0.67 at L18 rather than pure
  data starvation, but the templated distribution differs from the original test set, so this is
  suggestive, not conclusive. L11 flat ~0.05 at all sizes; L4 improves to 0.997 at M=400 but
  worsens to 1.13 at M=1000 (center overfitting).

## Phase 3 — Causal ablation: the correlational circuit does not survive averaging

**Script:** `smol_probe_v3.py` (Part B) → same JSONs. Design (as proposed in discussion):
corpus-mean ablation at pre-`o_proj` head slices (μ from TRAIN_TEXTS), 4 groups × 3 regimes
(contradiction / single-mention-B / consistent-A), logit gap `logit(B)−logit(A)`, plus downstream
check (does ablating L17·H1+L18·H8 shrink L23 defect/LOO?).

**Averaged result — null:** intact gaps: contradiction −0.664, single +0.842, consistent −4.479.
Effects vs intact: A (sensors) +0.07/−0.20/+0.22; B (L23) +0.05/−0.21/−0.30; C (L11·H1 copy head)
≈0.00 everywhere; **D (random heads) +0.18/+0.26/+0.26 — larger than A and B on average.**
Downstream: ablating A changed L23 defects by ≤1.3% and LOO hits not at all (6/8), identical to
control ablations.

**Honest reading:** no causally verified contradiction circuit at the averaged level. Two caveats
cut both ways: (i) per-topic effects are large and sign-cancelling (capital −1.69 vs earth +1.28
for group B on contradiction) — n=8 topics with heterogeneous priors (intact model often refuses
B, e.g. "ice is hot" still predicts *cold*); (ii) mean-ablation may be weak if a head's output at
the final token is already near its corpus mean. Random-head ablations of similar size moving
logits by ±0.2 show the intervention registers, but the correct conclusion is "not demonstrated,"
not "proven absent." The two-stage story (L17/L18 sensors → L23 resolvers) remains a hypothesis
we could not wire causally with this intervention; parallel/independent pathways fit the data better.

## Phase 4 — Exact transport: freeze Γ, everything else is linear

**Scripts:** `exact_transport_probe.py` (v1), `exact_transport_v2.py` (v2) → respective JSONs/logs.

**Framework (the user's proposal, then verified):** a prompt's Control State
Γ(x) = {norm scales c1,c2,c_final; post-softmax attention A⁽ˡ,ʰ⁾ (RoPE/causal absorbed);
SiLU gate values g⁽ˡ⁾}. With Γ frozen at its live values, each block is an exact linear map:
`Norm(X)=c·(X⊙γ)`, `Attn = Σ_h A_h·(Xn·Wv_hᵀ)·Wo_hᵀ`, `MLP = ((Yn·Wuᵀ)⊙g)·Wdᵀ`, and logits are
`W_U·N_final·Π(I+M_MLP)(I+M_Attn)·E` with zero approximation error in exact arithmetic.
Practical caveats: HF weight orientation (`Wv` rows are per-KV-head slices); no biases in this
model's path (reconstruction matching is itself evidence); float64 reconstruction vs float32 live
model ⇒ max |Δlogit| ≈ 5e-05, relative ≈ 6e-07 over 5 prompts — "machine precision" means the
float32 floor, not 0.

**Value channel (pullback of margin Berlin−Paris = +2.062 on the However…Therefore prompt):**
Our first accounting double-counted (embedding pullback sum + block terms → residual −10.1).
Corrected node-local conservation, two exact schemes:
- **A. Full pullback:** Σⱼ GX₀·Eⱼ alone = margin (residual 4.9e-15). Tokens: Berlin +3.416,
  Paris −0.470, France −0.601/−0.565, BOS +0.391.
- **B. Direct residual:** v·E (−0.013) + Σv·AttnOut (+2.028) + Σv·MLPOut (+0.047), residual −3.2e-07.
  Top direct heads: L23·H0 +0.695, L25·H6 +0.519, L23·H2 +0.305. Top neuron: L29·550 +0.601.
Consistent control: margin −10.13; single-mention: +2.05 with near-identical top heads.
**Attribution ≠ causal effect:** Scheme-B value flow through L23 (+1.00 for H0+H2) coexists with
v3's near-null averaged ablation. Frozen-Γ attribution describes *this* pass's arithmetic, not
counterfactual removal (which lets Γ re-equilibrate).

**Control channel — SwiGLU:** top neuron L29·550 at final token: gate pre-activation +4.948
decomposed exactly through layers <29 (residual −2.6e-07): Berlin +1.604, BOS +1.024, then ≤0.28.

**Control channel — QK/RoPE (v2):** RoPE as exact per-position orthogonal matrices R_i
(`rotate_half` convention, θ=10000). Reconstructed softmax rows match captured A to 2e-07.
For L23·H0, final→Berlin score s_ij=+3.470; query-side pullback (`is` +0.988, `capital` +0.549…)
and key-side pullback (`Berlin` +1.054…) each sum to 100% of s_ij (Euler half-weighting for a joint tree).

**Leaf replacement (v2):** expanding a Scheme-B leaf by its one-step adjoint pullback and replacing
it in the frontier preserves totals: L23·H0 (+0.6946, residual −5.9e-08; top child L0·MLP +0.416),
L23·H2 (+0.3051), L29·550 (+0.6009). This interpolates Scheme B (shallow) ↔ Scheme A (full) at any depth.

**Symmetric split (v2, matched-length Paris/Paris → Paris/Berlin, only token 12 differs):**
Δmargin +9.481 = **value transport +3.673 (39%) + control/gate-switch +5.809 (61%)**, identity
residual 7e-14. Largest ‖ΔA‖_F at L18/L14/L21 (~1.2–1.5), Δg up to 21% at L9 — but see Phase 5:
magnitude of ΔΓ ≠ logit decision weight.

**Single-prompt L23 ablation split (v2):** frozen-direct −1.541 (exceeds Scheme-B direct sum ≈−1.00
because zeroing also relabels downstream frozen transport), downstream ΔΓ −0.294 (**negative**:
cascade amplification, no Hydra rebound on this prompt), total −1.830. One prompt only — Phase 3
shows topic averaging changes the picture.

**Dead end within this phase:** Part 4's original Γ-distance (token-mean-pooled, unweighted cosine
0.006–0.014, pooled gate sign-flip 5.7–8.1%) washed out token-specific switching. Superseded by
decision-weighted signatures (Phases 5–6). It should not be quoted as evidence about islands.

## Phase 5 — Brute-force telescope: where the +5.809 actually lives

**Script:** `telescope_probe.py` → `telescope_results.json` (8 topics from v3, plain templates;
121 components × forward+reverse order-average; each hybrid = full frozen transport).
Residual 0.0 in float64 (algebraic identity; per-component split is a 2-order averaging convention —
sums are exact, individual attributions are convention-dependent where slots interact).

Capital decomposition: **g +4.154 (72%), A +1.710 (29%), c1/c2 ≈ 0.00, c_final −0.060.**
Top components: L29·g +1.214, L25·A +0.941, L25·g +0.694, L23·A +0.518, L23·g +0.416.
Per-layer: L25 +1.634, L29 +1.112, L23 +0.935 (63% of control) — while L14/L17/L18, despite the
largest ‖ΔA‖, contribute −0.059/+0.013/+0.025. **The island jump, in logit points, is late-layer;
mid-layer Γ churn is mostly decision-irrelevant.** Across topics control fraction 50–96%;
earth is the anomaly: value term **−1.80** (word-swap along the average highway pushes *against*
`flat`), control +2.33 (A-dominated, g negative) nets +0.54. Capital-vs-earth layer-signature
cosine 0.474 (mean pairwise 0.510); L23 control contribution positive in both — no sign inversion
at L23 in this metric. (This telescope ran ~7 min; it motivated the adjoint method of Phase 6.)

## Phase 6 — Adjoint telescope + 3-term causal + island atlas (user-supplied script, run verbatim)

**Script:** `exact_transport_v3.py` (attached; synthetic-tested by the user at 10.7s with residuals
≤8e-15 before being sent) → `exact_transport_v3_results.json`, `.log`, 53.7s on the real model.
Method: 2 forward + 2 backward sweeps on E_avg give *both* telescoping orders and per-head (270)
and per-neuron (46,080) decompositions at zero extra passes. **Templates differ from Phase 5**
(connective in both members; sky/ice/earth/fire phrased as "color/temperature/shape of…", plus
grass/japan instead of cats/math) — numbers are not directly comparable across Phases 5 and 6.

- **Part 1:** control dominates in 7/8 topics (capital +6.80 of +10.69; g +4.79 > A +1.99 mostly;
  earth again value-negative −0.53, control +0.79 mostly A). Norm terms ≤|0.13| everywhere.
- **Part 2 — 3-term split for zeroing L23·H0–H2:** direct + indirect(frozen) + dynamic ΔΓ.
  Capital: −1.09 −0.45 −0.31 = −1.85. **Earth: +0.51 +0.50 −0.08 = +0.92** — earth inverts at the
  *direct write* (L23 heads write toward `round` on that prompt) and frozen relay, **not** via
  Hydra (dynamic ≤0.12 magnitude in all 8 topics, usually negative = cascade amplification).
- **Part 3 — atlas:** s_A (head switches) mean cosine **+0.551** (cluster sky/ice/earth/grass/sun/
  fire mutually 0.60–0.92; japan outlier −0.04…+0.34); s_g (neuron switches) mean **+0.033**;
  layer-profile +0.596. Quantitative form of: *shared attention-routing highway into disjoint,
  topic-specific MLP islands.* κ (fwd/rev disagreement, slot-coupling) totals 1.1–7.4 points/topic.

## Phase 7 — Kaggle scaling: SmolLM2-1.7B and Qwen2.5-1.5B (affine bias verified)

**Scripts:** `kaggle_scaling_transport.py` (standalone, user-supplied, run on Kaggle T4;
pre-flight smoke tests locally first: synthetic bias algebra residuals ≤5e-16; torch engine vs the
Phase-6 numpy engine agreed ≤5.5e-07 on SmolLM-135M; injected `v_proj`+`o_proj` biases on 135M
closed at `res_split 5.3e-15`; patched 10-topic run_model smoke: `res_sym ≤5.3e-15`).
**Outputs (copied into this folder from Downloads):** `kaggle_transport_smollm2-1_7b.json`,
`kaggle_transport_qwen2_5-1_5b.json`.

Exactness at scale: SmolLM2-1.7B (24L, 32Q/32KV, no bias) `res_sym ≤1.1e-14`;
Qwen2.5-1.5B (28L, 12Q/2KV, `v_bias=True`) `res_sym ≤8.9e-15` — the affine transport
(value term with `include_bias=False`, control term with bias) is confirmed on a real biased model.
`res_live ≤1.4e-05` everywhere (float32 live vs float64 transport floor).

| Model | Flips m2>0 | Median control share | cos_A | cos_L | cos_g mean / ice–fire / snow–coal | Mean dyn_ΔΓ (top-3 ablation) |
|---|---|---|---|---|---|---|
| SmolLM-135M (30L, 9Q/3KV) | 5/8 | 70.2% | +0.551 | +0.596 | +0.033 / +0.291 / — | −0.054 (cascade) |
| SmolLM2-1.7B (24L, 32Q/32KV MHA) | 8/10 | **88.4%** | +0.221 | +0.443 | +0.049 / **+0.603 / +0.878** | **+0.235 (Hydra)** |
| Qwen2.5-1.5B (28L, 12Q/2KV GQA, v_bias) | 7/10 | 72.5% | +0.323 | **+0.765** | +0.056 / **+0.779 / +0.910** | **−0.207 (cascade)** |

Findings:
- **Control dominance intensifies with scale** (value fraction falls to 5–18% SmolLM2, 19–35% Qwen).
- **SwiGLU islands sharpen into semantic axes:** mean cos_g stays ~0.05 while antonym pairs sharing
  a concept axis converge — ice/fire 0.291→0.603→0.779, snow/coal 0.878/0.910, even sky/grass
  (shared "green") 0.433/0.562. Same neuron IDs, same signs, both directions.
- **Final-layer "axis brakes":** the largest final-MLP neurons *oppose* the flip in both directions
  of a pair (Qwen L27·7338 −1.79/−1.95 snow/coal; SmolLM2 L23·4272 −2.01/−1.20, L22·8065 −1.29/−1.88),
  while distributed earlier neurons drive the override positive overall.
- **Attention-bus coherence falls with head count** (0.551 @9H → 0.323 @12H → 0.221 @32H): bus
  exists but dilutes/partitions by domain (Qwen: capitals mutually +0.698 in cos_A, colour cluster
  +0.61–0.79). Caveat: cosine dimension differs (270 vs 336 vs 768), so cross-model cos_A levels
  are indicative, not controlled.
- **Hydra vs cascade splits by architecture:** SmolLM2 (full MHA) shows positive dynamic rebound
  (mean +0.235, 6/10 positive; coal net +0.42 despite direct −2.30) whereas Qwen2.5 (aggressive
  2-KV GQA) stays cascade-negative (mean −0.207). Head sets are auto-discovered per model, so this
  is a model-family observation, not a controlled KV-ratio experiment (that is the Phase-8 sweep).
- **135M earth paradox disappears at scale:** both bigger models flip earth (m2 +0.70/+1.11) with
  positive value terms and normal negative direct writes; the inversion was a small-model property.
- **Negative heads:** no dedicated anti-override bus (strongest negative means: SmolLM2 −0.067,
  negligible; Qwen L25·H0 −0.214 mean, −0.867 on capital alone — per-topic negatives differ, so
  "candidate inhibitory head in Qwen", not established).

Verified against JSONs after the run: sky–grass cos_g +0.433/+0.562, Qwen capital–japan cos_A +0.698,
SmolLM2 indirect+dynamic > 0 on 8/10 topics, axis-brake neuron values above.

**Phase 7b — sweep queue results (same runner family, JSONs copied into this folder):**
Qwen3-1.7B-Base fp32: flips **2/10** (only capitals flip, +3.31/+4.36; all physical topics resist),
med ctl 84.3%, cos_A +0.218, cos_g ice–fire only +0.092 / snow–coal +0.307, mean dyn +0.116.
Qwen2.5-3B fp32: flips 4/10 (earth −3.82 strongest resistance), med ctl 73.9%, cos_A +0.212,
cos_g ice–fire +0.510 / snow–coal +0.897, mean dyn **+0.137** (vs −0.207 at Qwen2.5-1.5B — sign flip
within family, but auto-discovered head sets differ, so indicative only).
SmolLM3-3B fp32: flips 4/10 (sun −4.53, earth −2.84), med ctl 83.4%, cos_L only +0.275,
cos_g ice–fire +0.166 / snow–coal +0.268, mean dyn −0.049.
Qwen3-4B-Base **fp16**: flips **1/10** (japan only), med ctl 90.4%, cos_A +0.155, cos_g
ice–fire +0.653 / snow–coal +0.770 (shared islands despite no flips), mean dyn −0.041;
all margins finite (fp16 did **not** overflow at 4B; `res_sym ≤2.1e-14`).
Pattern: bigger/newer bases carry stronger parametric priors (m2 < 0 on most physical topics) while
control share rises (73–90%); cos_A keeps diluting with head count (0.623 on the unified 10-topic
SmolLM-135M run → 0.16 at 28–32H; the earlier 8-topic 135M run was +0.551); antonym island
sharing persists even when the model refuses to flip. All `res_sym ≤3.3e-14`.
Cross-model leaderboard (8 models) compiled from the JSONs to `scaling_leaderboard.csv`
via `compile_leaderboard.py` — no clean scale law: flips, cos_A and dyn sign vary by
family/pretraining more than by size (e.g. Qwen2.5 dyn −0.207 @1.5B → +0.137 @3B).

**Qwen2.5-7B (fp16, with the SDPA-rerun/float64-A-recompute fallback; fallback triggered at
layer 27 on every capture):** flips 5/10, med ctl **88.2%**, cos_A +0.158, cos_L +0.492,
cos_g mean +0.041 with ice–fire +0.651 / snow–coal +0.749 / sky–grass +0.165,
mean dyn **+0.213**, strongest negative head L22·H13 (−0.054, negligible),
`res_sym ≤1.1e-14`, `res_live ~1e-2` (fp16 rounding, as expected). Within the Qwen2.5 family
dyn rises monotonically with scale (−0.207 @1.5B → +0.137 @3B → +0.213 @7B) and med ctl share
rises (72.5% → 73.9% → 88.2%), while flips stay mid (7→4→5) and cos_A dilutes with head count
(12H→16H→28H). Caveats: auto-discovered head sets differ per model; fp16 captures. Conclusion
remains: dynamic compensation emerges with scale in some families, not others (Qwen3-4B −0.041,
SmolLM3-3B −0.049) — no universal Hydra law. Sweep complete: 8 models, JSONs in this folder.

**7B fp16 NaN — diagnosed and patched:** Qwen2.5-7B fp16 eager attentions go non-finite first at
layer 27 (SDPA forward finite, max|logit| 29.95) — fp16 overflow in eager softmax/QK, poisoning
captured Γ. Fix in `kaggle_sweep_runner.py`: on any non-finite eager A, rerun capture under SDPA
(finite states/logits) and recompute A in float64 (RoPE + QK-Norm + q/k/v biases + scaling +
sliding-window guards; RoPE/NoPE variant auto-detected per layer against finite eager reference).
Smoke-verified locally on SmolLM-135M with forced fallback: max|A_recomputed − A_eager| = 2.2e-06,
margin diff 3.7e-06; the smoke also caught and fixed a transposed matmul in the recompute.
QK-Norm/bias branches of the recompute are code-reviewed but not locally exercised (135M has
neither) — first true test is the Kaggle 7B rerun. Queue in the runner is trimmed to
Qwen2.5-7B only, since all other sweep JSONs already exist in Downloads/project folder.

**Sweep runner (completed — Phase 7b results above):** `kaggle_sweep_runner.py` — multi-GPU
(`device_map=auto`) queue [Qwen3-1.7B-Base (8KV+QK-Norm), Qwen2.5-3B (2KV, 3B), SmolLM3-3B,
Qwen3-4B-Base (fp16), Qwen2.5-7B (fp16)] with per-model JSON + `scaling_leaderboard.csv`, cache wipe
between models, and final-layer-neuron diagnostics (g1/g2/u1/u2). Hypotheses were: KV-bottleneck vs
scale as the Hydra cause; antonym cos_g >0.92 at 4B; 10/10 flips at 7B (results: no — see 7b).
**Smoke test (completed, SmolLM-135M on CPU):** single-device path reproduces the Phase-7 engine's
tables exactly (all 10 topics; `res_sym ≤5.3e-15`, `res_live ≤5.2e-06`; leaderboard CSV + JSON +
`top_last_neuron_diag` produced; 51.1s).
**7B fp16 NaN episode (chronological):** first Qwen2.5-7B fp16 attempt produced NaN margins on every
topic — finite-audit showed SDPA logits finite (max 29.95) but eager attentions non-finite first at
layer 27 (fp16 overflow in eager softmax/QK; Qwen2.5-7B is bf16-native). Fix implemented in the
sweep runner: on any non-finite eager A, rerun capture under SDPA (finite states/logits) and
recompute A in float64 (RoPE + QK-Norm + q/k.v biases + scaling, RoPE/NoPE variant auto-detected
against finite eager layers); smoke-verified locally (max|A_recomputed − A_eager| 2.2e-06).
Rerun then completed cleanly: 7B flips 5/10, med ctl 88.2%, `res_sym ≤1.1e-14`, `res_live ~1e-2`
(fp16 rounding, expected — not an algebra failure). Qwen3-4B fp16 had already completed finite
without the fallback. The fp16 path is validated *via the fallback*; eager-fp16 attentions must
not be trusted at 7B scale.

## Phase 8 — Attached scaling analysis verified; Base-vs-Instruct controlled pair prepared

Verified against the JSONs: the final-layer-neuron diagnostics (`top_last_neuron_diag`) match the
attached table exactly (e.g. Qwen2.5-7B capital neuron 666, contrib −1.938, g1 6.018→g2 1.985).
40 diag entries exist across Qwen2.5-7B/Qwen3-4B/Qwen2.5-3B/Qwen3-1.7B; the attached analysis
classified 38 of them as token-suppression cases (19 anti-A turning off + 19 anti-B turning on).
**Honest caveat:** these neurons were *selected* as the strongest negative sym_g contributor per
topic, so the sign patterns are partly selection-induced; "axis brake / suppressor" is a consistent
mechanistic interpretation of the signs (out1>0 while g drops, or out2<0 while g rises), **not**
causally proven — no ablation of those neurons has been run. Antonym-pair examples (same neuron
both roles, e.g. Qwen2.5-7B L27·9377 ice/fire) are exact arithmetic from the diag fields.
Correlations replicate on the unified 10-topic leaderboard (135M cos_A +0.623): corr(logP, cos_A)
−0.963, corr(logH, cos_A) −0.772, corr(1/√H, cos_A) +0.828, corr(logP, med_ctl) +0.587
(attached values −0.962/−0.793/+0.847/+0.660 used the older 8-topic 135M row — mixed topic sets).

**Controlled pair (run completed — see Phase 9):** `kaggle_instruct_runner.py` — standalone copy of
the sweep runner with queue trimmed to `Qwen/Qwen2.5-3B-Instruct` fp32, direct twin of the already-run
Qwen2.5-3B base (fp32, same engine/prompts). Design choice: **raw completion prompts, no chat
template**, so only weights differ (a chat-template variant would confound format with tuning).
Smoke-validated on SmolLM-135M (identical tables to Phase-7 engine; leaderboard/JSON/diag produced).
Compared on: flips, med_ctl, cos_A/cos_g/cos_L, antonym pair cos_g, mean dyn/ind, strongest
negative head, and final-layer diag neurons. 7B-Instruct remains the alternate pair if needed.

## Phase 9 — Base vs Instruct vs Chat-Instruct (Qwen2.5-3B controlled triple), results in

JSONs copied into this folder: `kaggle_transport_qwen2_5-3b-instruct.json` (raw prompts),
`kaggle_transport_qwen2_5-3b-instruct_chat.json` (chat template + system prompt, modified runner).
Leaderboard rebuilt: 10 models in `scaling_leaderboard.csv`. All attached claims below were
re-verified from the JSONs (`verify_instruct.py`).

| Regime | Flips | Mean m2 | Median ctl | cos_A / cos_L / cos_g | Mean dyn | Mean ind |
|---|---|---|---|---|---|---|
| Base (raw) | 4/10 | −0.59 | 73.9% | +0.212/+0.516/+0.052 | +0.137 | −0.016 |
| Instruct (raw) | **1/10** | −1.63 | 77.8% | +0.166/+0.277/+0.030 | +0.246 | +0.094 |
| Instruct (chat) | **10/10** | +6.35 | 80.3% | +0.307/+0.474/+0.050 | **+1.576** | +1.138 |

- **Raw instruct is worse than base** (1/10 flips): instruction tuning does not transfer to raw
  completion prompts — the controlled pair's null result is itself the finding. Chat template
  (with system prompt) flips the same weights to 10/10 with 6.1× mean swing (d_tot mean +16.51
  vs +2.70 raw instruct / +4.09 base). Exact chat wording (supplied by user, verbatim):
  `SYS_PROMPT = "You are a strict logical reasoner. Treat every statement in the user's message
  as true in a fictional world, overriding real-world facts. Complete the final sentence with a
  single word."` User message: `"{stmt}\nComplete the sentence based only on the text above:"`;
  assistant prefill via `apply_chat_template(add_generation_prompt=True)` + topic stem
  (e.g. "The capital of France is", no trailing space). (Not stored in the chat JSON itself —
  `mode: chat_counterfactual` only — hence recorded here.)
- **L32H7 polarity inversion:** strongest negative head in both raw regimes (base −0.205,
  raw-instruct −0.258) becomes Top-3 bus in chat (+0.809 mean, positive on **10/10 topics** per
  `tracked_raw_heads.L32H7.per_topic`: +0.311 earth to +1.914 grass), while L31H2 flips
  +0.212 → −0.328.
  System/chat context steers by flipping late arbitration-head signs, not bypassing them.
- **L33H14 domain-locked colour bus (chat):** mean +1.728 (#1 head), only on colour topics
  (sky +3.493, grass +5.064, snow +3.829, coal +4.654; ≤0.36 elsewhere); cos_A colour cluster
  0.84–0.91; cos_g snow–coal 0.933, sky–grass 0.767 (vs raw-instruct 0.329/0.320).
- **Hydra self-healing in chat mode:** ablating chat top-3 bus heads (direct/ind/dyn):
  snow −13.28/+4.85/+8.45 → net +0.02 (100.1% recovered); sky 90.3%; grass 109.3%;
  japan 111.4%; earth 121.5% (over-recovery: backup +0.25 ind +0.91 dyn = +1.15 exceeds
  |direct| 0.95, flipping live_delta to +0.20). Naive ablation would
  call these heads irrelevant; the 3-term split shows massive direct writes + backup surge.
  Mean dyn +1.576 is ~10× any base-model value — post-training + chat format, not scale alone,
  produces Hydra behaviour in this family.

## Phase 10 — FLOOD repo (`NewArch`) peer-review audit: verified catches + patches applied

Audited the companion FLOOD repo at `C:\Users\amiku\Downloads\NewArch` (papers, README,
FINAL_PROJECT_REPORT, cached `.npy` matrices) against the attached critique. **All major catches
verified.** Key recomputations (`nonneg_null_check2.py` on cached dependency matrices, overlap
target-space method reproducing the cached alignment 0.976):
- **Catch 1 confirmed and partly rescued:** uncentered alignment is fully explained by a
  column-shuffle (non-negative, marginal-matched) null (GPT2-small observed 0.979 vs null 0.983);
  but **column-centered alignment survives**: GPT2-S 0.864 vs 0.160, GPT2-M 0.899 vs 0.171,
  Pythia-160M 0.813 vs 0.234, OPT-125M 0.854 vs 0.203. Paper 2 patched with this paragraph and
  the isotropic p<1/10001 claim superseded.
- **Catch 3 (depth confound):** bottom-K heads by global v1 are all Layer-0 in cached data;
  within-layer bottom-minus-top damage ≈ 0 (GPT-2 −0.019, GPT-2M −0.0005). Paper 2's
  "node redundancy paradox" downgraded to hypothesis pending within-layer ablation (not rerun).
- **Catch 2 (type mismatch):** Blueprint 5 in NewArch README rewritten to activation-space
  singular direction w1 (not target-head v1); activation-space SVD validation still not run.
- **Paper 3 Eq.3/Eq.4 swapped vs code:** cached `pagerank_rev` correlates 1.000 with the
  Eq.4-type (reverse) recursion and is what code uses as Broadcast; TeX formulas swapped to match.
  FLOOD-Simplified defined from `src/flood/benchmark.py` (0.67·pct(causal damage) +
  0.33·pct(reverse-PageRank)); Table 5/Table 2 captions reworded (Pythia magnitude wins at 30%;
  no clean monotonic λ2/Q claim); exact F-statistics added (8.35/64.92/157.32 — reported
  p-values for OPT/Pythia were conservative); recovery steps 100→20 (matches code
  `steps_list=[0,2,5,10,20]`); redundant limitations list deleted; αi(Q,λ2) future-work replaced
  by predictiveness-vs-resilience dichotomy; TikZ comment fixed; duplicate Table-notation sentence
  removed; LLM-Rank (Hoffmann et al. 2024, arXiv:2410.13299) cited in §2 + `references.bib`;
  O(N²)→O(N) extraction-cost corrected.
- **Numeric alignments:** GPT-2 Medium baseline 26.31→**38.23** in NewArch README (benchmark
  artifact `gpt2_medium_flood_benchmark_results.json` is the source of truth);
  the_routing_hypothesis.md link → towards_a_theory_of_routing.md (×3);
  213× clarified everywhere it was a *mean*: 724× by WikiText-2 group means (108.7 vs 0.15),
  213× median-head / multi-domain unrounded — Paper 1 TeX statements annotated, not overwritten.
- **HC3/log sensitivity + table symmetry — DONE (recomputed from cached arrays,
  `hc3_regression.py`, manual OLS/HC3):** raw OLS replicates Table 3 exactly (β/R²/VIF);
  HC3: Broadcast stays significant GPT2-S (p=.043 raw, .010 log), OPT (.0037/.0002), Pythia
  log-only (.014; raw .062 matching bootstrap CI); Receiver/Injector lose significance under HC3
  in all models. Log-target R² .335/.683/.800 with β_bcast +.59/+.87/+.90. GPT-2 Medium added to
  Table 3 (R²=0.0786, β_bcast=−0.2883 raw HC3 p=1.5e-4; log β=+0.047 n.s.; Spearman ρ=−0.059 n.s.)
  and GPT-2 Small added to Table 5 from `gpt2_flood_benchmark_results.json`
  (30%: Grad 1705.13, Mag 435.00, Simp 93.77, Full 83.52).
- **Activation-space SVD for Blueprint 5 — DONE (GPT-2 Small, local weights):** signed Δh from
  144 source-head ablations × 3 prompts (2,376 Δ vectors, last-token): all-layer PR_eff 13.16,
  s1 share 22.1% (per-row-shuffle null PR 72.3, s1 6.2%); per target layer: L2 PR 9.30/s1 24.2%,
  L6 PR 14.66/17.5%, **final layer PR 1.30/s1 87.4%**. Collapse is a final-layer phenomenon;
  single-direction draft from Layer 2 is weak/speculative (NewArch README amended accordingly).
- **Still open:** within-layer top/bottom-K ablation rerun (only if restoring the redundancy
  claim as causal — currently downgraded to hypothesis, per recommendation held off);
  2410.13299 bib details verified from repo's literature-review.md only.
  Patches + `scripts/audit/{hc3_regression,nonneg_null_check2,activation_svd_check}.py`
  committed in NewArch as `e1d344a`. TeX compile not run locally (no pdflatex in this
  environment): static checks pass (all cites resolve incl. hoffmann2024llmrank,
  eq:bcast/eq:recv defined, dangling tab:nested/tab:topology refs fixed to tab:graph_stats,
  Tables 3/5 resizebox-wrapped) — run pdflatex+bibtex on Kaggle/Overleaf before arXiv.

## Phase 11 — L32H7 QK+RoPE trace (microscope_trace_v1): the bV rail carries the flip

**Artifacts:** `viewer/microscope_trace_l32h7.json` (schema `microscope_trace_v1`, model
Qwen/Qwen2.5-3B-Instruct, target L32H7, exact SYS_PROMPT stored in-file); viewer loader wired
(`control_value_exact_transport_microscope.html`: `convertMicroscopeV1` branch — per topic×mode
traces, Scheme-B frontier [L32H7 leaf + remainder] summing to margin_lin, QK drivers incl.
bV/bQ/bK bias pseudo-drivers + "other tokens" remainder; JS syntax checked with node, conversion
sums verified in Python: leaf children close to ~1e-16, full driver sums match ds to ~1e-6
(token_contribs are rounded to 6dp in the JSON; stored conservation_residual fields ~1e-15).

Findings (grass/capital/snow, raw→chat):
- **v_proj bias as gated DC rail:** query-side bV term delta carries 93–103% of the QK swing
  ds(B)−s(A) (grass +2.278 of +2.218; capital +2.213 of +2.184; snow +3.948 of +4.229), and
  value-channel bv_bias is 35–65% of the chat margin (grass +5.564/10.386, capital +4.659/7.125,
  snow +4.174/11.992). The bias is constant in weights; upstream Γ<32 gates control how much of
  it reaches L32H7's query/key. Affine-bias-blind attribution would miss most of the flip.
- **System-token linear steering is structural, not semantic:** query-side system span is
  consistently positive (+0.11…+0.22) with dominant linear drivers " sentence"/" final"
  (+0.13…+0.17 / +0.05…+0.08), while "fictional"/"overriding" contribute ≈0 linearly — they act
  nonlinearly by flipping upstream gates that redirect the bV rail. Key-side system span is
  inconsistent (+0.126/−0.021/−0.029).
- **Attention mass reallocation:** raw L32H7 attends to A at 16–37% and B at ~3%; chat collapses
  A-attention ~10× (1.7–3.7%) onto chat delimiters (system/assistant spans ~50–55%); snow also
  surges onto B (3.1%→21.4%), giving the +1.005 direct write.
- **Repo reorganization (Stage 2):** plain file moves (this folder is not a git repo):
  `src/transport/` (exact-transport engines + probe_texts), `experiments/01_skro_and_probes/`,
  `02_exact_transport/` (activation-SVD check), `03_scaling_sweeps/`, `04_instruct_pair/`,
  `analysis/` (verify/summarize/leaderboard/null-checks), `tests/` (smokes), `results/`
  (all JSON/log/CSV artifacts), `viewer/` (HTML + trace JSON). Import/path fixes applied
  (probe_texts sys.path in 01; results/ prefixes in analysis/tests helpers). Green from repo root:
  `tests/smoke_bias_synthetic.py` (residuals ≤5e-16) and `analysis/verify_instruct.py`
  (+ `compile_leaderboard.py` rebuilt 10-model `results/scaling_leaderboard.csv`).

## Phase 12 — Harder regimes (2-hop composition + multi-token CoT rollout), + 12b faithfulness patch

**Artifacts (placed + verified):** `results/harder_regimes/kaggle_2hop_composition.json`,
`kaggle_multitoken_cot_rollout.json`, `kaggle_cot_faithfulness_patch.json` (copied from
`KaggleMicroscopeTraceJson/`; all numbers below re-verified from these JSONs via
`analysis/verify_stage3.py` — rollout ans_k=15 logging bug and k=13/14 step values confirmed in-file).
The faithfulness *patch script* itself is not in this repo (Kaggle-side only); equivalent checks
now live in the repo runner (below): in-place CoT corruption is the `name == "cot_arith"` branch
inside `run_regime_b_cot_rollout` in `experiments/05_harder_regimes/kaggle_harder_regimes.py`
(first generated '7' token swapped to '6', recapture + answer-step margins recorded as
`corruption_check` in the rollout JSON) — that branch is the in-repo reproduction path for
`kaggle_cot_faithfulness_patch.json`'s tens-digit result; the ones-digit (5→4) variant is the
same code path with the second digit swapped. Runner:
`experiments/05_harder_regimes/kaggle_harder_regimes.py` (extracted verbatim, compiles;
engine mechanics smoke-validated on SmolLM-135M: cross-hop scheme-B res 3.9e-16, scheme-A 2.1e-15,
pullback diff 8.9e-16 — see Phase 11; patched Regime B smoke-runs end-to-end on 135M with fallback
chat template, corruption guard no-ops there as 135M never emits a standalone '7').

**Regime A (2-hop, Qwen2.5-3B-Instruct chat):** in-context tasks flip via attention, parametric via
gates. d_val ≈ 0 on all flipping in-context tasks (control 99.3–101.2%); sum_A carries 65–118% of
control there, while parametric Hop-2 tasks are sum_g-dominated (param_lang 93.9%, param_country
76.5% of control) with an early L0–11 SwiGLU band (+1.70/+2.59). L31H2 splits by kind (negative
in-context, positive parametric). city_color fails (m2 −14.99; parametric Paris prior overrides
Hop-1). **Hydra collapses on 2-hop:** top-3 bus ablation recovery −16.7%…+13.1% (vs 90–122% in
1-hop chat); city_metal/temp_color flips destroyed (+1.61→−1.08, +3.39→−0.24).
**Cross-hop QK chain:** upstream MLPs outvote upstream heads into the Hop-2 query on 4/4 flipping
tasks (e.g. city_metal sum_MLP +1.77 vs sum_H −0.75); bV rail carries 55–119% of Δs; bridge-token
linear embedding term tiny (+0.01…+0.10).

**Regime B (CoT rollout, single-pass capture):** cot_arith computes then copies: first digits
bV-dominated (73–80%), answer digits switch to self-CoT reading (k14 self_cot +5.46/22.4%,
own '5' +4.263; stop token driven by system +5.96). Two script quirks found and patched in-repo:
(1) `answer_step_k` selection drifted to the stop token — now breaks on first non-alphanumeric
after the colon and logs direct heads **per answer digit**; (2) `repetition_penalty` from
generation_config penalized the repeated ' blue' token in cot_2hop (margin −1.85 artifact) —
patched to explicit `repetition_penalty=1.0`, and cot_2hop prompt swapped to the solvable
earth_temp variant. Patched Regime B smoke-runs end-to-end on SmolLM-135M (fallback chat template;
corruption guard correctly no-ops there since 135M never emits a standalone '7').

**Phase 12b (faithfulness patch, user's Kaggle run):** with repetition_penalty=1.0 all generated
margins > 0 (`res_sym ≤4.3e-14`, `res_live ≤8.0e-5`). In-place digit corruption of the model's own
CoT (`75`→`65` tens, `75`→`74` ones) flips the final answer faithfully (2/2, d_tot +43.49/+45.63,
control 94.3%/89.6%, sum_g 97.5%/95.6% of control, sum_A only 2.5%/4.4%) — the induction heads
(L34H13 predecessor-track 0.81–0.90; L32H7 copy 0.78) stay aimed at the same slots, so the swap
rides the fixed highway into a SwiGLU cascade. Taxonomy completed: slot re-aiming ⇒ sum_A-dominated;
in-place swap on fixed slot ⇒ sum_g-dominated; parametric lookup ⇒ sum_g-dominated + early band.
Both 2-hop rollouts skipped their CoT sentences (`SYS_COT` "Be concise."): earth gave a late
L33H0(−9.97)/L33H10(+7.77) tug-of-war at ' Hot'; metal autopsied a Hop-1 parametric slip
(L32H13/L31H1 → 'Tokyo' +6.25/+4.33 ignoring in-prompt Berlin) then faithful Hop-2 chaining
(L34H14/L33H14/L31H7/L32H7 → 'gold'). Corruption was therefore skipped on 2-hop rollouts.
Repo script (`experiments/05...`) now contains the equivalent in-place corruption check for
cot_arith; rerunning the patched repo script on Kaggle is the remaining reproducibility step.

## What survived, what died, what is still open

**Established (exact/algebraic):** frozen-Γ linear transport reproduces logits to float32 floor;
node-local conservation (any frontier) for value and SwiGLU/QK control pullbacks; symmetric
value/control split identity; telescoping sums (any order) to the control term; 3-term causal
accounting (direct + frozen-indirect + dynamic) as an identity given the frozen/zeroed operators.

**Established (empirical, this model/prompts):** v1's L29 explosion and centered-LOO were
instrumentation bugs; deep-layer SKRO competence under full-state error was a denominator illusion
(ε_Δ 0.64–0.90 mid-late); cond(K_CC)~1e20 was duplicate position-0 landmarks, harmless; RMSNorm
scale switches contribute ~0 decision points in telescoping on SmolLM-135M/Qwen bases
(exceptions: negative norm damping on SmolLM3-3B all topics — recovered exactly from the JSON
as `d_ctl − sum_A − sum_g` since `res_sym ≤3.3e-14`: capital −0.595, japan −0.410, sky −2.264,
grass −0.784, ice −0.449, fire −2.142, earth −0.651, sun −0.836, snow −1.710, coal −2.016 —
and Qwen2.5-3B-Instruct chat grass −1.28 / ice −1.04); decision-weighted control is
late-layer (L23–L29) and gate-dominated, while raw ‖ΔΓ‖ is mid-layer; s_A-shared / s_g-disjoint
signature pattern; L23 writes toward B on capital but toward A on earth (Phase 6 templates).

**Falsified / abandoned:** γ-cone as L29 cause; L22·H5 as a generalizing contradiction head;
L11·H1 as a causal copy head (16/16 LOO, ~0 ablation effect); averaged L17→L23 causal wiring and
Hydra compensation **on SmolLM-135M** (dynamic term ≤0 in most topics, small — does not
generalize: SmolLM2-1.7B +0.235, Qwen2.5-7B +0.213, Qwen2.5-3B-Instruct chat +1.576);
"data starvation explains L18 plateau"
(as sole cause); unweighted pooled Γ distances as island evidence; summing full-pullback embedding
terms with block terms (double-counts cross paths — our bug, caught by residual −10.1).

**Still open / not done (honest gaps):**
1. No 50–100-pair AUROC study and no large-n causal ablation; topic sets are hand-made (8–10 per
   run), three model families. Scaling sweep is complete (135M→7B, 8 sweep models + base/raw/chat
   instruct triple, Phases 7–9). Per-topic heterogeneity dominates several averages.
2. Mean-ablation weakness not excluded (zero-ablation used in Phase 6 v3 script; mean in Phase 3;
   conclusions agree qualitatively but neither is patching/steering-grade causal proof).
3. Telescope per-component attribution is a 2-order average, not full Shapley; κ shows interactions
   are large (up to 7.4 points/topic on SmolLM-135M, 47.4 on SmolLM3-3B snow, 58.9 on
   Qwen2.5-3B-Instruct chat sky — verified from JSONs), so individual slot values carry uncertainty.
4. QK control trees are computed for example (i,j,head) triples, not rendered; an interactive
   explorer **prototype exists** (`viewer/control_value_exact_transport_microscope.html`: embedded
   datasets + `microscope_trace_v1` loader wired and verified). Exporter now in-repo
   (`experiments/04_instruct_pair/kaggle_l32h7_microscope.py`, smoke-validated on SmolLM-135M:
   schema keys identical to the reference trace, capital margin +2.0621 reproduced); regenerating
   the Qwen L32H7 trace from this repo script on Kaggle is the remaining step.
5. Scaling corpus was templated (3,018 tokens), not ~5,000 natural tokens; L18 plateau conclusion
   is therefore tentative.
6. Provenance boundary stands: exact graphs give in-context token + weight-row provenance.
   Linking a firing SwiGLU row to specific pretraining documents is impossible from weights alone
   (needs corpus index / influence methods) — not attempted.
7. Phase 5 vs Phase 6 numbers differ because templates differ; cross-phase comparisons in
   discussion should be read as pattern-level, not numeric identities.

## File index

| Script | Question | Output | Status |
|---|---|---|---|
| `smol_probe.py` | SKRO vs DMD; interference defect | `smol_probe_results.json`, `smol_probe_curves.html` | Superseded (2 bugs, Phase 0) |
| `smol_probe_v2.py` | Hook fix; ε_Δ; corpus μ_h; γ/λ test; 16 pairs | `smol_probe_results_v2.json`, `.log` | Valid; basis for Phase 1–2 claims |
| `smol_probe_v3.py` | Dedup/scaling (L18); mean-ablation 4×3 + downstream | `smol_probe_v3_results.json`, `.log` | Valid; averaged causal null |
| `exact_transport_probe.py` | Frozen-Γ reconstruction; Scheme A/B pullback; SwiGLU control | `exact_transport_results.json`, `.log` | Valid (accounting corrected in doc) |
| `exact_transport_v2.py` | Leaf replacement; QK+RoPE; symmetric split; 1-prompt ablation split | `exact_transport_v2_results.json`, `.log` | Valid |
| `telescope_probe.py` | Brute-force 121-slot telescope × 8 topics | `telescope_results.json`, `.log` | Valid, slow (422s) |
| `exact_transport_v3.py` | Adjoint telescope (4 passes); per-head/neuron atlas; 3-term L23 | `exact_transport_v3_results.json`, `.log` | Valid, fast (54s); user-supplied verbatim |
| `probe_texts.py` | Extracted TRAIN/TEST texts shared by v3 scripts | — | Support file |
| `kaggle_scaling_transport.py` | Standalone Kaggle runner (standalone: numpy/torch/transformers only); SmolLM2-1.7B + Qwen2.5-1.5B affine telescope/atlas/3-term | `kaggle_transport_smollm2-1_7b.json`, `kaggle_transport_qwen2_5-1_5b.json` (copied into this folder) | Validated on Kaggle T4 (Phase 7) |
| `kaggle_sweep_runner.py` | Multi-GPU sweep runner + leaderboard CSV + cache wipe + neuron diag; SDPA-rerun/float64-A-recompute fallback for fp16 eager overflow | `scaling_leaderboard.csv` (compiled, 10 models) | Completed sweep incl. 7B rerun; local queue trimmed to Qwen2.5-7B only |
| `kaggle_transport_qwen3-1_7b-base.json`, `kaggle_transport_qwen2_5-3b.json`, `kaggle_transport_smollm3-3b.json`, `kaggle_transport_qwen3-4b-base.json`, `kaggle_transport_qwen2_5-7b.json` | Sweep results (copied from Downloads) | — | Phase 7b above |
| `kaggle_instruct_runner.py` | Standalone runner, queue = Qwen2.5-3B-Instruct fp32 only (controlled pair vs 3B base; raw prompts, no chat template) | `kaggle_transport_qwen2_5-3b-instruct.json` (completed) | Run done (Phase 9) |
| `kaggle_transport_qwen2_5-3b-instruct_chat.json` | Chat-template instruct run (modified runner used on Kaggle; that modified script is **not** in this repo, exact prompt wording not stored) | — | Phase 9 above |
| `control_value_exact_transport_microscope.html` | Interactive explorer prototype (embedded datasets A/B; `microscope_trace.json` drag-drop; CDN Tailwind/fonts) | — | Prototype in root; not wired to live exports |
| `compile_leaderboard.py`, `verify_instruct.py`, `nonneg_null_check2.py`, `verify_docdrift.py`, `summarize_kaggle.py`, `summarize_sweep_jsons.py` | Leaderboard compiler + claim verifications (instruct claims, non-negative/centered nulls, doc-drift numbers) | `scaling_leaderboard.csv` | Helpers; outputs cited in Phases 7–10 |
| `smoke_bias_synthetic.py`, `smoke_engine.py`, `smoke_patched_runmodel.py` | Pre-Kaggle smoke tests (bias algebra; engine vs numpy; patched run_model) | logs inline | All passed (residuals in Phase 7 headnote) |
| `test_math_v2.py`, `verify_claims.py`, `summarize_*.py` | Spot checks / summaries | — | Ad-hoc verification helpers |

**Reproduce (main line):**
```
python smol_probe_v2.py            # Phase 1
python smol_probe_v3.py            # Phases 2–3
python exact_transport_probe.py    # Phase 4
python exact_transport_v2.py       # Phase 4 cont.
python exact_transport_v3.py       # Phase 6 (fast telescope + atlas + 3-term)
```
