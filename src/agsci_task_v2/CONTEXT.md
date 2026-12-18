# Mechanism context for the FP8-KV-cliff predictor task

This file is background knowledge distilled from 53 experimental iterations of
the F12 project (topicF12). Use it to design better statistics; do not treat it
as ground truth for per-model outcomes — predictions must come from the cached
weights.

## The phenomenon

Storage-only FP8 (e4m3) KV caches — the default unscaled production path in
vLLM-style engines — silently destroy some checkpoints (perplexity 5 → 50+,
RAG retrieval 87% → 7%, GSM8K 82% → 6%) while leaving others bit-identical
in quality. The damage is fully localized to **layer-0 keys**: keeping one
layer in bf16 restores quality; the same is not true for any other layer, for
sink positions, or for deep sink-carrying layers.

## Established mechanism chain (each link has causal evidence)

1. **Necessary condition — trained DC.** Layer-0 `k_proj.bias` b creates a
   channel-wise DC offset: post-RoPE keys are approximately `W_k h_t + b`
   rotated, so each key channel carries a large token-independent component
   plus a small AC part. Zeroing the bias (and re-healing the model) removes
   the FP8 gap; injecting a norm-matched random-direction bias into a safe
   architecture does **not** create a cliff (bias presence is not sufficient).
2. **The carrier is the lattice residual, not noise power.** SQNR is *high*
   in cliff models (≈30 dB): simple signal-to-noise explanations fail. The
   damage comes from the *structure* of the e4m3 rounding residual: for a
   channel with DC µ and AC x_t, the residual `round(µ+x_t) − (µ+x_t)` is a
   deterministic function of the value, so all tokens whose AC falls inside
   the same lattice cell receive the *same* systematic distortion. Rolling the
   residual across tokens (preserving magnitude statistics) removes most of
   the damage; rescaling e5m2's larger residual to e4m3 magnitude also
   reduces it. The residual couples to content through the DC cluster.
3. **Floating-point step law.** e4m3's grid spacing is proportional to the
   magnitude (η = 2^(⌊log2|µ|⌋−3) per channel): the DC occupies the mantissa,
   and small AC rides on a large step. Uniform grids with per-channel
   zero-points (asymmetric INT8) are immune because the step is
   magnitude-independent and the zero-point absorbs the DC. MXFP8/NVFP4 block
   floats are vulnerable. e5m2 is *not* uniformly safer than e4m3 — the α
   ladder shows binade-step cliffs for both, and the native operating point is
   grid luck (with matched BF16 baselines, e5m2's worst Δ over the α scan is
   ~2.4 vs e4m3's ~4.0 on the cliff model).
4. **Amplification is layer-0-specific.** Injecting AC-calibrated noise into
   layer-0 keys destroys the model; the same noise in any other layer is
   harmless. (The earlier "216× amplifier" number was total-RMS-calibrated,
   which over-injects at layer 0 where DC dominates — the amplifier is real but
   the 216× magnitude was a calibration artifact.)

## The published predictor M and its known flaws

M = Σ_d 2Φ(−dist_d/s_d), where dist_d = (0.5 − |f_d − 0.5|)·η_d is computed
from the phase f_d = frac(|b_d|/η_d) of the DC inside its lattice cell, and
s_d = ||W_k[d,:]||₂ is the AC scale proxy. Flaws established by peer review
(the baseline program_0 implements exactly this M):

- The published dist_d formula actually measures the distance to the nearest
  *grid point*, not to the nearest *tie* (rounding half-way point). The
  correct tie distance is |0.5 − f_d|·η_d. Under either definition M changes
  by <1.3% — M is nearly phase-insensitive.
- 82–96% of M's mass comes from channels where η_d ≤ s_d (ULP no larger than
  the AC scale), where phase is meaningless. M is dominated by channel
  *counting*: M/n_ch ≈ 0.9 for essentially every bias-bearing model, so M
  cannot rank within the family that matters and breaks across
  scales/architectures (bigger models have more channels, hence bigger M,
  regardless of risk).
- The bias-norm readout (‖b‖, used by a vLLM PR surveying 1009 models with
  threshold ≈30) is an even simpler competitor: it separates the trivial
  no-bias models but not the interesting cases.

## Statistics already tried (don't just re-derive these)

| statistic | definition | verdict |
|---|---|---|
| M / flip_mass | Σ_d 2Φ(−dist_d/s_d) | the baseline; ≈ channel count |
| pred_u | Σ_d η_d²·Pflip_d·(1−Pflip_d) | no better |
| pred_q | Σ_d qmag_d²·η_d²·Pflip_d(1−Pflip_d) | query-weighted; *worse* (AUC 0.125 on hard pairs) |
| pred_q_norm | pred_q / Σ qmag² | no better |
| dc_norm | ‖b‖ | separates no-bias only |
| dc_over_ac_w | rms(b)/mean(s) | non-monotone with damage |
| router rank ratio | attention effective-rank L0 vs mid layers | post-hoc proxy; fails to extrapolate (ρ=0.19) |
| dist to tie (fixed formula) | \|0.5−f_d\|·η_d | changes M by <1.3% |

## What the caches contain (per model npz)

- `b0`, `s0`, `qmag0` — layer-0 k bias, ‖W_k row‖, GQA-summed query magnitude
  per KV channel (float64, length n_ch).
- `Wk0` — the full layer-0 k_proj weight matrix (n_ch × hidden, float32).
  Enables directional / rank / covariance statistics beyond row norms.
- `vbias0`, `vrownorm0` — layer-0 v_proj bias and row norms (V was repeatedly
  shown innocent, but available for verification).
- `kbias_all`, `krownorm_all`, `qmag_all` — per-layer (L × n_ch) versions.
  Layer indices are 0-based; layer 0 is the known epicenter, and DC decays
  with depth — cross-layer *contrast* statistics are unexplored.
- `meta` — JSON string: arch, hidden, H, KV, D, n_layers, n_ch, has_bias.

The 13 checkpoints span several architectures and scales, with and without
k_proj bias, MHA/GQA, fused and separate projections. The evaluation set
contains cliff models (gap ≥ 0.5), mild models, and safe models — including
bias-bearing safe ones, so "bias presence" alone cannot solve the task.

## Pitfalls from the review that a good predictor should survive

- Scale/architecture invariance: any statistic that grows with n_ch or hidden
  size will rank big safe models above small cliff models.
- In-sample thresholds: the LOO component re-fits the threshold on held-out
  data; a statistic that only separates trivial cases will not transfer.
- The four no-bias models make AUC look easy; the bias-bearing subset is
  where the science is.

---

## Campaign 1 outcome and the open problems (2026-12-16/18, read before proposing ideas)

A first 20-cycle campaign on the 13-checkpoint weight-only version of this
task converged on a coherent logit-error ratio (0.760) and discovered that a
textbook Bennett NSR nearly ties (0.759). Six rounds of adversarial review
and two external reviews then established, with experiments:

1. **The gated M (paper Eq. 8) beats all weight-only refinements** on the
   registered set (0.825, exact permutation p=0.0425 on the 13-set), is
   window-robust, but its ranking does not transfer fully: the held-out
   Qwen2.5-3B ranks 5th of 9 (9-model rho 0.824 vs weight-only 0.661), and
   glm-4-9b-chat (untouched family, rho_w=4.01) is correctly predicted safe.
2. **Phase is not load-bearing** for ranking at either scale: removing the
   lattice-phase term entirely retains rho 0.826 (of 0.898) at the measured
   scale. The surviving carrier is the per-channel eta/AC distribution read
   through a bounded saturating functional (sum of 2*Phi(-eta_d/s_d)); a hard
   count frac(eta>AC) FAILS (rho -0.05; 0.5B is the counterexample), and the
   Bennett mean form fails (tail-dominated). Why the bounded-readout shape
   ranks is unexplained.
3. **The measured pre-RoPE AC scale is the right scale**: with it the gate
   reaches 0.933 (rho_bias 0.898, p=0.0026, capture-window robust). The
   weight row-norm proxy is per-channel anti-correlated with the measured
   post-RoPE std (a RoPE artifact: constant DC rotated into oscillation) and
   only weakly correlated pre-RoPE.
4. **Open problems worth attacking** (none solved):
   a. The **3B anomaly**: Qwen2.5-3B has near-zero probe gap (and MuSiQue
      collapse at application level) but weight statistics that look
      cliff-like. No statistic so far ranks it correctly at the bottom.
   b. **Dithering vs frozen residuals**: pflip high means the residual
      flips across tokens; low means frozen/systematic. The ranking signal
      lives in this distribution shape, but the causal reading is open.
   c. Can anything combine the weight channel and the measured-AC channel
      to beat 0.828 (gate + pre-AC) on this 15-checkpoint set, and fix the
      3B ranking?
5. **Ground-truth caveats**: gaps are single-window; window sensitivity is
   material (see paper); 3B's application-level collapse vs zero probe gap
   makes its label definition-bound.

## Measured-AC availability in this task's caches

- k_std_pre / k_mean_pre: the 7 Qwen-family checkpoints (incl. 3B).
- k_std_post: 14 of 15 checkpoints (all but glm-4-9b-chat, whose legacy
  cache layout made the capture invalid; treat as absent).
- Absent arrays must not crash your program.
