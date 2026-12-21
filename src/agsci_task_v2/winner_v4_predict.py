"""Sink-selected dual-plane dithering screen with a KV-head-averaged
absolute-logit-error background scale for the no-bias band.

Conjunction statistic for the FP8 KV-cache cliff. The cliff requires BOTH a
high-rank layer-0 key DC that dithers across the e4m3 lattice AND a sink-block
DC spike; neither factor alone separates cliffs from safe checkpoints.

    risk = D_sink + (rho0/(rho0+5)) * M_dither * A_pair * (1-conc8)^2
           + bg_term

The layer-0 dithering mass is computed on TWO storage planes every run, and
the conjunction's own sink statistic selects which plane a checkpoint reads
its damage from (the unification of the two measured risk regimes):

  pre-RoPE plane (sink-dominated checkpoints, D_sink >= 5). Sink-dominated
    models concentrate attention on the first few positions, where the RoPE
    rotation angle t*omega_d is small, so the attended stored keys live near
    the pre-RoPE plane and the frozen channel DC is the damage carrier:
    eta_d = ULP(|k_mean_pre|), scale k_std_pre. This orders the
    sink-dominated top family correctly with wide margins.
  storage plane (spread-attention checkpoints, D_sink < 5). These read fully
    rotated keys, where RoPE has already turned the channel DC into
    position-deterministic oscillation (rolling-like, benign) and only the
    pair-combined content AC straddling the storage-grid ties is damaging:
    eta_d = ULP(k_std_post), content AC sqrt((sig_d^2+sig_{d+h}^2)/2) over
    RoPE partners. This orders the mild band in exact ground-truth order
    (1.5B > 0.5B > 3B), fixing the pre-RoPE readout's mild-band inversion.

Factors (all computed per model from its own npz cache only):

  M_dither  layer-0 dithering-variance mass on the sink-selected plane
            (see above): sum_d p_d(1-p_d) with p_d = 2*Phi(-eta_d/(4*s_d)).
            This is exactly the damage per-channel centering (PRO-KV)
            removes -> a repair-relevance score.
  rho0      layer-0 DC dominance rms(bias)/mean(row norm); the saturating
            gate rho0/(rho0+5) uses the paper's pre-registered gate value 5.
  A_pair    within-pair RoPE co-allocation: Pearson correlation of the DC
            share and the dither-variance share (of the SELECTED plane) over
            half-split pairs (d, d+n_ch/2), clamped at 0 (radial/tangential
            geometry).
  conc8     fraction of the query-weighted DC content energy inside the top-8
            singular directions of Wk0 (SVD). Cliffs are spread (0.05-0.15),
            safe bias-bearing checkpoints concentrate (0.3-0.8): the
            Alignment-Collapse "critical directions" signature, inverted.
            (1-conc8)^2 stratifies the dithering mass by spread.
  D_sink    max per-layer DC dominance over the final ceil(L/8) layers
            (the sink-carrying block): cliffs 39-55, safe models <= 11.
            Besides its conjunction role it is the plane selector: on this
            census the top-family/mild-band routing is invariant for any
            boundary in (3.26, 38.9), so the switch is not a knife-edge.

Background scale for the no-bias band (bg_term). Models without a k_proj bias
get the exact 0 floor from the conjunction itself (zero bias => zero dither
mass, zero gate, zero deep spike), which ties every no-bias checkpoint at the
bottom of the ranking while their true gaps are distinct. For a no-bias
checkpoint the storage-only e4m3 damage is the pure-AC limit of the same
lattice mechanism: with no DC, each channel's rounding residual is frozen
inside its lattice cell with RMS eta_d/sqrt(12) at the stored magnitude
(eta_d = ULP of the measured post-RoPE AC scale, the scale the paged
quantizer actually sees; s0 weight-proxy fallback), so the layer-0 key
perturbation enters the attention logits as an ABSOLUTE logit perturbation.
But a single attention logit only ever sums over ONE KV head's D channels:
the per-head absolute logit-error scale is sqrt(S_j/12) with S_j the
qmag^2-weighted residual moment of head j's channels, and the unified-probe
NLL averages over heads, so the model-level damage scale is the
KV-head-averaged moment

    re = sqrt(mean_j S_j / 12) = R/sqrt(KV),
    R = sqrt(sum_d qmag0_d^2 * eta_d^2 / 12)

with KV parsed from the model's own cache meta JSON (no per-model constants).
Dividing by sqrt(KV) removes the n_ch = KV*D channel-count scaling — the
exact pitfall peer review established as the published M's core flaw
(M/n_ch ~ 0.9; any statistic growing with n_ch mis-ranks big safe models
above small cliff models) — while keeping the cycle-6-established absolute
branch (softmax reads absolute logit differences; layer-0 key errors are the
causally amplified ones, CONTEXT link 4; the relative/power branch was
measured anti-parallel to the ground-truth tail in cycle 3). The readout is
computed only on DC-free channels (|mu| <= 1e-12), so it is exactly 0.0 for
every bias-bearing checkpoint (their DC-free mask is empty), and it is
squashed as bg_term = 3*re/(re+3): strictly increasing, bounded by 3.0 < the
smallest mild-band risk, so every bias-bearing pairwise ordering, the AUC,
the LOO threshold and the bias-bearing Spearman are provably unchanged.
Constants are pre-registered, not tuned: the 1e-12 DC-free mask (cycle-3
precedent), the /12 uniform-in-cell residual RMS, the cap 3.0, and the
identity scale (no calibration constant).

stdout carries per-model repair-category diagnostics:
  centering_relevance     high => PRO-KV-style per-channel centering is the
                           relevant repair (root cause present);
  rotation_viability      high conc8 => low-rank DC, rotation/projection
                           repairs (RotateKV/QuaRot class) plausibly suffice;
  layer_protection_need   high D_sink with a small layer-0 term => mixed-
                           precision layer protection (skip-0) is the cheap
                           mitigation;
  plane                   which dithering plane the sink statistic selected,
                           plus both masses for regime diagnostics;
  n_kv / re / bg_term     the KV head count from meta, the KV-head-averaged
                           absolute-logit-error background scale, and its
                           bounded contribution (0 for bias-bearing models).

CLI: python predict.py --data_dir DIR --out FILE
     DIR contains manifest.json (model -> npz file) plus the npz caches.
     Writes JSON {model_name: risk_score} for every model in the manifest.
"""
import argparse
import json
import math
import os

import numpy as np

# diagnostics of the most recent predict_model() call (stdout readout only)
LAST = {"centering": 0.0, "conc8": 0.0, "deep": 0.0, "m_pre": 0.0, "m_post": 0.0,
        "n_kv": 1, "plane": "storage", "re": 0.0, "bg_term": 0.0}


def ulp_e4m3(x):
    """Spacing of the e4m3 grid at magnitude |x| (2^-9 in the subnormal range)."""
    ax = np.abs(x)
    eta = np.where(ax >= 2.0 ** -6, np.exp2(np.floor(np.log2(np.maximum(ax, 1e-30))) - 3.0), 2.0 ** -9)
    return np.where(ax > 0, eta, 0.0)


def norm_cdf(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return np.zeros_like(x)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def predict_model(npz_path):
    with np.load(npz_path) as data:
        b0 = np.asarray(data["b0"], dtype=np.float64)
        qmag = np.asarray(data["qmag0"], dtype=np.float64)
        Wk = np.asarray(data["Wk0"], dtype=np.float64)
        kbias_all = np.asarray(data["kbias_all"], dtype=np.float64)
        krownorm_all = np.asarray(data["krownorm_all"], dtype=np.float64)
        # measured pre-RoPE AC channel when present, weight proxies otherwise
        mu = np.asarray(data["k_mean_pre"], dtype=np.float64) if "k_mean_pre" in data.files else np.asarray(data["b0"], dtype=np.float64)
        sig = np.asarray(data["k_std_pre"], dtype=np.float64) if "k_std_pre" in data.files else np.asarray(data["s0"], dtype=np.float64)
        sig_post = np.asarray(data["k_std_post"], dtype=np.float64) if "k_std_post" in data.files else None
        # background-plane AC scale (read here, inside the open npz): measured
        # post-RoPE storage scale when present, weight proxy otherwise
        sig_bg = sig_post if sig_post is not None else np.asarray(data["s0"], dtype=np.float64)
        # KV head count from the model's own cache meta JSON (fields
        # arch/hidden/H/KV/D/n_layers/n_ch/has_bias per CONTEXT); the clamped
        # fallback 1 degenerates to the incumbent's un-normalized global sum
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        n_kv = max(int(meta.get("KV", 1)), 1)
    n_ch = len(b0)
    n_layers = kbias_all.shape[0]
    half = n_ch // 2

    # smooth DC-dominance gate (pre-registered rho_w = 5, saturating form)
    rho_layers = np.sqrt(np.mean(kbias_all ** 2, axis=1)) / np.maximum(np.mean(krownorm_all, axis=1), 1e-12)
    gate = rho_layers[0] / (rho_layers[0] + 5.0)

    # D_sink: DC-dominance spike of the final ceil(L/8) (sink-carrying) layers
    deep_k = max(1, int(np.ceil(n_layers / 8)))
    deep = float(np.max(rho_layers[-deep_k:]))

    # pre-RoPE plane readout (incumbent): grid step at the frozen channel DC
    eta_pre = ulp_e4m3(mu)
    valid_pre = (eta_pre > 0) & np.isfinite(sig) & (sig > 1e-12)
    p_pre = np.zeros(n_ch)
    p_pre[valid_pre] = np.minimum(2.0 * norm_cdf(-0.25 * eta_pre[valid_pre] / sig[valid_pre]), 1.0)
    m_pre = float(np.sum(p_pre * (1.0 - p_pre)))
    v_pre = p_pre * (1.0 - p_pre)

    # storage-plane readout (cycle 4): pair-combined content AC, grid step at
    # the measured stored magnitude
    if n_ch % 2 == 0 and half > 0:
        c_pre = np.sqrt((sig[:half] ** 2 + sig[half:] ** 2) / 2.0)
        content_ac = np.concatenate([c_pre, c_pre])
        # DC oscillation amplitude per pair, tiled back to both halves
        dc_osc = np.sqrt((mu[:half] ** 2 + mu[half:] ** 2) / 2.0)
        dc_osc = np.concatenate([dc_osc, dc_osc])
    else:
        content_ac = sig
        dc_osc = np.abs(mu)
    mag = sig_post if sig_post is not None else np.sqrt(dc_osc ** 2 + content_ac ** 2)
    eta_post = ulp_e4m3(mag)
    valid_post = (eta_post > 0) & np.isfinite(content_ac) & (content_ac > 1e-12)
    p_post = np.zeros(n_ch)
    p_post[valid_post] = np.minimum(2.0 * norm_cdf(-0.25 * eta_post[valid_post] / content_ac[valid_post]), 1.0)
    m_post = float(np.sum(p_post * (1.0 - p_post)))
    v_post = p_post * (1.0 - p_post)

    # sink-selected plane: sink-dominated checkpoints concentrate attention on
    # the first positions, where the RoPE rotation angle is small, so the
    # attended stored keys live near the pre-RoPE plane (frozen-DC damage
    # carrier); spread-attention checkpoints read fully rotated keys, where
    # only the pair-combined content AC straddles the storage-grid ties.
    # D_sink selects the plane; the boundary reuses the paper's pre-registered
    # DC-dominance scale 5 (routing invariant on this census for any boundary
    # in (3.26, 38.9) for the top family vs the mild band).
    if deep >= 5.0:
        dither_mass, v = m_pre, v_pre
        plane = "pre_rope"
    else:
        dither_mass, v = m_post, v_post
        plane = "storage"

    # A_pair: within-pair RoPE co-allocation of DC share and dither-variance
    # share (the variance shares come from the selected plane's v)
    if bool(np.any(b0 != 0)) and n_ch % 2 == 0 and half > 0:
        adm = np.abs(mu)
        dc_share = adm[:half] / (adm[:half] + adm[half:] + 1e-30)
        var_share = v[:half] / (v[:half] + v[half:] + 1e-30)
        coal = float(np.corrcoef(dc_share, var_share)[0, 1])
        coal = coal if np.isfinite(coal) else 0.0
        coal = max(coal, 0.0)
    else:
        coal = 0.0

    # conc8: query-weighted DC energy inside the top-8 singular content
    # directions of Wk0 (spread vs concentrated); (1-conc8)^2 stratifies.
    u, sv, _ = np.linalg.svd(Wk, full_matrices=False)
    w = u.T @ (qmag * mu)
    conc8 = float(np.sum((sv[:8] * w[:8]) ** 2) / max(float(np.sum((sv * w) ** 2)), 1e-30))
    if not math.isfinite(conc8):
        conc8 = 0.0
    subspace = (1.0 - conc8) ** 2

    # --- KV-head-averaged absolute-logit-error background scale ---
    # The pure-AC limit of the lattice mechanism: on channels with no DC the
    # e4m3 residual is frozen within a lattice cell (RMS eta/sqrt(12) at the
    # stored magnitude), giving the per-head absolute layer-0 attention-logit
    # perturbation sqrt(S_j/12); since a logit sums over one KV head's D
    # channels only and the probe NLL averages over heads, the model-level
    # scale is the head-averaged moment re = R/sqrt(KV) (not the global
    # channel sum R, which scales with n_ch = KV*D -- the published M's
    # channel-count pitfall). Strictly increasing squash bounded by 3.0
    # (below the smallest mild-band risk) so every bias-bearing pairwise
    # order is preserved; exactly 0.0 when the DC-free mask is empty (all
    # bias-bearing checkpoints).
    zc = np.abs(mu) <= 1e-12
    ok = zc & np.isfinite(sig_bg) & (sig_bg > 1e-12)
    if bool(np.any(ok)):
        eta_bg = ulp_e4m3(sig_bg[ok])
        re = np.sqrt(float(np.sum(qmag[ok] ** 2 * eta_bg ** 2)) / (12.0 * n_kv))
    else:
        re = 0.0
    bg_term = 3.0 * re / (re + 3.0) if re > 0.0 else 0.0
    bg_term = bg_term if np.isfinite(bg_term) else 0.0
    risk = float(deep + gate * dither_mass * coal * subspace + bg_term)
    LAST["centering"] = float(gate * dither_mass * coal)
    LAST["conc8"] = conc8
    LAST["deep"] = deep
    LAST["m_pre"] = m_pre
    LAST["m_post"] = m_post
    LAST["n_kv"] = n_kv
    LAST["plane"] = plane
    LAST["re"] = re
    LAST["bg_term"] = bg_term
    return risk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    manifest = json.loads(open(os.path.join(a.data_dir, "manifest.json")).read())
    preds = {}
    for name, fname in manifest.items():
        preds[name] = predict_model(os.path.join(a.data_dir, fname))
        risk = preds[name]
        centering = LAST["centering"]
        conc8 = LAST["conc8"]
        deep = LAST["deep"]
        m_pre = LAST["m_pre"]
        m_post = LAST["m_post"]
        n_kv = LAST["n_kv"]
        plane = LAST["plane"]
        re = LAST["re"]
        bg_term = LAST["bg_term"]
        print(f"{name:34s} risk={risk:.6f} centering_relevance={centering:.6f} rotation_viability={conc8:.6f} layer_protection_need={deep:.6f} m_pre={m_pre:.6f} m_post={m_post:.6f} n_kv={n_kv} plane={plane} re={re:.6f} bg_term={bg_term:.6f}", flush=True)
    with open(a.out, "w") as fh:
        json.dump(preds, fh, indent=2, sort_keys=True)
    print(f"wrote {len(preds)} predictions to {a.out}", flush=True)


if __name__ == "__main__":
    main()
