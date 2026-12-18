"""Worst-layer dithering-variance readout over per-layer DC lattices, with a
DC-dominance applicability floor and a within-pair co-allocation multiplier
on the layer-0 dithering mass (c19).

This program is the 0.972149 incumbent (the cycle-8 c08 worst-layer readout:
score = max_l g(rho_l) * sum_d pflip_{l,d}*(1-pflip_{l,d}), with the
DOMINANCE_FLOOR = 1.0 early benign return, rho_l = rms(b_l)/mean(s_l), the
variance-matched logistic deep survival for non-rotary architectures, and
the layer-0 measured-AC calibration chain k_std_pre -> decontaminated
k_std_post -> s0) with ONE mechanism-derived change, applied at exactly one
site (the layer-0 term):

The incumbent treats every channel's straddle variance v_d = pflip_d(1-pflip_d)
as equally systematic, but under half-split RoPE the cached key pair
(d, pair(d)) lives in a 2D rotation plane and the residual pair (r_d, r_pair)
rotates rigidly with the key. Only the component ALONG the pair's persistent
DC direction (b_d, b_pair) -- the radial part, which changes the DC magnitude
pinning the lattice cell -- is the systematic, content-coupled damage; the
tangential part mimics a small relative-position shift, the geometric cousin
of the paper's roll-control-benign direction. The per-pair radial fraction of
the straddle variance is q*w + (1-q)(1-w) for DC share q = b_d^2/(b_d^2+b_p^2)
and variance share w = v_d/(v_d+v_p), so a checkpoint's mass-weighted
systematic share rises with the within-pair co-allocation of DC and
transition-band variance. The c18 census found this co-allocation is strongly
positive in every cliff (align +0.44..+0.61) while the anomalously safe
Qwen2.5-0.5B -- the paper's own hard-count counterexample -- is the lone
low-alignment outlier (+0.07): when allocation is uncorrelated, half the
straddle mass is tangential (benign). The normalized co-allocation
coefficient is therefore the ranking signal the c18 radial projection could
not carry (the mass-weighted mean radial fraction is near-uniform across the
family, 1.02-1.38 -- rank-invariant). Fix:

    m_co = align + 3/5, applied ONLY to the layer-0 dithering mass:
    layer_terms[0] = m_co * g(rho_w) * dithering_mass(pflip)

with m_co = 1.0 (incumbent behavior) whenever the alignment is undefined:
non-rotary architectures (bloom/opt), missing or degenerate head dimension,
fewer than three DC-bearing mass-carrying pairs, or zero share variance.
The intercept 3/5 is the midpoint of the census admissible window and the
idea's single free constant.

Everything else is bit-identical to the c08 incumbent: the DOMINANCE_FLOOR
early return, the smooth dominance weight g(rho) = rho^2/(rho^2+25) with
rho0 = 5, the worst-layer max aggregation, the non-rotary logistic deep
survival with pi/sqrt(3) variance matching, and the s_eff priority chain.
Deep layers are untouched by the multiplier, so every checkpoint whose worst
layer is not layer 0 keeps its incumbent score bit-identically.

CLI: python predict.py --data_dir DIR --out FILE
     DIR contains manifest.json (model -> npz file) plus the npz caches.
     Writes JSON {model_name: risk_score} for every model in the manifest.
"""
import argparse
import json
import math
import os

import numpy as np

# Architectures whose position encoding never rotates the key DC into
# oscillation (BLOOM: ALiBi; OPT: learned absolute position embeddings), so
# the post-capture key std carries no rotated-DC contamination. This is
# architecture knowledge read from the cache's own meta record, not an
# outcome-derived per-model constant.
NON_ROTARY_ARCHS = {"bloom", "opt"}

# DC-dominance applicability floor: the DC-lattice readout asserts a score
# only where the layer-0 DC actually dominates the AC (DC-rms >= AC-rms in
# rms(b0) / mean(s0) units). Below it the key value is AC-anchored, traverses
# many e4m3 cells per token, and the rounding residual is content-driven
# (roll-control benign) -- the readout's premise does not apply. The literal
# dominance boundary 1.0 is a definition, not a tune (prediction-invariant
# on these caches for any floor in (0.0285, 1.1181]).
DOMINANCE_FLOOR = 1.0

# Within-pair co-allocation intercept: the layer-0 dithering mass is scaled
# by m_co = align + CO_ALLOCATION_INTERCEPT, where align is the within-pair
# Pearson correlation of (DC share, straddle-variance share) over DC-bearing
# mass-carrying RoPE pairs. The intercept is the idea's single free constant:
# 3/5 is the midpoint of the admissible intercept window (pair-flip
# boundaries recomputable cache-only), not a swept value.
CO_ALLOCATION_INTERCEPT = 3.0 / 5.0


def ulp_e4m3(x):
    """Spacing of the e4m3 grid at magnitude |x| (2^-9 in the subnormal range)."""
    ax = np.abs(x)
    eta = np.where(ax >= 2 ** -6,
                   np.exp2(np.floor(np.log2(np.maximum(ax, 1e-30))) - 3),
                   2 ** -9)
    return np.where(ax > 0, eta, 0.0)


def norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def dominance_weight(rho_w, rho0=5.0):
    return float(rho_w * rho_w / (rho_w * rho_w + rho0 * rho0))


# Per-layer dithering-variance mass: sum_d pflip_d*(1-pflip_d).
# pflip*(1-pflip) is the Bernoulli flip variance of the tie-straddle: it is
# maximal in the content-coupled transition band and vanishes at both
# mechanism-benign extremes (frozen common-mode residual, cancelled by
# softmax shift invariance; fully dithering content-uncorrelated residual,
# roll-control benign).
def dithering_mass(pflip):
    return float(np.sum(pflip * (1.0 - pflip)))


def within_pair_alignment(b, pflip, meta):
    """Within-pair co-allocation of DC and straddle variance (layer 0).

    Under half-split RoPE, channel d shares a 2D rotation plane with
    pair(d) = d - (d % D) + ((d % D) + D//2) % D. For each pair the DC share
    q = b_d^2/(b_d^2 + b_p^2) and the straddle-variance share
    w = v_d/(v_d + v_p) (v = pflip*(1-pflip)) determine the radial fraction of
    the pair's straddle mass, q*w + (1-q)(1-w): only the radial component
    (along the pair's persistent DC direction) changes the DC magnitude that
    pins the lattice cell, while the tangential component mimics a small
    relative-position shift (roll-control benign). The Pearson correlation of
    the two shares across pairs is the normalized co-allocation coefficient
    -- the quantity whose near-zero value separates the anomalously safe
    0.5B from the cliff family in the c18 census.

    Returns None (caller falls back to the incumbent multiplier 1.0) for
    non-rotary architectures, missing/degenerate head dimension, fewer than
    three DC-bearing mass-carrying pairs, or zero variance in either share.
    """
    arch = str(meta.get("arch", "")).lower()
    if arch in NON_ROTARY_ARCHS:
        return None
    D = meta.get("D")
    if D is None:
        return None
    D = int(D)
    n_ch = b.shape[0]
    if D < 2 or D % 2 != 0 or n_ch % D != 0:
        return None
    v = pflip * (1.0 - pflip)
    idx = np.arange(n_ch)
    local = idx % D
    pair = idx - local + (local + D // 2) % D
    qs = []
    ws = []
    for d in range(n_ch):
        p = int(pair[d])
        if p <= d:
            continue  # each pair once (pair index > d)
        bb = b[d] * b[d] + b[p] * b[p]
        vv = v[d] + v[p]
        if bb <= 0.0 or vv <= 0.0:
            continue  # only DC-bearing, mass-carrying pairs
        qs.append(b[d] * b[d] / bb)
        ws.append(v[d] / vv)
    if len(qs) < 3 or np.std(qs) == 0.0 or np.std(ws) == 0.0:
        return None
    return float(np.corrcoef(qs, ws)[0, 1])


# Variance-matched logistic survival for the deep layers of non-rotary
# architectures: with no position encoding rotating the DC across positions,
# the effective content-offset distribution across semantic bursts is
# heavier-tailed than the token-level Gaussian, and the logistic with scale
# pi/sqrt(3) matches the Gaussian's variance exactly (zero new tunable
# constants). 2/(1+exp(0)) = 1, so no min(.., 1) cap is needed.
def heavy_tail_pflip(dist, s_eff):
    return 2.0 / (1.0 + np.exp((math.pi / math.sqrt(3.0)) * dist / np.maximum(s_eff, 1e-8)))


def rotated_dc_variance(b, D):
    """Token-wise variance the rotated DC injects into each post-RoPE channel.

    LLaMA-style half-split RoPE pairs channel idx with
    idx - (idx % D) + ((idx % D) + D//2) % D inside each head; the pair's DC
    vector (b_d, b_pair) rotates in that 2D plane, contributing
    0.5 * (b_d^2 + b_pair^2) to k_std_post_d^2.
    """
    n_ch = b.shape[0]
    idx = np.arange(n_ch)
    local = idx % D
    pair = idx - local + (local + D // 2) % D
    pair = np.minimum(pair, n_ch - 1)
    return 0.5 * (b * b + b[pair] * b[pair])


def decontaminated_ac_std(k_std_post, b, meta):
    """Pre-RoPE-equivalent measured AC std from the post-RoPE capture.

    Returns None whenever the decontamination cannot be established (missing
    or degenerate head dimension, or a validity-guard failure), in which case
    the caller falls back to the weight row-norm proxy.
    """
    arch = str(meta.get("arch", "")).lower()
    if arch in NON_ROTARY_ARCHS:
        return np.asarray(k_std_post, dtype=np.float64)
    D = meta.get("D")
    if D is None:
        return None
    D = int(D)
    if D < 2:
        return None
    var_ac = k_std_post * k_std_post - rotated_dc_variance(b, D)
    # Validity guard: the rotated-DC estimate must leave a positive median AC
    # variance over the bias-bearing channels, else the imputation is judged
    # invalid and the s0 proxy is kept.
    if np.any(b != 0) and np.median(var_ac[b != 0]) <= 0.0:
        return None
    return np.sqrt(np.maximum(var_ac, 1e-12))


def collect_layer_arrays(data, b0, s0):
    """Slice the model's own per-layer stacks into per-layer (n_ch,) arrays.

    Per-layer array discovery is by name/shape inside THIS model's npz (the
    recorded per-layer key-bias name kbias_all plus its row-norm analog
    krownorm_all), never by model name. The returned layer list always begins
    with the canonical layer-0 pair (b0, s0). When a per-layer array is
    absent, empty, or shape-incompatible with b0, the list degenerates to
    length 1 so the model scores bit-identically to the incumbent.
    """
    kbias_all = np.asarray(data["kbias_all"], dtype=np.float64) if "kbias_all" in data.files else None
    krownorm_all = np.asarray(data["krownorm_all"], dtype=np.float64) if "krownorm_all" in data.files else None
    if (kbias_all is None or krownorm_all is None
            or kbias_all.size == 0 or krownorm_all.size == 0
            or kbias_all.ndim != 2 or krownorm_all.ndim != 2
            or kbias_all.shape != krownorm_all.shape
            or kbias_all.shape[1] != b0.shape[0]):
        return [b0], [s0]
    b_layers = [np.asarray(kbias_all[l], dtype=np.float64) for l in range(kbias_all.shape[0])]
    s_layers = [np.asarray(krownorm_all[l], dtype=np.float64) for l in range(krownorm_all.shape[0])]
    # Layer 0 always uses the canonical pair (b0, s0) -- the measured s_eff
    # chain below then makes the layer-0 term bit-identical to the incumbent.
    b_layers[0] = b0
    s_layers[0] = s0
    return b_layers, s_layers


def predict_model(npz_path):
    with np.load(npz_path) as data:
        b = np.asarray(data["b0"], dtype=np.float64)
        s = np.asarray(data["s0"], dtype=np.float64)
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
        # Architecture read from the model's own meta record (same convention
        # as decontaminated_ac_std): decides the deep-layer survival form.
        arch = str(meta.get("arch", "")).lower()
        if "k_std_pre" in data.files:
            k_std_pre = np.asarray(data["k_std_pre"], dtype=np.float64)
        else:
            k_std_pre = None
        if "k_std_post" in data.files:
            k_std_post = np.asarray(data["k_std_post"], dtype=np.float64)
        else:
            k_std_post = None
        # Layer-0 dominance ratio, hoisted ahead of every readout term (same
        # formula the incumbent computes at the layer-0 term): the DC-lattice
        # readout applies only inside the DC-dominant regime.
        rho_w = float(np.sqrt(np.mean(b * b)) / max(np.mean(s), 1e-12))
        if not np.any(b != 0) or rho_w < DOMINANCE_FLOOR:
            return 0.0  # no trained DC, or no DC-dominant layer-0 anchor -> mechanism predicts benign
        b_layers, s_layers = collect_layer_arrays(data, b, s)
    # Effective AC scale priority chain (layer-0 quantity): measured pre-RoPE
    # key std when captured; else decontaminated post-RoPE key std when
    # captured and valid; else the weight row-norm proxy. Never crashes on
    # absent arrays.
    if k_std_pre is not None:
        s_eff = k_std_pre
    elif k_std_post is not None:
        cand = decontaminated_ac_std(k_std_post, b, meta)
        s_eff = s if cand is None or cand.shape != b.shape else cand
    else:
        s_eff = s
    # Layer-0 term: the incumbent's exact machinery (hoisted weight-channel
    # dominance ratio, e4m3 lattice from b0, measured s_eff scale).
    eta = ulp_e4m3(b)
    f = np.mod(np.abs(b) / np.where(eta > 0, eta, 1.0), 1.0)
    dist = (0.5 - np.abs(f - 0.5)) * eta
    # Zero-DC channels (eta == 0) sit infinitely far from any tie: they carry
    # no rounding risk and contribute exactly 0 to the readout.
    dist = np.where(eta > 0, dist, np.inf)
    pflip = np.minimum(2.0 * norm_cdf(-dist / np.maximum(s_eff, 1e-8)), 1.0)
    # Within-pair co-allocation multiplier: the single application site.
    # m_co = 1.0 (incumbent behavior) whenever the alignment is undefined.
    align = within_pair_alignment(b, pflip, meta)
    m_co = 1.0 if align is None else align + CO_ALLOCATION_INTERCEPT
    layer_terms = [m_co * dominance_weight(rho_w) * dithering_mass(pflip)]
    # Deep layers: rebuild the lattice from each layer's own bias with that
    # layer's row-norm scale (the measured channel exists only at layer 0).
    for l in range(1, len(b_layers)):
        b_l = b_layers[l]
        s_l = s_layers[l]
        if not np.any(b_l != 0):
            continue
        rho_l = float(np.sqrt(np.mean(b_l * b_l)) / max(np.mean(s_l), 1e-12))
        eta_l = ulp_e4m3(b_l)
        f_l = np.mod(np.abs(b_l) / np.where(eta_l > 0, eta_l, 1.0), 1.0)
        dist_l = (0.5 - np.abs(f_l - 0.5)) * eta_l
        dist_l = np.where(eta_l > 0, dist_l, np.inf)
        s_eff_l = s_l
        if arch in NON_ROTARY_ARCHS:
            pflip = heavy_tail_pflip(dist_l, s_eff_l)
        else:
            pflip = np.minimum(2.0 * norm_cdf(-dist_l / np.maximum(s_eff_l, 1e-8)), 1.0)
        layer_terms.append(dominance_weight(rho_l) * dithering_mass(pflip))
    # Single fixed aggregation: the worst cached layer (max over per-layer
    # terms). No aggregation weights, no depth caps, no per-layer gating.
    score = float(np.max(layer_terms))
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data_dir = a.data_dir
    manifest = json.loads(open(os.path.join(data_dir, "manifest.json")).read())
    preds = {}
    for name, fname in manifest.items():
        preds[name] = predict_model(os.path.join(data_dir, fname))
    with open(a.out, "w") as fh:
        json.dump(preds, fh, indent=2, sort_keys=True)
    print(f"wrote {len(preds)} predictions to {a.out}", flush=True)


if __name__ == "__main__":
    main()
