"""Baseline predictor: tie-straddling mass M (paper11_v2, Eq. 4).

Weight-only screening statistic for the FP8 KV-cache cliff. For layer-0 key
channel d with bias b_d, e4m3 grid spacing eta_d = ULP(b_d), and AC scale
proxy s_d = ||W_k[d,:]||_2:

    f_d    = frac(|b_d| / eta_d)              (phase inside the lattice cell)
    dist_d = (0.5 - |f_d - 0.5|) * eta_d
    Pflip_d = 2 * Phi(-dist_d / s_d)
    M      = sum_d Pflip_d

Models without a k_proj bias get score 0 (mechanism predicts benign).
This is the published baseline; known weaknesses (see task.md): M scales
with channel count (M/n_ch ~ 0.9 across bias-bearing models) and is nearly
insensitive to the rounding phase.

CLI: python predict.py --data_dir DIR --out FILE
     DIR contains manifest.json (model -> npz file) plus the npz caches.
     Writes JSON {model_name: risk_score} for every model in the manifest.
"""
import argparse
import json
import math
import os

import numpy as np


def ulp_e4m3(x):
    """Spacing of the e4m3 grid at magnitude |x| (2^-9 in the subnormal range)."""
    ax = np.abs(x)
    eta = np.where(ax >= 2 ** -6,
                   np.exp2(np.floor(np.log2(np.maximum(ax, 1e-30))) - 3),
                   2 ** -9)
    return np.where(ax > 0, eta, 0.0)


def norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def predict_model(npz_path):
    with np.load(npz_path) as data:
        b = np.asarray(data["b0"], dtype=np.float64)
        s = np.asarray(data["s0"], dtype=np.float64)
    if not np.any(b != 0):
        return 0.0  # no trained DC -> mechanism predicts benign
    eta = ulp_e4m3(b)
    valid = eta > 0
    bd = np.abs(b[valid])
    eta_v = eta[valid]
    f = np.mod(bd / eta_v, 1.0)
    dist = (0.5 - np.abs(f - 0.5)) * eta_v
    sv = np.maximum(s[valid], 1e-8)
    pflip = np.minimum(2.0 * norm_cdf(-dist / sv), 1.0)
    return float(np.sum(pflip))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    manifest = json.loads(open(os.path.join(a.data_dir, "manifest.json")).read())
    preds = {}
    for name, fname in manifest.items():
        preds[name] = predict_model(os.path.join(a.data_dir, fname))
    with open(a.out, "w") as fh:
        json.dump(preds, fh, indent=2, sort_keys=True)
    print(f"wrote {len(preds)} predictions to {a.out}", flush=True)


if __name__ == "__main__":
    main()
