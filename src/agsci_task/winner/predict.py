import argparse
import json
import os

import numpy as np

# Fixed deterministic quadrature grid for z ~ N(0,1): no RNG anywhere.
ZGRID = np.linspace(-8.0, 8.0, 801)
ZW = np.exp(-0.5 * ZGRID ** 2)
ZW = ZW / ZW.sum()
CHUNK = 1024  # Wk0 row-chunk size, bounds float64 temporaries


def ulp_e4m3(x):
    """Spacing of the e4m3 grid at magnitude |x| (2^-9 in the subnormal range)."""
    ax = np.abs(x)
    eta = np.where(ax >= 2 ** -6,
                   np.exp2(np.floor(np.log2(np.maximum(ax, 1e-30))) - 3),
                   2 ** -9)
    return np.where(ax > 0, eta, 0.0)


def accumulate_wk(Wk, coef_c, coef_g):
    """Chunked coherent row sums c = Wk^T coef_c and g = Wk^T coef_g."""
    c = np.zeros(Wk.shape[1], dtype=np.float64)
    g = np.zeros(Wk.shape[1], dtype=np.float64)
    for i in range(0, Wk.shape[0], CHUNK):
        blk = np.asarray(Wk[i:i + CHUNK], dtype=np.float64)
        c += blk.T @ coef_c[i:i + CHUNK]
        g += blk.T @ coef_g[i:i + CHUNK]
    return c, g


def predict_model(npz_path):
    with np.load(npz_path) as data:
        b = np.asarray(data["b0"], dtype=np.float64)
        s = np.asarray(data["s0"], dtype=np.float64)
        qmag = np.asarray(data["qmag0"], dtype=np.float64)
        if not np.any(b != 0):
            return 0.0  # no trained DC -> mechanism predicts benign
        n = b.shape[0]
        keep = (s > 1e-12) & (qmag > 0.0)
        if not np.any(keep):
            return 0.0
        idx = np.nonzero(keep)[0]
        bd = b[idx]
        sd = s[idx]
        qd = qmag[idx]
        # Cached values the quantizer would see: DC + AC on the z-grid.
        V = bd[None, :] + sd[None, :] * ZGRID[:, None]
        eta = ulp_e4m3(V)
        Q = np.where(eta > 0, np.round(V / np.maximum(eta, 1e-300)) * eta, V)
        Q = np.clip(Q, -448.0, 448.0)  # e4m3 saturates at +-448
        # Survival of the AC in the stored key, and its signed complement:
        # the first-order content coupling of the rounding residual.
        surv = (ZW[:, None] * ZGRID[:, None] * Q).sum(axis=0) / sd
        coupling = surv - 1.0
        # Scalar fallback quantities (the cycle-1 incumbent statistic).
        harm = np.clip(1.0 - surv, 0.0, 1.0)
        wgt = qd ** 2 * sd ** 2
        Wk = None
        if "Wk0" in data.files:
            try:
                Wk = np.asarray(data["Wk0"])
            except (OSError, ValueError, KeyError):
                Wk = None
        if Wk is not None and Wk.ndim == 2 and Wk.shape[0] == n:
            # Coherent content-space error vector and true response.
            coef_c = np.zeros(n)
            coef_g = np.zeros(n)
            coef_c[idx] = qd * coupling
            coef_g[idx] = qd
            c, g = accumulate_wk(Wk, coef_c, coef_g)
            gn = float(np.linalg.norm(g))
            if gn > 0.0:
                return float(np.linalg.norm(c) / gn)
    # No usable Wk0 (or degenerate response): cycle-1 scalar statistic.
    return float(np.sum(wgt * harm) / np.sum(wgt))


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
