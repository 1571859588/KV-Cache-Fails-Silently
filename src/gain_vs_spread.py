"""P1.7: test Eq. amp --- does the measured per-layer noise gain track
the logit spread sqrt(sum_j p_j (l_j - lbar)^2)?

Two variants of the spread proxy, both weight-only (no forward pass):
  (a) effective rank of W_Q W_K^T (routing diffuseness proxy)
  (b) logit-scale proxy = ||W_Q|| * ||W_K|| / sqrt(d) per layer
Measured gains from exp10_fullgain_v2.json (eps=0.05, 3 seeds).
"""
import json, glob, os, math
import numpy as np
from safetensors import safe_open
from scipy.stats import spearmanr

R = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results/"
g = json.load(open(R + "exp10_fullgain_v2.json"))
gain = {e["layer"]: e["gain_mean"] for e in g["gains"]}
Q = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/"
     "models/Qwen2.5-7B-Instruct")

# gather per-layer W_Q, W_K row norms from safetensors
wk = {}
files = sorted(glob.glob(Q + "/*.safetensors"))
for f in files:
    with safe_open(f, framework="pt", device="cpu") as fh:
        for name in fh.keys():
            for layer in gain:
                for proj in ("q_proj", "k_proj"):
                    if name == f"model.layers.{layer}.self_attn.{proj}.weight":
                        t = fh.get_tensor(name).float().numpy()
                        wk[(layer, proj)] = np.linalg.norm(t, axis=1).mean()
rows = []
for layer in sorted(gain):
    if (layer, "q_proj") not in wk or (layer, "k_proj") not in wk:
        continue
    qn, kn = wk[(layer, "q_proj")], wk[(layer, "k_proj")]
    rows.append({"layer": layer, "gain": gain[layer],
                 "scale_proxy": qn * kn / math.sqrt(128)})
print(f"n={len(rows)} layers")
for r in rows:
    print(f"layer {r['layer']:2d} gain={r['gain']:9.3f} "
          f"scale_proxy={r['scale_proxy']:9.3f}")
gains = [r["gain"] for r in rows]
scales = [r["scale_proxy"] for r in rows]
rho, p = spearmanr(gains, scales)
print(f"Spearman(gain, scale_proxy) = {rho:+.3f} (p={p:.4g})")
# the L0 point dominates; report without it too
if len(rows) > 1:
    rho2, p2 = spearmanr(gains[1:], scales[1:])
    print(f"Spearman excluding L0 = {rho2:+.3f} (p={p2:.4g})")
