#!/usr/bin/env python3
"""M statistics for fused-qkv models (BLOOM): split layer-0 qkv into q/k."""
import json, math, sys
import numpy as np
from safetensors import safe_open
from transformers import AutoConfig

path = sys.argv[1]
cfg = AutoConfig.from_pretrained(path)
D = cfg.hidden_size
with safe_open(path + "/model.safetensors", framework="pt", device="cpu") as fh:
    qkv_w = fh.get_tensor("h.0.self_attention.query_key_value.weight").float().numpy()
    qkv_b = fh.get_tensor("h.0.self_attention.query_key_value.bias").float().numpy()

k_w, k_b = qkv_w[D:2 * D], qkv_b[D:2 * D]
q_w = qkv_w[:D]

def ulp(x):
    a = np.abs(x)
    return np.where(a > 0, 2.0 ** (np.floor(np.log2(np.maximum(a, 1e-30))) - 3), 0.0)

def phi(z):
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))

eta = ulp(k_b)
valid = eta > 0
bd, ev = np.abs(k_b[valid]), eta[valid]
f = np.mod(bd / ev, 1.0)
dist = (0.5 - np.abs(f - 0.5)) * ev
s = np.maximum(np.linalg.norm(k_w, axis=1)[valid], 1e-8)
pflip = np.minimum(2.0 * phi(-dist / s), 1.0)
varproxy = ev ** 2 * pflip * (1 - pflip)
qmag = np.linalg.norm(q_w, axis=1)[valid]

out = {
    "model": "BLOOM-560M",
    "has_bias": True,
    "n_channels": int(valid.sum()),
    "dc_rms": float(np.sqrt(np.mean(k_b[valid] ** 2))),
    "ac_proxy_rms": float(np.mean(s)),
    "dc_over_ac_w": float(np.sqrt(np.mean(k_b[valid] ** 2)) / np.mean(s)),
    "frac_near_tie": float(np.mean(np.abs(f - 0.5) < 0.1)),
    "flip_mass": float(np.sum(pflip)),
    "pred_u": float(np.sum(varproxy)),
    "pred_q": float(np.sum(qmag ** 2 * varproxy)),
    "pred_q_norm": float(np.sum(qmag ** 2 * varproxy) / max(np.sum(qmag ** 2), 1e-9)),
}
print(json.dumps(out))
