"""Mechanism check: compute flip_mass for synthetic DC vectors of the
same per-channel magnitude as the trained one. The dc-swap experiment
showed synthetic DC quantizes benignly; the predictor should place
it in the benign flip_mass range (not the cliff range)."""
import sys, json, numpy as np
sys.path.insert(0, "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
                "exps/exp10/src")
from dc_residual_predictor import locate_tensors, ulp_e4m3, phi

path = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/"
        "models/Qwen2.5-7B-Instruct")
cfg, qw, kw, b, _, _ = locate_tensors(path, False)
b = b.float().numpy(); kw = kw.float().numpy()
s = np.linalg.norm(kw, axis=1)
eta = ulp_e4m3(b); valid = eta > 0
bd = np.abs(b[valid]); ev = eta[valid]; sv = s[valid]


def flipmass(dc_abs):
    f = np.mod(dc_abs / ev, 1.0)
    dist = (0.5 - np.abs(f - 0.5)) * ev
    p = np.minimum(2 * phi(-dist / sv), 1.0)
    return float(p.sum())


native = flipmass(bd)
print("ROW", json.dumps({"arm": "native", "flip_mass": round(native, 2)}))
for seed in range(10):
    rng = np.random.default_rng(seed)
    syn = bd * rng.choice([-1, 1], size=bd.shape) * rng.uniform(0.95, 1.05, bd.shape)
    print("ROW", json.dumps({"arm": "synthetic", "seed": seed,
                             "flip_mass": round(flipmass(syn), 2)}))
