"""Weight-only DC-residual predictor: can the FP8-KV gap be predicted
from layer-0 weights alone, via the lattice-residual mechanism?

Mechanism (from the decomposition experiments): the FP8 cliff is
carried by the trained DC vector b of layer-0 k_proj. For key channel
d, values are b_d + ac_t,d with ac scale s_d. e4m3 rounds on a grid
with spacing eta_d = ULP(b_d); the rounding residual varies across
tokens exactly when the AC distribution straddles a rounding tie.
Token-varying residual weighted by query magnitude = score distortion.

Weight-only quantities per channel d (kv head g, dim e):
  eta_d   = ULP_e4m3(b_d)
  f_d     = frac(|b_d| / eta_d)            (phase inside lattice cell)
  dist_d  = (0.5 - |f_d - 0.5|) * eta_d     (distance to nearest tie)
  s_d     = ||W_k[d,:]||_2                  (AC scale proxy, up to a
                                              common hidden-state factor)
  Pflip_d = 2*Phi(-dist_d/s_d)              (tie-straddle probability)
  qmag_d  = sqrt(sum over query heads h mapped to g of ||W_q[h*D+e,:]||^2)
  varproxy_d = eta_d^2 * Pflip_d * (1-Pflip_d)   (residual variance proxy)

Predictor scores:
  pred_q = sum_d qmag_d^2 * varproxy_d          (query-weighted damage)
  pred_u = sum_d varproxy_d                     (unweighted)
  flipmass = sum_d Pflip_d
  dc_over_ac_w = rms(b) / mean_d s_d            (DC dominance proxy)

Ground truth: uniform gt_probe_generic.py full-FP8 minus bf16 chunk
NLL gap, re-measured for every checkpoint under one protocol.
"""
import argparse, glob, json, math, os, re
import numpy as np
from safetensors import safe_open


def find_weight_files(path):
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if files:
        return files, None
    return None, "safetensors"


def locate_tensors(path, trust_rc):
    """Return dict with q_w, k_w, b tensors (numpy) for layer 0."""
    import torch
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path, trust_remote_code=trust_rc)
    files, _err = find_weight_files(path)
    if not files:
        # fall back: load full state dict lazily via torch (bin files)
        import torch
        sd = None
        for ext in ("*.bin", "*.pt"):
            cands = sorted(glob.glob(os.path.join(path, ext)))
            if cands:
                sd = {}
                for c in cands:
                    sd.update(torch.load(c, map_location="cpu",
                                         weights_only=True))
                break
        if sd is None:
            raise RuntimeError(f"no weight files in {path}")
        items = sd.items()
    else:
        items = []
        for f in files:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    items.append((k, fh.get_tensor(k)))

    pat = re.compile(r"(?:model\.)?(?:decoder\.)?layers\.0\.(?:self_attn|attention)\.(.+)")
    q_w = k_w = b = None
    qkv_w = qkv_b = None
    for k, t in items:
        m = pat.match(k)
        if not m:
            continue
        name = m.group(1)
        if name in ("q_proj.weight",):
            q_w = t
        elif name in ("k_proj.weight",):
            k_w = t
        elif name in ("k_proj.bias",):
            b = t
        elif name in ("qkv_proj.weight", "query_key_value.weight",
                      "wqkv.weight"):
            qkv_w = t
        elif name in ("qkv_proj.bias", "query_key_value.bias",
                      "wqkv.bias"):
            qkv_b = t
    return cfg, q_w, k_w, b, qkv_w, qkv_b


def ulp_e4m3(x):
    ax = np.abs(x)
    eta = np.where(ax >= 2 ** -6,
                   np.exp2(np.floor(np.log2(np.maximum(ax, 1e-30))) - 3),
                   2 ** -9)
    eta = np.where(ax > 0, eta, 0.0)
    return eta


def phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def stats_for(path, name, trust_rc=False):
    cfg, q_w, k_w, b, qkv_w, qkv_b = locate_tensors(path, trust_rc)
    import torch
    if qkv_w is not None:
        # fused qkv: rows [q_heads*D | kv_heads*D | v_heads*D]
        H = cfg.num_attention_heads
        KV = getattr(cfg, "num_key_value_heads", None) or H
        D = cfg.hidden_size // H
        q_w = qkv_w[:H * D]
        k_w = qkv_w[H * D:(H + KV) * D]
        if qkv_b is not None:
            b = qkv_b[H * D:(H + KV) * D]
    has_bias = b is not None
    if not has_bias:
        # No k_proj bias => no trained DC => mechanism predicts benign,
        # no lattice interaction to measure (all residual stats zero).
        return {"model": name, "has_bias": False, "n_channels": 0,
                "dc_norm": 0.0, "dc_rms": 0.0, "mean_eta": 0.0,
                "ac_proxy_rms": 0.0, "dc_over_ac_w": 0.0,
                "phase_mean_abs_dev": 0.0, "frac_near_tie": 0.0,
                "flip_mass": 0.0, "pred_u": 0.0, "pred_q": 0.0,
                "pred_q_norm": 0.0}
    b = b.float().numpy() if torch.is_tensor(b) else np.asarray(b)
    k_w = k_w.float().numpy() if torch.is_tensor(k_w) else np.asarray(k_w)
    q_w = q_w.float().numpy() if torch.is_tensor(q_w) else np.asarray(q_w)

    eta = ulp_e4m3(b)
    valid = eta > 0
    bd = np.abs(b[valid])
    eta_v = eta[valid]
    f = np.mod(bd / eta_v, 1.0)
    dist = (0.5 - np.abs(f - 0.5)) * eta_v
    s = np.linalg.norm(k_w, axis=1)[valid]
    s = np.maximum(s, 1e-8)
    pflip = np.minimum(2.0 * phi(-dist / s), 1.0)
    varproxy = eta_v ** 2 * pflip * (1 - pflip)

    # query magnitude per key channel with GQA head mapping
    H = cfg.num_attention_heads
    KV = getattr(cfg, "num_key_value_heads", None) or H
    D = q_w.shape[0] // H
    grp = H // KV
    qrows = np.linalg.norm(q_w, axis=1).reshape(H, D)  # ||W_q row(h*D+e)||
    qmag = np.zeros((KV, D))
    for h in range(H):
        qmag[h // grp] += qrows[h] ** 2
    qmag = np.sqrt(qmag).reshape(-1)[valid]

    dc_over_ac_w = float(np.sqrt(np.mean(b[valid] ** 2)) /
                         np.mean(s)) if valid.any() else 0.0
    out = {
        "model": name,
        "has_bias": bool(has_bias),
        "n_channels": int(valid.sum()),
        "dc_norm": float(np.linalg.norm(b)),
        "dc_rms": float(np.sqrt(np.mean(b[valid] ** 2))) if valid.any() else 0,
        "mean_eta": float(np.mean(eta_v)) if valid.any() else 0,
        "ac_proxy_rms": float(np.mean(s)),
        "dc_over_ac_w": dc_over_ac_w,
        "phase_mean_abs_dev": float(np.mean(np.abs(f - 0.5))) if valid.any() else 0,
        "frac_near_tie": float(np.mean(np.abs(f - 0.5) < 0.1)) if valid.any() else 0,
        "flip_mass": float(np.sum(pflip)),
        "pred_u": float(np.sum(varproxy)),
        "pred_q": float(np.sum(qmag ** 2 * varproxy)),
        "pred_q_norm": float(np.sum(qmag ** 2 * varproxy) /
                             max(np.sum(qmag ** 2), 1e-9)),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    MODELS = [
        ("Qwen2.5-7B-Instruct",
         "/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/"
         "models/Qwen2.5-7B-Instruct", False),
        ("Qwen2.5-7B-base",
         "/media/4T/yuntaonie/models/Qwen2.5-7B-base", False),
        ("Qwen2-7B-Instruct",
         "/media/4T/yuntaonie/models/Qwen2-7B-Instruct", False),
        ("R1-Distill-Qwen-7B",
         "/media/4T/yuntaonie/models/DeepSeek-R1-Distill-Qwen-7B", False),
        ("Qwen2.5-1.5B",
         "/media/4T/yuntaonie/models_heldout/Qwen2.5-1.5B", False),
        ("Qwen2.5-0.5B",
         "/media/4T/yuntaonie/models_heldout/Qwen2.5-0.5B", False),
        ("Llama-3.1-8B-Instruct",
         "/media/4T/yuntaonie/models/Meta-Llama-3.1-8B-Instruct", False),
        ("Qwen3-8B", "/media/4T/yuntaonie/models/Qwen3-8B", False),
        ("Phi-3-mini-4k-instruct",
         "/media/4T/yuntaonie/models_heldout/Phi-3-mini-4k-instruct",
         False),
        ("Yi-1.5-6B", "/media/4T/yuntaonie/models_heldout/Yi-1.5-6B",
         False),
        ("InternLM2.5-7B-Chat",
         "/media/4T/yuntaonie/models_heldout/InternLM2.5-7B-Chat", True),
    ]
    for name, path, trc in MODELS:
        try:
            st = stats_for(path, name, trc)
        except Exception as e:
            st = {"model": name, "error": str(e)[:200]}
        print("ROW", json.dumps(st), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(st) + "\n")


if __name__ == "__main__":
    main()
