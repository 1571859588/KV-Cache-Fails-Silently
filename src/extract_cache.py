"""Extract per-channel weight statistics for the F12 predictor task.

For every checkpoint with unified-protocol ground truth (generic_cache_fakequant:
1024-token prefill, all-layer KV e4m3 fake-quant, 256-token continuation NLL gap),
this script caches:

  b0            (n_ch,)   layer-0 k_proj bias (zeros when absent)
  s0            (n_ch,)   layer-0 ||W_k[d,:]||_2 per KV channel
  qmag0         (n_ch,)   layer-0 query magnitude per KV channel (GQA summed)
  Wk0           (n_ch, hidden) f32 layer-0 k_proj weight
  vbias0, vrownorm0       layer-0 v_proj bias / row norms
  kbias_all     (L, n_ch) k_proj bias per layer
  krownorm_all  (L, n_ch) ||W_k[d,:]|| per layer
  qmag_all      (L, n_ch) query magnitude per layer

Output: <out>/cache/<slug>.npz + <out>/cache/manifest.json
Run once on the host; the task evaluator embeds the GT gaps itself.
"""
import argparse, glob, json, math, os, re, sys
import numpy as np

LAYER_RE = re.compile(
    r"^(?:model\.)?(?:decoder\.)?(?:layers|h)\.(\d+)\."
    r"(?:self_attn|self_attention|attention)\.(.+)$")

FUSED_NAMES = ("qkv_proj", "query_key_value", "wqkv", "c_attn")


def iter_tensors(path):
    """Yield (name, torch tensor) for a local model directory."""
    import torch
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if files:
        from safetensors import safe_open
        for f in files:
            with safe_open(f, framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    yield k, fh.get_tensor(k)
        return
    for ext in ("*.bin", "*.pt"):
        cands = sorted(glob.glob(os.path.join(path, ext)))
        if cands:
            sd = {}
            for c in cands:
                sd.update(torch.load(c, map_location="cpu", weights_only=True))
            yield from sd.items()
            return
    raise RuntimeError(f"no weight files in {path}")


def collect_attention(path):
    """Return {layer_idx: {name: tensor}} for attention projections."""
    out = {}
    for name, t in iter_tensors(path):
        m = LAYER_RE.match(name)
        if not m:
            continue
        out.setdefault(int(m.group(1)), {})[m.group(2)] = t
    return out


def head_config(path):
    from transformers import AutoConfig
    try:
        cfg = AutoConfig.from_pretrained(path)
    except Exception:
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    hidden = getattr(cfg, "hidden_size", None)
    H = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head", None)
    KV = getattr(cfg, "num_key_value_heads", None) or H
    D = getattr(cfg, "head_dim", None) or (hidden // H if hidden and H else None)
    return hidden, H, KV, D, getattr(cfg, "model_type", "?"), cfg.num_hidden_layers


def qmag_from_q(q_w, H, KV):
    """Per-KV-channel query magnitude, GQA head-grouped."""
    D = q_w.shape[0] // H
    grp = H // KV
    qrows = np.linalg.norm(q_w, axis=1).reshape(H, D)
    qmag = np.zeros((KV, D))
    for h in range(H):
        qmag[h // grp] += qrows[h] ** 2
    return np.sqrt(qmag).reshape(-1)


def extract_model(name, path):
    import torch
    layers = collect_attention(path)
    if not layers:
        raise RuntimeError("no attention tensors matched")
    hidden, H, KV, D, mtype, n_layers = head_config(path)
    L = max(layers) + 1

    kbias_all, krownorm_all, qmag_all = [], [], []
    Wk0 = b0 = s0 = qmag0 = vbias0 = vrownorm0 = None
    for li in range(L):
        d = layers.get(li)
        if d is None:
            raise RuntimeError(f"layer {li} missing")
        q_w = d.get("q_proj.weight")
        k_w = d.get("k_proj.weight")
        b = d.get("k_proj.bias")
        v_w = d.get("v_proj.weight")
        v_b = d.get("v_proj.bias")
        for fn in FUSED_NAMES:
            fw = d.get(f"{fn}.weight")
            if fw is not None and q_w is None:
                fw = fw.float().numpy()
                q_w = fw[:H * D]
                k_w = fw[H * D:(H + KV) * D]
                fb = d.get(f"{fn}.bias")
                if fb is not None:
                    fb = fb.float().numpy()
                    kpart = fb[H * D:(H + KV) * D]
                    b = torch.from_numpy(kpart)
        if k_w is None:
            raise RuntimeError(f"layer {li}: no k weights")
        k_w = k_w.float().numpy() if torch.is_tensor(k_w) else np.asarray(k_w)
        n_ch = k_w.shape[0]
        b_np = (b.float().numpy() if torch.is_tensor(b) else
                (np.asarray(b) if b is not None else np.zeros(n_ch)))
        kbias_all.append(b_np.astype(np.float32))
        krownorm_all.append(np.linalg.norm(k_w, axis=1).astype(np.float32))
        q_np = (q_w.float().numpy() if torch.is_tensor(q_w) else np.asarray(q_w))
        qmag_all.append(qmag_from_q(q_np, H, KV).astype(np.float32))
        if li == 0:
            Wk0 = k_w.astype(np.float32)
            b0 = b_np.astype(np.float64)
            s0 = np.linalg.norm(k_w, axis=1).astype(np.float64)
            qmag0 = qmag_from_q(q_np, H, KV).astype(np.float64)
            if v_w is not None:
                v_np = v_w.float().numpy() if torch.is_tensor(v_w) else np.asarray(v_w)
                vrownorm0 = np.linalg.norm(v_np, axis=1).astype(np.float64)
            vbias0 = ((v_b.float().numpy() if torch.is_tensor(v_b) else np.asarray(v_b))
                      if v_b is not None else np.zeros(n_ch)).astype(np.float64)

    return {
        "model": name, "b0": b0, "s0": s0, "qmag0": qmag0, "Wk0": Wk0,
        "vbias0": vbias0, "vrownorm0": vrownorm0,
        "kbias_all": np.stack(kbias_all), "krownorm_all": np.stack(krownorm_all),
        "qmag_all": np.stack(qmag_all),
        "meta": json.dumps({"arch": mtype, "hidden": int(hidden), "H": int(H),
                            "KV": int(KV), "D": int(D), "n_layers": int(L),
                            "n_ch": int(b0.shape[0]),
                            "has_bias": bool(np.any(b0 != 0))}),
    }


MODELS = [
    ("Qwen2.5-7B-Instruct",
     "/das/ts02/home/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct"),
    ("Qwen2.5-7B-base", "/media/4T/yuntaonie/models/Qwen2.5-7B-base"),
    ("Qwen2-7B-Instruct", "/media/4T/yuntaonie/models/Qwen2-7B-Instruct"),
    ("DeepSeek-R1-Distill-Qwen-7B",
     "/media/4T/yuntaonie/models/DeepSeek-R1-Distill-Qwen-7B"),
    ("Qwen2.5-1.5B", "/media/4T/yuntaonie/models_heldout/Qwen2.5-1.5B"),
    ("Qwen2.5-0.5B", "/media/4T/yuntaonie/models_heldout/Qwen2.5-0.5B"),
    ("Llama-3.1-8B-Instruct", "/media/4T/yuntaonie/models/Meta-Llama-3.1-8B-Instruct"),
    ("Qwen3-8B", "/media/4T/yuntaonie/models/Qwen3-8B"),
    ("Phi-3-mini-4k-instruct", "/media/4T/yuntaonie/models_heldout/Phi-3-mini-4k-instruct"),
    ("Yi-1.5-6B", "/media/4T/yuntaonie/models_heldout/Yi-1.5-6B"),
    ("Mistral-7B-Instruct-v0.2", "/media/4T/yuntaonie/models/Mistral-7B-Instruct-v0.2"),
    ("bloom-560m", "/media/4T/yuntaonie/models_heldout/bloom-560m"),
    ("opt-1.3b", "/media/4T/yuntaonie/models_heldout/opt-1.3b"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cache = os.path.join(a.out, "cache")
    os.makedirs(cache, exist_ok=True)
    manifest = {}
    for name, path in MODELS:
        slug = name.lower().replace("/", "_").replace(" ", "_")
        dst = os.path.join(cache, slug + ".npz")
        try:
            data = extract_model(name, path)
            np.savez_compressed(dst, **data)
            manifest[name] = os.path.basename(dst)
            meta = json.loads(data["meta"])
            print(f"OK   {name:38s} n_ch={meta['n_ch']:5d} L={meta['n_layers']:3d} "
                  f"arch={meta['arch']:14s} has_bias={meta['has_bias']}", flush=True)
        except Exception as e:
            print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
    with open(os.path.join(cache, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"manifest: {len(manifest)}/{len(MODELS)} models", flush=True)


if __name__ == "__main__":
    main()
