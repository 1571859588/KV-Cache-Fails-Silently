"""P0.1: create alpha-scaled model dirs by symlinking all shards except
shard 1 (which holds layer-0 k_proj.bias) and rewriting just that bias.
Only ~3.7GB per alpha; 5 alphas ≈ 18.5GB."""
import argparse, glob, os, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

Q = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/"
     "models/Qwen2.5-7B-Instruct")
OUT = "/media/4T/yuntaonie/alpha_models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0.98,0.99,1.00,1.01,1.02")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    src_shard = os.path.join(Q, "model-00001-of-00004.safetensors")
    with safe_open(src_shard, framework="pt", device="cpu") as fh:
        keys = list(fh.keys())
        tensors = {k: fh.get_tensor(k) for k in keys}
    bkey = "model.layers.0.self_attn.k_proj.bias"
    assert bkey in tensors
    for alpha in [float(x) for x in a.alphas.split(",")]:
        name = f"alpha_{alpha:.2f}"
        dst = os.path.join(OUT, name)
        os.makedirs(dst, exist_ok=True)
        # symlink every source file except shard 1
        for f in os.listdir(Q):
            src = os.path.join(Q, f)
            dstf = os.path.join(dst, f)
            if os.path.islink(dstf) or os.path.exists(dstf):
                continue
            if os.path.basename(f) == os.path.basename(src_shard):
                continue
            os.symlink(src, dstf)
        # rewrite shard 1 with scaled L0 k_proj.bias
        t = dict(tensors)
        t[bkey] = (tensors[bkey].float() * alpha).to(tensors[bkey].dtype)
        save_file(t, os.path.join(dst, os.path.basename(src_shard)),
                  metadata={"format": "pt"})
        print("MODEL", name, "alpha", alpha, "bias_norm_before",
              round(tensors[bkey].float().norm().item(), 2),
              "after", round(t[bkey].float().norm().item(), 2), flush=True)


if __name__ == "__main__":
    main()
