"""Fake-quant probe with layer-0 k_proj bias transformations.

Modes:
  original : unchanged trained bias
  permute  : random permutation of bias channels (same multiset of magnitudes)
  signflip : random per-channel sign flip (same channel magnitudes)
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = "/mnt/public/nyt1/sci/kv_cache/corpus.txt"
N1, N2 = 1024, 256


def quantize_cache(pkv):
    n = 0
    for layer in pkv.layers:
        for t in (layer.keys, layer.values):
            if t is not None:
                t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
                n += 1
    return n


def find_k0_bias(model):
    for name, p in model.named_parameters():
        if name.endswith("layers.0.self_attn.k_proj.bias"):
            return name, p
        if name.endswith("layers.0.attention.k_proj.bias"):
            return name, p
    raise RuntimeError("layer-0 k_proj.bias not found")


def transform_bias(model, mode, seed):
    name, p = find_k0_bias(model)
    if mode == "original":
        return name, "unchanged"
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        if mode == "permute":
            perm = torch.randperm(p.numel(), generator=g)
            p.copy_(p.detach().cpu()[perm].to(p.device))
        elif mode == "signflip":
            signs = (torch.randint(0, 2, (p.numel(),), generator=g) * 2 - 1).float()
            p.mul_(signs.to(p.device).to(p.dtype))
        else:
            raise ValueError(mode)
    return name, mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="original",
                    choices=["original", "permute", "signflip"])
    ap.add_argument("--kv", choices=["bf16", "fp8"], default="bf16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    bname, applied = transform_bias(model, a.mode, a.seed)

    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[:N1].unsqueeze(0).cuda()
    ids2 = ids[N1:N1 + N2].unsqueeze(0).cuda()
    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values
        nq = quantize_cache(pkv) if a.kv == "fp8" else 0
        o2 = model(ids2, past_key_values=pkv, use_cache=False)
    lg = o2.logits[:, :-1, :].float()
    nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                          ids2[:, 1:].reshape(-1)).item()
    row = {"model": a.model.rstrip("/").split("/")[-1],
           "transform": a.mode, "kv": a.kv, "nll": round(nll, 4),
           "ppl": round(math.exp(min(nll, 20)), 3),
           "bias_param": bname, "applied": applied,
           "seed": a.seed, "n_quantized_tensors": nq,
           "protocol": "generic_cache_fakequant_bias_transform"}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
