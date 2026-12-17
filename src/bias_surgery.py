#!/usr/bin/env python3
"""Exp10a — bias surgery (ICML route A, causal necessity/sufficiency).

Arms:
  A1 sufficiency : Llama-3.1-8B, inject layer-0 k_proj bias (norm ~605,
                   random Gaussian direction tiled across kv channels),
                   probe PPL under bf16 vs fp8-KV.
  A2 necessity   : Qwen2.5-7B, zero layer-0 k_proj bias, same probe.

Protocol = exp9 probe (chunk1 builds 1024-token cache, chunk2 evaluates;
fp8 = soft e4m3 cast of non-L0 cache layers; L0 protected => the
surgery must RECREATE the cliff under fp8).
"""
import argparse, math, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256


def k4(cache_layer, model):
    nh = model.config.num_key_value_heads
    k = cache_layer.keys
    return k.permute(0, 2, 1, 3) if k.dim() == 4 else k.view(
        *k.shape[:2], nh, -1)


def set_k4(layer, t, model):
    k = layer.keys
    layer.keys.copy_(t.permute(0, 2, 1, 3) if k.dim() == 4
                     else t.reshape(k.shape))


def fake_quant(t):
    return t.to(torch.float8_e4m3fn).to(t.dtype)


def probe_ppl(model, ids, skip0=True, kv="bf16"):
    """returns chunk2 NLL under (optionally) fp8 cache storage."""
    ids1 = ids[:N1].unsqueeze(0).cuda()
    ids2 = ids[N1:N1 + N2].unsqueeze(0).cuda()
    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values
        if kv == "fp8":
            for li, layer in enumerate(pkv.layers):
                if li == 0 and skip0:
                    continue
                for t in (layer.keys, layer.values):
                    t.copy_(fake_quant(t))
        o2 = model(ids2, past_key_values=pkv, use_cache=False)
    logits = o2.logits[:, :-1, :].float()
    tgt = ids2[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                           tgt.reshape(-1)).item()


def surgery(model, mode, norm=605.0, seed=0):
    """mode: llama_inject | qwen_zero. Returns description."""
    layer0 = model.model.layers[0].self_attn.k_proj
    if mode == "llama_inject":
        g = torch.Generator(device="cpu").manual_seed(seed)
        d = layer0.weight.shape[0]
        v = torch.randn(d, generator=g)
        v = v / v.norm() * norm
        layer0.bias = torch.nn.Parameter(
            v.to(layer0.weight.dtype).to(layer0.weight.device))
        return f"inject norm={norm} dim={d}"
    elif mode == "qwen_zero":
        old = layer0.bias.norm().item() if layer0.bias is not None else 0
        layer0.bias = torch.nn.Parameter(
            torch.zeros_like(layer0.bias))
        return f"zero old-norm={old:.1f}"
    return "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--surgery", default="none",
                    choices=["none", "llama_inject", "qwen_zero"])
    ap.add_argument("--kv", default="bf16", choices=["bf16", "fp8"])
    ap.add_argument("--full", action="store_true", help="quantize L0 too")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    extra = {"trust_remote_code": True} if a.trust_remote_code else {}
    tok = AutoTokenizer.from_pretrained(a.model, **extra)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, **extra).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]

    desc = surgery(model, a.surgery) if a.surgery != "none" else "none"
    nll = probe_ppl(model, ids, skip0=not a.full, kv=a.kv)
    row = {"model": a.model.split("/")[-1], "surgery": a.surgery,
           "full": a.full,
           "desc": desc, "kv": a.kv, "seed": a.seed, "nll": nll,
           "ppl": math.exp(min(nll, 20))}
    print("ROW", json.dumps(row))
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
