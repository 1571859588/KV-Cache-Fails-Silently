"""Long-context fake-quant probe: symmetric vs per-channel zero-point.

Arms:
  bf16       : baseline.
  post_sym   : quantize layer-0 K cache after RoPE with symmetric e4m3.
  post_zp    : subtract per-channel token mean, e4m3 residual, add mean back.
  pre_sym    : quantize k_proj output (pre-RoPE) with symmetric e4m3.
  pre_zp     : per-channel zero-point on k_proj output before RoPE.
Only K is perturbed; V stays BF16 so the comparison isolates the K trap.
"""
import argparse, copy, json, math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = None
N2 = 256


def qe(x):
    return x.to(torch.float8_e4m3fn).to(x.dtype)


def nll_of(logits, ids):
    lg = logits[:, :-1, :].float().reshape(-1, logits.size(-1))
    return F.cross_entropy(lg, ids[:, 1:].reshape(-1)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", default="wikitext_long.txt")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--arm", required=True,
                    choices=["bf16", "post_sym", "post_zp",
                             "pre_sym", "pre_zp"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(a.text).read() * 20, return_tensors="pt").input_ids[0]
    ids1 = ids[:a.ctx].unsqueeze(0).cuda()
    ids2 = ids[a.ctx:a.ctx + N2].unsqueeze(0).cuda()

    with torch.inference_mode():
        clean = model(ids1, use_cache=True).past_key_values
        o2 = model(ids2, past_key_values=copy.deepcopy(clean),
                   use_cache=False)
        nll0 = nll_of(o2.logits, ids2)

        if a.arm.startswith("post_"):
            pkv = copy.deepcopy(clean)
            for layer in pkv.layers:
                k = layer.keys.float()
                if a.arm == "post_sym":
                    k2 = qe(k)
                else:
                    mu = k.mean(dim=-2, keepdim=True)
                    k2 = mu + qe(k - mu)
                layer.keys.copy_(k2.to(layer.keys.dtype))
            pkv_hook = None
        else:
            pkv_hook = []
            handle = None
            if a.arm != "bf16":
                def hook(_m, _inp, out):
                    x = out.float()
                    if a.arm == "pre_sym":
                        out2 = qe(x)
                    else:
                        mu = x.mean(dim=1, keepdim=True)
                        out2 = mu + qe(x - mu)
                    pkv_hook.append(out2.to(out.dtype))
                    return out2.to(out.dtype)
                handle = model.model.layers[0].self_attn.k_proj.register_forward_hook(hook)
            pkv = model(ids1, use_cache=True).past_key_values
            if handle is not None:
                handle.remove()
        o2 = model(ids2, past_key_values=pkv, use_cache=False)
        nll = nll_of(o2.logits, ids2)

    row = {"model": a.model.rstrip("/").split("/")[-1], "ctx": a.ctx,
           "arm": a.arm, "nll_bf16": round(nll0, 4),
           "nll": round(nll, 4), "gap": round(nll - nll0, 4),
           "ppl": round(math.exp(min(nll, 20)), 3),
           "protocol": "longctx_fakequant_k_only"}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
