"""Unified 2x2 format-law probe: symmetric/asymmetric x uniform/floating.

Fixes the v7 inconsistency: quant_semantics.py (S2/S3 asym INT8
immunE, NLL 1.60) vs kvtuner_int8_headtohead.py (asym INT8 3.63/5.66)
differed in the 'per-channel' axis and in the cache tensor layout.
Here we canonicalize every cache tensor to (B,H,T,D) and define:
  per-channel = per (head,dim), reduced over T (KIVI-style)
  per-tensor  = one scale/zp over the whole tensor
and apply the SAME protocol to all arms.

Arms (all 8-bit where applicable):
  bf16, fp8_sym_pt_e4m3, fp8_asym_ch (asymmetric FP8, extra cell),
  int8_sym_pt, int8_sym_ch, int8_asym_pt, int8_asym_ch
N1=1024 prompt, N2=256 continuation, chunked NLL.
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256


def canon(x, model):
    """canonicalize to (B,H,T,D)."""
    nh = model.config.num_key_value_heads
    if x.dim() != 4:
        return x.reshape(x.shape[0], x.shape[1], nh, -1).permute(0, 2, 1, 3)
    # HF DynamicCache: (B, H, T, D) already
    return x


def uncanon(x, ref, model):
    nh = model.config.num_key_value_heads
    if ref.dim() != 4:
        return x.permute(0, 2, 1, 3).reshape(ref.shape)
    return x


def quant(x, arm, per_t_channel=True):
    """x: (B,H,T,D) float."""
    B, H, T, D = x.shape
    if arm == "bf16":
        return x
    if arm == "fp8_sym_pt_e4m3":
        return x.to(torch.float8_e4m3fn).float()
    if arm == "fp8_asym_ch":
        # asymmetric FP8: per-(head,dim) zero-point, then e4m3 on residual
        lo = x.min(dim=2, keepdim=True).values
        hi = x.max(dim=2, keepdim=True).values
        mid = (lo + hi) / 2
        return (x - mid).to(torch.float8_e4m3fn).float() + mid
    # INT8 family
    qmax = 127
    if arm.endswith("_pt"):
        lo, hi = x.min(), x.max()
        if "asym" in arm:
            s = (hi - lo) / 255
            z = lo
            return torch.clamp(torch.round((x - z) / s.clamp(min=1e-12)),
                               0, 255).float() * s + z
        else:
            s = x.abs().max() / qmax
            return torch.clamp(torch.round(x / s.clamp(min=1e-12)),
                               -127, 127).float() * s
    else:  # per-channel = per (head,dim), reduce over T
        lo = x.min(dim=2, keepdim=True).values
        hi = x.max(dim=2, keepdim=True).values
        if "asym" in arm:
            s = (hi - lo) / 255
            z = lo
            return torch.clamp(torch.round((x - z) / s.clamp(min=1e-12)),
                               0, 255).float() * s + z
        else:
            s = x.abs().amax(dim=2, keepdim=True) / qmax
            return torch.clamp(torch.round(x / s.clamp(min=1e-12)),
                               -127, 127).float() * s


ARMS = ["bf16", "fp8_sym_pt_e4m3", "fp8_asym_ch",
        "int8_sym_pt", "int8_sym_ch", "int8_asym_pt", "int8_asym_ch"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[:N1].unsqueeze(0).cuda()
    ids2 = ids[N1:N1 + N2].unsqueeze(0).cuda()
    with torch.inference_mode():
        for arm in ARMS:
            pkv = model(ids1, use_cache=True).past_key_values
            for layer in pkv.layers:
                for attr in ("keys", "values"):
                    t = getattr(layer, attr)
                    ref = t
                    x = canon(t, model).float()
                    q = quant(x, arm)
                    setattr(layer, attr, uncanon(q.to(t.dtype), ref, model))
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
            nll = F.cross_entropy(
                o2.logits[:, :-1, :].float().reshape(-1, o2.logits.size(-1)),
                ids2[:, 1:].reshape(-1)).item()
            row = {"model": a.model.split("/")[-1], "arm": arm,
                   "nll": round(nll, 4), "ppl": round(math.exp(min(nll, 20)), 3)}
            print("ROW", json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
