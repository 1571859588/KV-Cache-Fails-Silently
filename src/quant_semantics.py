#!/usr/bin/env python3
"""Exp10c — quantization semantics: common-mode error is format-dependent.

Qwen2.5-7B, no layer protection, chunk-2 probe. Arms:
  S1 per-tensor symmetric e4m3   (production FP8 path)  -> cliff
  S2 per-channel asymmetric int8 (zero-point per channel, KIVI-style)
  S3 per-tensor asymmetric int8  (global zero-point)
  S4 per-channel symmetric int8  (scale only, no zero-point)
Prediction: arms with a zero-point (S2, S3) absorb the DC offset and
stay near BF16; symmetric arms (S1, S4) keep the cliff.
"""
import argparse, math, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256


def q_symmetric_pt(x, bits=8):
    """per-tensor symmetric, int-scale"""
    s = x.abs().max() / (2 ** (bits - 1) - 1)
    return torch.round(x / s).clamp(-(2 ** (bits - 1)),
                                     2 ** (bits - 1) - 1) * s


def q_asym_channel(x, bits=8):
    """asymmetric with per-channel zero-point (channel = head dim).
    x: (..., D). min/max over token axis (dim=-2) per (head, d)."""
    lo = x.min(dim=-2, keepdim=True).values
    hi = x.max(dim=-2, keepdim=True).values
    scale = (hi - lo) / (2 ** bits - 1)
    zp = lo
    q = torch.round((x - zp) / scale.clamp(min=1e-12))
    return q.clamp(0, 2 ** bits - 1) * scale + zp


def q_asym_tensor(x, bits=8):
    lo, hi = x.min(), x.max()
    scale = (hi - lo) / (2 ** bits - 1)
    q = torch.round((x - lo) / max(scale.item(), 1e-12))
    return q.clamp(0, 2 ** bits - 1) * scale + lo


def q_sym_channel(x, bits=8):
    """per-channel symmetric (scale only)"""
    s = x.abs().max(dim=-2, keepdim=True).values / (2 ** (bits - 1) - 1)
    return torch.round(x / s.clamp(min=1e-12)).clamp(
        -(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * s


ARMS = {
    "S1_sym_pt_e4m3": lambda x: x.to(torch.float8_e4m3fn).to(x.dtype),
    "S2_asym_ch": lambda x: q_asym_channel(x, 8),
    "S3_asym_pt": lambda x: q_asym_tensor(x, 8),
    "S4_sym_ch": lambda x: q_sym_channel(x, 8),
}


def k4(layer, model):
    nh = model.config.num_key_value_heads
    k = layer.keys
    return k.permute(0, 2, 1, 3) if k.dim() == 4 else k.view(
        *k.shape[:2], nh, -1)


def set_k4(layer, t, model):
    k = layer.keys
    layer.keys.copy_(t.permute(0, 2, 1, 3) if k.dim() == 4
                     else t.reshape(k.shape))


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
        # bf16 reference
        pkv = model(ids1, use_cache=True).past_key_values
        o2 = model(ids2, past_key_values=pkv, use_cache=False)
        nll0 = F.cross_entropy(
            o2.logits[:, :-1, :].float().reshape(-1, o2.logits.size(-1)),
            ids2[:, 1:].reshape(-1)).item()
        print("ROW", json.dumps({"arm": "bf16", "nll": nll0}))
        with open(a.out, "a") as f:
            f.write(json.dumps({"model": a.model.split("/")[-1],
                                "arm": "bf16", "nll": nll0}) + "\n")
        for arm, fn in ARMS.items():
            pkv = model(ids1, use_cache=True).past_key_values
            for layer in pkv.layers:
                k = k4(layer, model).float()
                v = layer.values.float()
                set_k4(layer, fn(k).to(layer.keys.dtype), model)
                layer.values.copy_(fn(v).to(layer.values.dtype))
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
            nll = F.cross_entropy(
                o2.logits[:, :-1, :].float().reshape(
                    -1, o2.logits.size(-1)),
                ids2[:, 1:].reshape(-1)).item()
            row = {"model": a.model.split("/")[-1], "arm": arm,
                   "nll": nll, "ppl": math.exp(min(nll, 20))}
            print("ROW", json.dumps(row))
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
