"""Paired factorial: layer coverage x centering, same cast, scale, windows.

The central contradiction to resolve:
  - All-layer per-channel zero-point e4m3: near-BF16 (the 2x2 repair)
  - Layer-0-only per-channel zero-point e4m3: still cliff (+3.02)

Factorial design (2 x 2, same e4m3 cast, same scale rule, same windows):
  Factor A: layer coverage  = {layer-0 only, all layers}
  Factor B: centering       = {off (symmetric), on (zero-point)}

Run on Qwen2.5-7B-Instruct, 3 windows, report continuation NLL.
"""
import argparse, copy, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

M = "/das/ts02/home/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct"
WT = ("/das/ts02/home/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def q_sym(k):
    """Symmetric per-tensor e4m3: the production path."""
    s = k.abs().max().clamp(min=1e-10) / 448.0
    return ((k / s).to(torch.float8_e4m3fn).float() * s).to(k.dtype)


def q_zp(k):
    """Per-channel zero-point e4m3 — exact reproduction of the original 2x2.

    Uses min-max midpoint (NOT token mean) as the zero-point, then direct
    e4m3 cast of the residual. This matches format_2x2_unified.py exactly."""
    B, H, T, D = k.shape
    lo = k.min(dim=2, keepdim=True).values
    hi = k.max(dim=2, keepdim=True).values
    mid = (lo + hi) / 2
    return (k - mid).to(torch.float8_e4m3fn).float() + mid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", choices=["l0", "all"], required=True)
    ap.add_argument("--centering", choices=["sym", "zp"], required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(M)
    model = AutoModelForCausalLM.from_pretrained(
        M, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[a.offset:a.offset + 1024].unsqueeze(0).cuda()
    ids2 = ids[a.offset + 1024:a.offset + 1280].unsqueeze(0).cuda()

    quant_fn = q_sym if a.centering == "sym" else q_zp

    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values
        for i, layer in enumerate(pkv.layers):
            if a.coverage == "l0" and i != 0:
                continue
            # quantize K and V for the covered layers
            for t_name in ("keys", "values"):
                t = getattr(layer, t_name)
                if t is not None:
                    t.copy_(quant_fn(t.float()))

        o2 = model(ids2, past_key_values=pkv, use_cache=False)

    lg = o2.logits[:, :-1, :].float()
    nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                          ids2[:, 1:].reshape(-1)).item()
    row = {"coverage": a.coverage, "centering": a.centering,
           "offset": a.offset, "nll": round(nll, 4)}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
