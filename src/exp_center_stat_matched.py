"""Matched centering-statistic comparison (review Q1).

Same protocol, same model, same windows, same cast — the ONLY variable
is which centering statistic is used:

  1. global_per_dim   : one mean per dim position (shared across heads)
                          (matches exp9 center_probe.py's fp8_center)
  2. pc_minmax_mid     : per-(head,dim) (min+max)/2 midpoint
                          (matches format_2x2_unified.py's fp8_asym_ch)
  3. pc_token_mean     : per-(head,dim) mean over tokens
                          (the failed replication attempt)

All arms: layer-0 K only, raw e4m3 cast of the residual, restore the
center. 3 windows.
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

M = "/das/ts02/home/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct"
WT = ("/das/ts02/home/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def center_global_per_dim(k):
    """One mean per dim position, shared across all heads (exp9 style)."""
    B, H, T, D = k.shape
    mu = k.reshape(-1, D).mean(dim=0)              # (D,)
    return (k - mu).to(torch.float8_e4m3fn).float() + mu


def center_pc_minmax_mid(k):
    """Per-(head,dim) min-max midpoint (original 2x2 style)."""
    lo = k.min(dim=2, keepdim=True).values          # (B,H,1,D)
    hi = k.max(dim=2, keepdim=True).values
    mid = (lo + hi) / 2
    return (k - mid).to(torch.float8_e4m3fn).float() + mid


def center_pc_token_mean(k):
    """Per-(head,dim) mean over tokens (the failed replication)."""
    mu = k.mean(dim=2, keepdim=True)                # (B,H,1,D)
    return (k - mu).to(torch.float8_e4m3fn).float() + mu


ARMS = {
    "global_per_dim": center_global_per_dim,
    "pc_minmax_mid": center_pc_minmax_mid,
    "pc_token_mean": center_pc_token_mean,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(M)
    model = AutoModelForCausalLM.from_pretrained(
        M, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[a.offset:a.offset + 1024].unsqueeze(0).cuda()
    ids2 = ids[a.offset + 1024:a.offset + 1280].unsqueeze(0).cuda()

    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values
        k0 = pkv.layers[0].keys
        kq = ARMS[a.arm](k0.float()).to(k0.dtype)
        k0.copy_(kq)
        o2 = model(ids2, past_key_values=pkv, use_cache=False)

    lg = o2.logits[:, :-1, :].float()
    nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                          ids2[:, 1:].reshape(-1)).item()
    row = {"arm": a.arm, "offset": a.offset, "nll": round(nll, 4)}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
