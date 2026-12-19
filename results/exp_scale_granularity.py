"""Scale-granularity matched ablation (review response A).

Separates the offset effect from the channel-granularity effect in the
layer-0 K quantization on Qwen2.5-7B-Instruct. 2x2 design:

  Arm 1: per-tensor symmetric   (existing cliff baseline)
  Arm 2: per-channel symmetric  (same granularity as zero-point, NO offset)
  Arm 3: per-channel zero-point (existing repair)
  Arm 4: per-tensor zero-point  (offset but coarse granularity)

If the repair is purely from the offset, arms 2 and 4 should both show
the cliff; if granularity matters independently, arms 2 should improve.
"""
import argparse, copy, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

M = "/das/ts02/home/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct"
WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def quantize_pt_sym(k):
    """Per-tensor symmetric FP8: one scale, direct e4m3 cast."""
    s = k.abs().max().clamp(min=1e-10) / 448.0
    return (k / s).to(torch.float8_e4m3fn).float() * s


def quantize_pc_sym(k):
    """Per-channel symmetric FP8: per-channel scale, direct e4m3 cast."""
    B, H, T, D = k.shape
    kf = k[0].reshape(H * D, T)
    s = kf.abs().max(dim=1, keepdim=True).values.clamp(min=1e-10) / 448.0
    kq = (kf / s).to(torch.float8_e4m3fn).float() * s
    return kq.reshape(1, H, T, D)


def quantize_pc_zp(k):
    """Per-channel zero-point FP8: center then direct e4m3 cast."""
    B, H, T, D = k.shape
    kf = k[0].reshape(H * D, T).float()
    mu = kf.mean(dim=1, keepdim=True)
    centered = kf - mu
    s = centered.abs().max(dim=1, keepdim=True).values.clamp(min=1e-10) / 448.0
    kq = (centered / s).to(torch.float8_e4m3fn).float() * s + mu
    return kq.reshape(1, H, T, D)


def quantize_pt_zp(k):
    """Per-tensor zero-point FP8: global center then direct e4m3 cast."""
    mu = k.float().mean()
    centered = k.float() - mu
    s = centered.abs().max().clamp(min=1e-10) / 448.0
    return ((centered / s).to(torch.float8_e4m3fn).float() * s + mu).to(k.dtype)


ARMS = {
    "pt_sym": quantize_pt_sym,
    "pc_sym": quantize_pc_sym,
    "pc_zp": quantize_pc_zp,
    "pt_zp": quantize_pt_zp,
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
        # quantize ONLY layer-0 keys with the chosen arm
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
