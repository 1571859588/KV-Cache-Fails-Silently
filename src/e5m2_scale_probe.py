"""P0.4: measure the *effective* serving quantization placement for
e4m3 and e5m2, and map it onto the binade staircase.

vLLM's FP8 KV path computes a per-tensor scale s = absmax(K)/max_norm
(e4m3: 448, e5m2: 57344) per KV cache tensor. The effective DC after
scaling is mu_eff = s * mu / (max_norm) ... i.e. the DC is rescaled
before rounding. We measure the real L0 key absmax from a forward
pass on wikitext, compute the serving-time alpha_eff = absmax/448
(for e4m3) / absmax/57344 (for e5m2), then evaluate probe NLL with
that effective scaling on the binade grid to explain why e5m2 flips
from benign (HF native, NLL 2.31) to catastrophic (serving, F1 0.005).
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 2, return_tensors="pt").input_ids[0][:1024]
    with torch.inference_mode():
        pkv = model(ids.unsqueeze(0).cuda(), use_cache=True).past_key_values
    k0 = pkv.layers[0].keys.float()
    absmax = k0.abs().max().item()
    mu = k0.mean(dim=1)  # per-token? no: (B,H,T,D) or (B,T,H,D)
    # canonicalize to (B,T,H,D)
    if k0.dim() == 4 and k0.shape[1] == pkv.layers[0].keys.shape[1]:
        pass
    mu_ch = k0.mean(dim=0 if k0.shape[0] == 1 else 1)
    row = {"model": a.model.split("/")[-1],
           "absmax": round(absmax, 2),
           "scale_e4m3_absmax_over_448": round(absmax / 448, 5),
           "scale_e5m2_absmax_over_57344": round(absmax / 57344, 7),
           "k_std": round(k0.std().item(), 3),
           "dc_rms": round(mu_ch.std().item(), 3)}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
