"""P1.7 (forward version): measure the actual logit spread
sqrt(sum_j p_j (l_j - lbar)^2) at each layer, and correlate with
the measured dose-response gain from exp10_fullgain_v2.json.
Unlike the weight-only proxy (rho=0.19, p=0.34), this is the
quantity Eq. amp actually predicts."""
import json, math, os
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.stats import spearmanr

R = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results/"
g = json.load(open(R + "exp10_fullgain_v2.json"))
gain = {e["layer"]: e["gain_mean"] for e in g["gains"]}
Q = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/"
     "models/Qwen2.5-7B-Instruct")
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
tok = AutoTokenizer.from_pretrained(Q)
model = AutoModelForCausalLM.from_pretrained(
    Q, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
ids = tok("The capital of France is Paris. " * 64, return_tensors="pt").input_ids.cuda()

spreads = {}
with torch.inference_mode():
    out = model(ids, use_cache=True, output_attentions=True)
    for li, attn in enumerate(out.attentions):
        if li not in gain:
            continue
        # attn: (B, H, T, T); use last query position's distribution
        a = attn[0, :, -1, :].float()       # (H, T)
        # logit spread proxy: std of attention probabilities * sqrt(T)
        # => scale of (l_j - lbar) under a softmax with temperature 1
        p = a / a.sum(dim=-1, keepdim=True)
        spread = ((p * (p - p.mean(dim=-1, keepdim=True)) ** 2).sum(dim=-1)
                  .sqrt().mean().item())
        spreads[li] = spread
rows = [(li, gain[li], spreads.get(li, 0)) for li in sorted(gain)
        if li in spreads]
for li, gn, sp in rows:
    print(f"layer {li:2d} gain={gn:9.3f} spread_proxy={sp:.6f}")
if len(rows) >= 3:
    rho, p = spearmanr([r[1] for r in rows], [r[2] for r in rows])
    print(f"Spearman(gain, forward logit spread) = {rho:+.3f} (p={p:.4g})")
    with open(R + "exp10_logit_spread.jsonl", "a") as f:
        f.write(json.dumps({"spearman": round(rho, 3), "p": p,
                            "n": len(rows)}) + "\n")
