"""Exp10e — delta-score anatomy: is the e4m3 cliff a common-mode
score shift? For the real layer-0 cache and sampled query directions,
measure per-token score perturbation ds = q.(khat - k) under each
format, then the cross-token mean (common-mode shift of the softmax
input) vs std, and the KL between quantized and clean attention."""
import json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
tok = AutoTokenizer.from_pretrained(
    "/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct")
m = AutoModelForCausalLM.from_pretrained(
    "/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct",
    torch_dtype=torch.bfloat16).cuda().eval()
ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0][:1024].unsqueeze(0).cuda()
with torch.inference_mode():
    pkv = m(ids, use_cache=True).past_key_values
    k = pkv.layers[0].keys.float()          # (1,4,1024,128)
torch.cuda.empty_cache()

B, H, T, D = k.shape
torch.manual_seed(0)
Q = torch.randn(200, H, D, device=k.device) * 1.0   # query directions

def stats(qhat, name):
    # ds[t, q] = q . (khat_t - k_t)  per head
    dk = (qhat - k)[0]  # (H,T,D)
    ds = torch.einsum("qhd,htd->htq", Q, dk)  # (H,T,Q)
    mu_ds = ds.mean(dim=1)              # cross-token mean (common-mode)
    sd_ds = ds.std(dim=1)
    ratio = (mu_ds.abs().mean() / sd_ds.mean()).item()
    # attention KL: uniform-ish routing (temperature effect proxy)
    logits = torch.einsum("qhd,htd->htq", Q, k[0])
    logits_q = torch.einsum("qhd,htd->htq", Q, qhat[0])
    p = F.softmax(logits, dim=1)
    p2 = F.softmax(logits_q, dim=1)
    kl = (p * (p.add(1e-12).log() - p2.add(1e-12).log())).sum(dim=1).mean().item()
    row = {"arm": name, "mu_over_sd": round(ratio, 4),
           "ds_rms": ds.pow(2).mean().sqrt().item(),
           "attn_kl": kl}
    print("ROW", json.dumps(row))
    return row

out = []
e4 = k.to(torch.float8_e4m3fn).float()
e5 = k.to(torch.float8_e5m2).float()
lo, hi = k.min(), k.max()
s8 = (hi - lo) / 255
i8 = torch.round((k - lo) / s8) * s8 + lo
out.append(stats(e4, "e4m3"))
out.append(stats(e5, "e5m2"))
out.append(stats(i8, "int8_uniform"))
# e4m3 error rolled along tokens (control)
err = e4 - k
rolled = k + err.roll(shifts=17, dims=2)
out.append(stats(rolled, "e4m3_rolled"))
R = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results"
with open(R + "/exp10_dscore.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
