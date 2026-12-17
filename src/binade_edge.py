"""Fine sweep of the cliff onset: alpha in [0.96, 1.005], e4m3 and e5m2.
Locates the exact DC-placement threshold where the repair window ends."""
import subprocess, sys, json, os

R = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results"
# reuse binade_theory2 with a custom alpha list via env-free small edit:
# simplest: import and monkeypatch is messy; instead run binade_theory2
# with a filtered set by post-processing is not possible (it runs all).
# So we run a tiny inline copy with the fine grid.
import torch, torch.nn.functional as F, math, copy, argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binade_theory2 import k4, set_k4, ulp_of, WT

MODEL = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/"
         "models/Qwen2.5-7B-Instruct")
OUT = R + "/exp10_binade_edge.jsonl"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16).cuda().eval()
ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
ids1 = ids[:1024].unsqueeze(0).cuda()
ids2 = ids[1024:1280].unsqueeze(0).cuda()
with torch.inference_mode():
    clean = model(ids1, use_cache=True).past_key_values

alphas = [0.960, 0.970, 0.980, 0.985, 0.990, 0.995, 1.000, 1.005]
for fname, fdt in [("e4m3", torch.float8_e4m3fn),
                   ("e5m2", torch.float8_e5m2)]:
    for alpha in alphas:
        with torch.inference_mode():
            pkv = copy.deepcopy(clean)
            for layer in pkv.layers:
                k = k4(layer, model).float()
                mu = k.mean(dim=1, keepdim=True)
                kq = (alpha * mu + (k - mu)).to(fdt).float()
                set_k4(layer, kq.to(k.dtype), model)
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
        nll = F.cross_entropy(
            o2.logits[:, :-1, :].float().reshape(-1, o2.logits.size(-1)),
            ids2[:, 1:].reshape(-1)).item()
        row = {"fmt": fname, "alpha": alpha, "nll": round(nll, 4),
               "ppl": round(math.exp(min(nll, 20)), 2)}
        print("ROW", json.dumps(row), flush=True)
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")
