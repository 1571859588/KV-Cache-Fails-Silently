"""Exp10g — Reviewer Q3: is mean-centering exact under RoPE?
The k_proj bias passes through RoPE, so the DC offset is
position-dependent: mu_s = R_s b. A single-vector correction uses
the position-averaged mu_bar; we quantify the residual on the real
layer-0 cache and the resulting attention-logit error."""
import json, math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
M = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/experiments/common/models/"
     "Qwen2.5-7B-Instruct")
R = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results"

tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(
    M, torch_dtype=torch.bfloat16).cuda().eval()
ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0][:1024].unsqueeze(0).cuda()
with torch.inference_mode():
    pkv = model(ids, use_cache=True).past_key_values
    k = pkv.layers[0].keys.float()
    if k.dim() == 4 and k.shape[1] != model.config.num_key_value_heads:
        k = k.permute(0, 2, 1, 3)      # (1, H, T, D)
K = k[0]                               # (H, T, D)
H, T, D = K.shape
print("ROW layout", (H, T, D), flush=True)

# per-position DC vector (mean over heads), and the single global vector
v_s = K.mean(dim=0)                    # (T, D)
v_bar = v_s.mean(dim=0, keepdim=True)  # (1, D)
res = v_s - v_bar
res_ratio = res.norm(dim=-1).mean() / v_s.norm(dim=-1).mean()
cos = torch.nn.functional.cosine_similarity(v_s, v_bar.expand_as(v_s),
                                            dim=-1, eps=1e-8)
print("ROW residual_ratio", round(res_ratio.item(), 3),
      "cos_min", round(cos.min().item(), 3),
      "cos_mean", round(cos.mean().item(), 3), flush=True)

# logit-scale error of the residual against random unit query directions
torch.manual_seed(0)
Q = torch.randn(256, D, device=K.device)
Q = Q / Q.norm(dim=-1, keepdim=True)
dlogit = torch.einsum("td,qd->tq", res, Q) / math.sqrt(D)
print("ROW residual_dlogit_std", round(dlogit.std().item(), 4),
      "vs full_dlogit_std",
      round((v_s @ Q.T / math.sqrt(D)).std().item(), 4), flush=True)

# centering residual in quantization error: single-vector vs exact-per-position
mu_global = K.mean(dim=1, keepdim=True)                 # (H, 1, D)
e_single = K - mu_global
e_exact = K - v_s.unsqueeze(0)                         # broadcast over heads
q_single = e_single.to(torch.float8_e4m3fn).float() - e_single
q_exact = e_exact.to(torch.float8_e4m3fn).float() - e_exact
print("ROW err_rms single", round(q_single.pow(2).mean().sqrt().item(), 4),
      "exact", round(q_exact.pow(2).mean().sqrt().item(), 4),
      "raw", round((K.to(torch.float8_e4m3fn).float() - K)
                   .pow(2).mean().sqrt().item(), 4), flush=True)

with open(R + "/exp10_rope_residual.jsonl", "w") as f:
    f.write(json.dumps({
        "layout": [H, T, D],
        "residual_ratio": round(res_ratio.item(), 3),
        "dc_cos_min": round(cos.min().item(), 3),
        "dc_cos_mean": round(cos.mean().item(), 3),
        "residual_dlogit_std": round(dlogit.std().item(), 4),
        "full_dlogit_std": round((v_s @ Q.T / math.sqrt(D)).std().item(), 4),
        "err_rms_single": round(q_single.pow(2).mean().sqrt().item(), 4),
        "err_rms_exact": round(q_exact.pow(2).mean().sqrt().item(), 4),
        "err_rms_raw": round((K.to(torch.float8_e4m3fn).float() - K)
                             .pow(2).mean().sqrt().item(), 4)}) + "\n")
