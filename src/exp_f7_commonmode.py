"""Review F7: common-mode definition, per-query-centered residual, and a
position-preserving content-shuffle control.

For layer-0 keys k (clean) and quantized khat = Q(k):
  ds[t, q] = q . (khat_t - k_t)            per (head, token, query)
  common-mode mu_ds[t, q] ... = cross-TOKEN mean of ds for each (head, q)
  ratio = E|mu_ds| / E sigma_ds            (the reported 0.73 / 0.14)
  centered_rms = RMS of ds - mu_ds         (what remains after per-query
                                            centering = the token-varying
                                            part that softmax DOES see)

Control (position-preserving, content-breaking): hybrid = k_textA +
(Q(k_textB) - k_textB), i.e. the residual of a DIFFERENT text at the SAME
positions. Preserves positional structure (position t keeps a typical
residual), breaks token-content alignment. Compare with the native residual
and the token-roll control.
"""
import copy, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

M = "/das/ts02/home/yuntaonie/nyt/gpu-infra/experiments/common/models/Qwen2.5-7B-Instruct"
WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
tok = AutoTokenizer.from_pretrained(M)
m = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.bfloat16).cuda().eval()
ids = tok(open(WT).read() * 8, return_tensors="pt").input_ids[0]
idsA1, idsA2 = ids[:1024], ids[1024:1280]          # text A (eval)
idsB1 = ids[8192:9216]                             # text B (donor, disjoint)


def nll_with(cache):
    with torch.inference_mode():
        o = m(idsA2.unsqueeze(0).cuda(), past_key_values=cache,
              use_cache=False)
    lg = o.logits[:, :-1, :].float()
    return F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                           idsA2.unsqueeze(0).cuda()[:, 1:].reshape(-1)).item()


with torch.inference_mode():
    pkvA = m(idsA1.unsqueeze(0).cuda(), use_cache=True).past_key_values
    pkvB = m(idsB1.unsqueeze(0).cuda(), use_cache=True).past_key_values
    bf16 = nll_with(copy.deepcopy(pkvA))

kA = pkvA.layers[0].keys.float()   # (1, H, T, D)
kB = pkvB.layers[0].keys.float()

# ---- part 1: common-mode anatomy per format ----
torch.manual_seed(0)
Qd = torch.randn(200, kA.shape[1], kA.shape[3], device=kA.device)

def anatomy(khat, name):
    dk = (khat - kA)[0]                     # (H, T, D)
    ds = torch.einsum("qhd,htd->htq", Qd, dk)   # (H, T, Q)
    mu = ds.mean(dim=1)                     # (H, Q) common mode per query
    sd = ds.std(dim=1)
    ratio = (mu.abs().mean() / sd.mean()).item()
    centered = ds - mu[:, None, :]
    row = {"arm": name, "mu_over_sd": round(ratio, 4),
           "ds_rms": round(ds.pow(2).mean().sqrt().item(), 4),
           "centered_rms": round(centered.pow(2).mean().sqrt().item(), 4),
           "centered_frac": round((centered.pow(2).mean() /
                                   ds.pow(2).mean()).item(), 4)}
    print("ROW", json.dumps(row), flush=True)
    return row

rows = []
for fmt, name in ((torch.float8_e4m3fn, "e4m3"), (torch.float8_e5m2, "e5m2")):
    rows.append(anatomy(kA.to(fmt).float(), name))
# int8 per-tensor symmetric (step from absmax)
amax = kA.abs().max()
step = amax / 127.0
ki = torch.round(kA / step).clamp(-127, 127) * step
rows.append(anatomy(ki, "int8_sym"))

# ---- part 2: residual transplant (position-preserving content break) ----
def with_layer0(knew):
    pkv = copy.deepcopy(pkvA)
    pkv.layers[0].keys.copy_(knew.to(pkv.layers[0].keys.dtype))
    return nll_with(pkv)

res = {}
res["bf16"] = bf16
res["native_e4m3"] = with_layer0(kA.to(torch.float8_e4m3fn).float())
rA = kA.to(torch.float8_e4m3fn).float() - kA
rB = kB.to(torch.float8_e4m3fn).float() - kB
res["transplant_B"] = with_layer0(kA + rB)            # same positions, other content
roll = rA[:, :, torch.randperm(rA.shape[2]), :]
res["roll_perm"] = with_layer0(kA + roll)             # classic roll control
print("ROW", json.dumps({"residuals": {k: round(v, 4) for k, v in res.items()},
                         "bf16": round(bf16, 4)}), flush=True)
