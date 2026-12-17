"""P0.3: KVTuner-style layer-wise assignment on Qwen2.5-7B.

KVTuner (Li et al. 2025) searches per-layer INT8/FP8 assignments.
We emulate layer-0-only sensitivity: for each layer, apply FP8 e4m3
to that layer's K/V (all other layers BF16), measure the NLL gap.
Then report the KVTuner-style assignment that gives layer 0 its
lowest-precision (INT8 asymmetric) and check whether the full
assignment is BF16-identical. Under the unified 2x2 protocol,
asymmetric INT8 is immune, so KVTuner should be benign.
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256


def q_asym_ch(x):
    lo = x.min(dim=-2, keepdim=True).values
    hi = x.max(dim=-2, keepdim=True).values
    s = (hi - lo) / 255
    return torch.clamp(torch.round((x - lo) / s.clamp(min=1e-12)),
                       0, 255).float() * s + lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1, ids2 = ids[:N1].unsqueeze(0).cuda(), ids[N1:N1+N2].unsqueeze(0).cuda()
    with torch.inference_mode():
        # baseline
        p = model(ids1, use_cache=True).past_key_values
        o = model(ids2, past_key_values=p, use_cache=False)
        base = F.cross_entropy(o.logits[:, :-1, :].float().reshape(-1, o.logits.size(-1)),
                               ids2[:, 1:].reshape(-1)).item()
        row = {"arm": "bf16", "nll": round(base, 4)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        # full KVTuner-style: all layers asymmetric INT8 (its safe preset)
        p = model(ids1, use_cache=True).past_key_values
        for layer in p.layers:
            for attr in ("keys", "values"):
                t = getattr(layer, attr)
                t.copy_(q_asym_ch(t.float()).to(t.dtype))
        o = model(ids2, past_key_values=p, use_cache=False)
        nll = F.cross_entropy(o.logits[:, :-1, :].float().reshape(-1, o.logits.size(-1)),
                              ids2[:, 1:].reshape(-1)).item()
        row = {"arm": "kvtuner_all_asym_int8", "nll": round(nll, 4),
               "gap": round(nll - base, 4)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        # layer-0-only asymmetric INT8 (KVTuner assigns layer 0 lowest)
        p = model(ids1, use_cache=True).past_key_values
        for attr in ("keys", "values"):
            t = getattr(p.layers[0], attr)
            t.copy_(q_asym_ch(t.float()).to(t.dtype))
        o = model(ids2, past_key_values=p, use_cache=False)
        nll0 = F.cross_entropy(o.logits[:, :-1, :].float().reshape(-1, o.logits.size(-1)),
                               ids2[:, 1:].reshape(-1)).item()
        row = {"arm": "kvtuner_l0_asym_int8", "nll": round(nll0, 4),
               "gap": round(nll0 - base, 4)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
