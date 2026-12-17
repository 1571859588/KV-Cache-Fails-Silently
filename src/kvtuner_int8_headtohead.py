"""P0.2: KVTuner-style INT8 assignment vs FP8 on Qwen2.5-7B.

KVTuner (Li et al. 2025) searches layer-wise INT8/FP8 assignments;
format law predicts INT8 is benign everywhere. We emulate the
zero-point INT8 family at four granularity levels on the full cache
and measure the chunk-2 NLL gap:
  int8_sym_pertensor, int8_sym_perchannel, int8_asym_pertensor,
  int8_asym_perchannel  (all 8-bit, zero-point/symmetric)
Plus fp8_e4m3 and bf16 controls. If all four INT8 arms are
BF16-identical while FP8 cliffs, KVTuner's search space cannot
contain this failure mode.
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def quant_int8(t, symmetric, perchannel):
    t = t.float()
    if perchannel:
        # per (head, dim) channel across tokens
        if t.dim() == 4:
            dims = (0, 2)   # (B,T) per head/dim
        else:
            dims = (0,)
        amax = t.abs().amax(dim=dims, keepdim=True).clamp(min=1e-6)
        if symmetric:
            scale = amax / 127
            z = torch.zeros_like(scale)
        else:
            mn = t.amin(dim=dims, keepdim=True)
            mx = t.amax(dim=dims, keepdim=True)
            scale = (mx - mn).clamp(min=1e-6) / 255
            z = mn
    else:
        amax = t.abs().max().clamp(min=1e-6)
        if symmetric:
            scale = amax / 127
            z = torch.tensor(0.0, device=t.device)
        else:
            mn, mx = t.min(), t.max()
            scale = (mx - mn).clamp(min=1e-6) / 255
            z = mn
    q = torch.clamp(torch.round((t - z) / scale), -128, 127)
    return (q * scale + z).to(t.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1, ids2 = ids[:1024].unsqueeze(0).cuda(), ids[1024:1280].unsqueeze(0).cuda()
    arms = [("bf16", None),
            ("fp8_e4m3", "fp8"),
            ("int8_sym_pertensor", (True, False)),
            ("int8_sym_perchannel", (True, True)),
            ("int8_asym_pertensor", (False, False)),
            ("int8_asym_perchannel", (False, True))]
    with torch.inference_mode():
        for name, cfg in arms:
            pkv = model(ids1, use_cache=True).past_key_values
            if cfg == "fp8":
                for layer in pkv.layers:
                    for t in (layer.keys, layer.values):
                        t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
            elif cfg is not None:
                sym, pch = cfg
                for layer in pkv.layers:
                    for t in (layer.keys, layer.values):
                        t.copy_(quant_int8(t, sym, pch).to(t.dtype))
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
            lg = o2.logits[:, :-1, :].float()
            nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                                  ids2[:, 1:].reshape(-1)).item()
            row = {"model": a.model.split("/")[-1], "arm": name,
                   "nll": round(nll, 4), "ppl": round(math.exp(min(nll, 20)), 3)}
            print("ROW", json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
