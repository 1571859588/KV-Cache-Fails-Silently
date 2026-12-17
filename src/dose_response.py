#!/usr/bin/env python3
"""Exp10b — dose-response + cross-layer gain (ICML route A).

For layers j in {0, 7, 14, 27}, inject Gaussian noise with sigma =
eps * RMS(K_j) into the bf16 cache keys of layer j, sweep eps, n
seeds, measure chunk-2 NLL. Gain G(eps, j) = NLL(eps, j) / NLL(0).
"""
import argparse, math, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256
EPS_LIST = [1e-4, 1e-3, 1e-2, 5e-2, 1e-1]
LAYERS = [0, 7, 14, 27]
SEEDS = 5


def k4(layer, model):
    nh = model.config.num_key_value_heads
    k = layer.keys
    return k.permute(0, 2, 1, 3) if k.dim() == 4 else k.view(
        *k.shape[:2], nh, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[:N1].unsqueeze(0).cuda()
    ids2 = ids[N1:N1 + N2].unsqueeze(0).cuda()

    with torch.inference_mode():
        # clean NLL per seed (shared cache base)
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            pkv = model(ids1, use_cache=True).past_key_values
            with torch.inference_mode():
                o2 = model(ids2, past_key_values=pkv, use_cache=False)
            logits = o2.logits[:, :-1, :].float()
            nll0 = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                ids2[:, 1:].reshape(-1)).item()
            for j in LAYERS:
                for eps in EPS_LIST:
                    torch.manual_seed(seed)
                    pkv = model(ids1, use_cache=True).past_key_values
                    layer = pkv.layers[j]
                    k = k4(layer, model).float()
                    rms = k.std().item()
                    k = k + eps * rms * torch.randn_like(k)
                    layer.keys.copy_(k.to(layer.keys.dtype).permute(
                        0, 2, 1, 3) if layer.keys.dim() == 4 else
                        k.to(layer.keys.dtype).reshape(layer.keys.shape))
                    with torch.inference_mode():
                        o2 = model(ids2, past_key_values=pkv,
                                   use_cache=False)
                    logits = o2.logits[:, :-1, :].float()
                    nll = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        ids2[:, 1:].reshape(-1)).item()
                    row = {"layer": j, "eps": eps, "seed": seed,
                           "nll": nll, "nll0": nll0,
                           "gain": math.exp(nll - nll0)}
                    print("ROW", json.dumps(row))
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
