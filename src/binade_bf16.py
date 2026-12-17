"""Per-alpha BF16 baseline sweep (review F4).

Same protocol as binade_theory2.py: scale the per-token DC (token-mean) of
layer-0 cached keys by alpha, but do NOT quantize -- the unquantized
intervention-only reference at each alpha. Yields the paired BF16 baseline
the reviewer asked to see alongside the quantized gap.
"""
import argparse, copy, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def k4(layer, model):
    k = layer.keys
    if k.dim() == 4:
        return k.permute(0, 2, 1, 3)
    nkv = model.config.num_key_value_heads
    return k.view(*k.shape[:2], nkv, -1)


def set_k4(layer, t, model):
    k = layer.keys
    layer.keys.copy_(t.permute(0, 2, 1, 3) if k.dim() == 4
                     else t.reshape(k.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[:1024].unsqueeze(0).cuda()
    ids2 = ids[1024:1280].unsqueeze(0).cuda()

    with torch.inference_mode():
        clean = model(ids1, use_cache=True).past_key_values
        o2 = model(ids2, past_key_values=copy.deepcopy(clean),
                   use_cache=False)
    nll0 = F.cross_entropy(
        o2.logits[:, :-1, :].float().reshape(-1, o2.logits.size(-1)),
        ids2[:, 1:].reshape(-1)).item()
    print("ROW", json.dumps({"arm": "clean_bf16", "nll": round(nll0, 4)}),
          flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps({"arm": "clean_bf16", "nll": round(nll0, 4)}) + "\n")

    alphas = ([0.0, 0.5] + [round(0.9 + 0.025 * i, 3) for i in range(33)]
              + [1.5, 2.0])
    for alpha in alphas:
        with torch.inference_mode():
            pkv = copy.deepcopy(clean)
            for layer in pkv.layers:
                k = k4(layer, model).float()
                mu = k.mean(dim=1, keepdim=True)
                knew = alpha * mu + (k - mu)   # intervention only, no cast
                set_k4(layer, knew.to(k.dtype), model)
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
        nll = F.cross_entropy(
            o2.logits[:, :-1, :].float().reshape(-1, o2.logits.size(-1)),
            ids2[:, 1:].reshape(-1)).item()
        row = {"arm": f"bf16_alpha_{alpha}", "fmt": "bf16", "alpha": alpha,
               "nll": round(nll, 4), "ppl": round(math.exp(min(nll, 20)), 2)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
