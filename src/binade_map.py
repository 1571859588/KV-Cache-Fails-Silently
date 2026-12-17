"""Exp10f — binade-interaction map: how destructiveness depends on
where the DC-shifted key distribution falls inside the e4m3 binade
lattice. Scale the layer-mean by alpha (K' = alpha*mu + (K-mu)),
quantize keys-only at e4m3 (no layer protection), measure NLL.
alpha=1 reproduces the native cliff; alpha=0 is mean-centered keys."""
import argparse, json, math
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
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        with torch.inference_mode():
            pkv = model(ids1, use_cache=True).past_key_values
            for layer in pkv.layers:
                k = k4(layer, model).float()
                mu = k.mean(dim=-2, keepdim=True)
                kq = (alpha * mu + (k - mu)).to(torch.float8_e4m3fn).float()
                set_k4(layer, kq.to(k.dtype), model)
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
        nll = F.cross_entropy(
            o2.logits[:, :-1, :].float().reshape(-1, o2.logits.size(-1)),
            ids2[:, 1:].reshape(-1)).item()
        ppl = math.exp(min(nll, 20))
        print(f"ROW alpha={alpha} nll={nll:.3f} ppl={ppl:.2f}", flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps({"arm": f"dc_scale_{alpha}", "alpha": alpha,
                                "nll": nll, "ppl": ppl}) + "\n")


if __name__ == "__main__":
    main()
