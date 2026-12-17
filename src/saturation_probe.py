"""Saturation vs mantissa: why is e5m2 *less* destructive than e4m3?

e4m3 range is ±448; e5m2 is ±57344. If the L0 key distribution has
entries beyond 448, e4m3 *saturates* them (clips to max-normal),
a systematic common-mode error independent of mantissa width.

Arms (keys-only, all layers):
  e4m3          : native FP8 KV (the cliff)
  e5m2          : lower mantissa, wider exponent
  clip448_e5m2  : clip to ±448 first, then e5m2 — isolates the
                  exponent-range effect: if this reproduces the e4m3
                  cliff, saturation (not mantissa width) is the cause.
  sat_frac      : per-layer fraction of |k| > 448 and max |k|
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

    # saturation statistics per layer (keys)
    with torch.inference_mode():
        pkv = copy.deepcopy(clean)
        for li, layer in enumerate(pkv.layers):
            k = k4(layer, model).float()
            frac = (k.abs() > 448).float().mean().item()
            mx = k.abs().max().item()
            if li < 3 or li == model.config.num_hidden_layers - 1 or frac > 0:
                print("SAT", json.dumps(
                    {"layer": li, "frac_gt448": round(frac, 5),
                     "max_abs": round(mx, 1)}), flush=True)
        sat_rows = []
        for li, layer in enumerate(pkv.layers):
            k = k4(layer, model).float()
            sat_rows.append({"layer": li,
                             "frac_gt448": (k.abs() > 448).float()
                             .mean().item(),
                             "max_abs": k.abs().max().item()})
    with open(a.out, "a") as f:
        for r in sat_rows:
            f.write(json.dumps({"arm": "sat_stats", **r}) + "\n")

    def nll_with(transform):
        with torch.inference_mode():
            pkv = copy.deepcopy(clean)
            for layer in pkv.layers:
                k = k4(layer, model).float()
                set_k4(layer, transform(k).to(k.dtype), model)
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
        lg = o2.logits[:, :-1, :].float()
        nll = F.cross_entropy(
            lg.reshape(-1, lg.size(-1)), ids2[:, 1:].reshape(-1)).item()
        return nll, math.exp(min(nll, 20))

    e4m3, e5m2 = torch.float8_e4m3fn, torch.float8_e5m2
    arms = {
        "e4m3": lambda k: k.to(e4m3).float(),
        "e5m2": lambda k: k.to(e5m2).float(),
        "clip448_e5m2": lambda k: k.clamp(-448, 448).to(e5m2).float(),
        "clip448_only_bf16": lambda k: k.clamp(-448, 448),
    }
    for name, fn in arms.items():
        nll, ppl = nll_with(fn)
        row = {"arm": name, "nll": round(nll, 4), "ppl": round(ppl, 2)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
