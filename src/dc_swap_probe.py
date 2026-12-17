"""DC swap: is FP8 lethality carried by the *trained* DC vector or by
DC magnitude at the L0 position?

Arms (keys of layer 0, e4m3):
  fp8_native        : keys as-is (cliff reference)
  fp8_centered      : DC removed (benign reference)
  fp8_resynth_match : trained DC replaced by a synthetic per-channel DC
                      with the SAME per-channel |mu_d| profile
                      (magnitude matched, direction random)
  fp8_resynth20     : trained DC replaced by synthetic DC with
                      DC/AC = 20 (L0's ratio)
  bf16_resynth      : synthetic DC, no quantization (BF16 cost of the
                      swap, like the Llama-injection BF16 degradation)
If fp8_resynth_match is benign while fp8_native cliffs, the lethality
is carried by the specific trained DC vector (its lattice placement
and its coupling with the trained query distribution), not by DC
magnitude.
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

    def probe(fn, seed=0, quant=False):
        torch.manual_seed(seed)
        with torch.inference_mode():
            pkv = copy.deepcopy(clean)
            layer = pkv.layers[0]
            k = k4(layer, model).float()
            mu = k.mean(dim=1, keepdim=True)
            ac = k - mu
            k2 = fn(mu, ac, seed)
            if quant:
                k2 = k2.to(torch.float8_e4m3fn).float()
            set_k4(layer, k2.to(ac.dtype), model)
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
        lg = o2.logits[:, :-1, :].float()
        return F.cross_entropy(
            lg.reshape(-1, lg.size(-1)), ids2[:, 1:].reshape(-1)).item()

    def synth(mu, ac, seed, match_profile):
        torch.manual_seed(seed)
        if match_profile:
            mag = mu.abs().mean(dim=1, keepdim=True)   # per-channel |mu|
        else:
            mag = 20.0 * ac.std(dim=1, keepdim=True)
        z = torch.randn(1, 1, mu.size(2), mu.size(3), device=mu.device)
        z = z / z.std()
        return ac + mag * z

    arms = [
        ("fp8_native", lambda mu, ac, s: mu + ac),
        ("fp8_centered", lambda mu, ac, s: ac),
        ("fp8_resynth_match",
         lambda mu, ac, s: synth(mu, ac, s, True).float()),
        ("fp8_resynth20",
         lambda mu, ac, s: synth(mu, ac, s, False).float()),
    ]
    for name, fn in arms:
        nll = probe(fn, quant=True)
        row = {"arm": name, "nll": round(nll, 4),
               "ppl": round(math.exp(min(nll, 20)), 2),
               "gap": round(nll - nll0, 4)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
    # BF16 cost of the swap
    nll = probe(lambda mu, ac, s: synth(mu, ac, s, False), quant=False)
    row = {"arm": "bf16_resynth20", "nll": round(nll, 4),
           "gap": round(nll - nll0, 4)}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
