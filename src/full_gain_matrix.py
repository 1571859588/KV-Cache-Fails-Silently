"""Exp10i — Reviewer W4: full cross-layer gain spectrum.
Inject Gaussian noise (eps * RMS(K_j)) into EVERY layer j in turn at
fixed eps, measure final-NLL gain G_j = exp(NLL_j - NLL_clean).
If layer 0 dominates, 'one-layer-wide amplifier' is a matrix fact,
not a four-sample coincidence. 3 seeds, 28 layers."""
import argparse, json, math, copy
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256
EPS = 5e-2
SEEDS = 3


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
    n_layers = model.config.num_hidden_layers

    def nll_of(pkv):
        with torch.inference_mode():
            o2 = model(ids2, past_key_values=pkv, use_cache=False)
        lg = o2.logits[:, :-1, :].float()
        return F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                               ids2[:, 1:].reshape(-1)).item()

    gains = {j: [] for j in range(n_layers)}
    for seed in range(SEEDS):
        for j in range(n_layers):
            torch.manual_seed(seed * 1000 + j)
            # fresh prefill per (seed, layer): clean and perturbed share
            # exactly one cache state (no stale-base artifacts)
            with torch.inference_mode():
                base = model(ids1, use_cache=True).past_key_values
            nll0 = nll_of(copy.deepcopy(base))
            pkv = copy.deepcopy(base)
            layer = pkv.layers[j]
            k = layer.keys
            if k.dim() == 4:
                kk = k.permute(0, 2, 1, 3).float()
            else:
                nh = model.config.num_key_value_heads
                kk = k.view(*k.shape[:2], nh, -1).float()
            rms = kk.std().item()
            kn = kk + EPS * rms * torch.randn_like(kk)
            if k.dim() == 4:
                layer.keys.copy_(kn.to(k.dtype).permute(0, 2, 1, 3))
            else:
                layer.keys.copy_(kn.to(k.dtype).reshape(k.shape))
            nll = nll_of(pkv)
            gains[j].append(math.exp(min(nll - nll0, 8)))
            del pkv
        print(f"ROW seed {seed} done", flush=True)
    import statistics as st
    rows = []
    for j in range(n_layers):
        v = gains[j]
        rows.append({"layer": j, "gain_mean": round(st.mean(v), 3),
                     "gain_sd": round(st.pstdev(v), 3)})
        print("G", j, round(st.mean(v), 3), round(st.pstdev(v), 3),
              flush=True)
    with open(a.out, "w") as f:
        json.dump({"eps": EPS, "seeds": SEEDS, "clean_nll": nll0,
                   "gains": rows}, f)
    top = sorted(rows, key=lambda r: -r["gain_mean"])[:5]
    print("TOP5", json.dumps(top), flush=True)


if __name__ == "__main__":
    main()
