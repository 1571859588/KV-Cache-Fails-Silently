"""Three-level rollout decomposition (review response B).

Same 1024-token prefill and 256-token continuation; quantization is the
storage-only e4m3 in-place cast on all cached K and V. Levels:

  L1 static    : quantize the prefill cache once; feed the whole continuation
                 in one forward (fresh keys of the continuation stay fp)
                 -> continuation NLL.          [= the standard probe]
  L2 incr-TF   : same, but feed continuation tokens one at a time and
                 quantize each appended K/V -> continuation NLL under an
                 accumulating quantized cache on a fixed token trajectory.
  L3 free-gen  : greedy generation under the same incremental quantization;
                 report token agreement with the unquantized greedy rollout
                 (same prompt, deterministic) and first-divergence position.

Separates error accumulated on a fixed trajectory (L1 vs L2) from divergence
caused by the model choosing different tokens (L2 vs L3).
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256


def q(t):
    return t.to(torch.float8_e4m3fn).to(t.dtype)


def quantize_cache(pkv):
    for layer in pkv.layers:
        for t in (layer.keys, layer.values):
            if t is not None:
                t.copy_(q(t))


def quantize_last(pkv):
    for layer in pkv.layers:
        for t in (layer.keys, layer.values):
            if t is not None:
                t[:, :, -1:] = q(t[:, :, -1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[a.offset:a.offset + N1].unsqueeze(0).cuda()
    ids2 = ids[a.offset + N1:a.offset + N1 + N2].unsqueeze(0).cuda()
    name = a.model.rstrip("/").split("/")[-1]

    with torch.inference_mode():
        # L1 static
        pkv = model(ids1, use_cache=True).past_key_values
        quantize_cache(pkv)
        o = model(ids2, past_key_values=pkv, use_cache=False)
        lg = o.logits[:, :-1, :].float()
        l1 = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                             ids2[:, 1:].reshape(-1)).item()

        # L2 incremental teacher forcing (same 255 terms as L1)
        pkv = model(ids1, use_cache=True).past_key_values
        quantize_cache(pkv)
        nll_sum, seen = 0.0, 0
        for t in range(1, N2):
            out = model(ids2[:, t - 1:t], past_key_values=pkv,
                        use_cache=True)
            quantize_last(pkv.past_key_values if hasattr(pkv, "past_key_values")
                          else pkv)
            logits = out.logits[:, -1, :].float()
            nll_sum += F.cross_entropy(logits, ids2[:, t]).item()
            seen += 1
        l2 = nll_sum / seen

        # L3 free generation (quantized) + BF16 reference
        def free_gen(quant):
            pkv = model(ids1, use_cache=True).past_key_values
            if quant:
                quantize_cache(pkv)
            gen = []
            for _ in range(N2 - 1):
                logits = model(ids2[:, :1] if not gen else
                               torch.tensor([[gen[-1]]], device="cuda"),
                               past_key_values=pkv, use_cache=True).logits[:, -1, :]
                if quant:
                    quantize_last(pkv.past_key_values if hasattr(pkv, "past_key_values")
                                  else pkv)
                nxt = int(logits.argmax(-1))
                gen.append(nxt)
            return gen

        gen_q = free_gen(True)
        gen_b = free_gen(False)
        agree = sum(1 for x, y in zip(gen_q, gen_b) if x == y)
        first_div = next((i for i, (x, y) in enumerate(zip(gen_q, gen_b))
                          if x != y), len(gen_q))

    row = {"model": name, "offset": a.offset, "L1_static_nll": round(l1, 4),
           "L2_incrTF_nll": round(l2, 4), "L2_minus_L1": round(l2 - l1, 4),
           "L3_agreement": round(agree / len(gen_q), 4),
           "L3_first_divergence": first_div}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
