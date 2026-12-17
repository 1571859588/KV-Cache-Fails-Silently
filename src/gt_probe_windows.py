"""Window/protocol sensitivity probe for GT gaps (review D2/D3 fix).

Same protocol as gt_probe_generic.py (chunk-1 prefill, all-layer e4m3
in-place cache fake-quant, chunk-2 continuation NLL) but with configurable
window offset and prefill length, to quantify single-measurement gap noise.
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def quantize_cache(pkv):
    n = 0
    if hasattr(pkv, "layers"):
        for layer in pkv.layers:
            for t in (layer.keys, layer.values):
                if t is not None:
                    t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
                    n += 1
        return n
    if isinstance(pkv, (tuple, list)):
        for item in pkv:
            if isinstance(item, (tuple, list)):
                for t in item[:2]:
                    if torch.is_tensor(t):
                        t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
                        n += 1
        return n
    raise RuntimeError(f"unknown cache type: {type(pkv)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv", choices=["bf16", "fp8"], default="bf16")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--n1", type=int, default=1024)
    ap.add_argument("--n2", type=int, default=256)
    ap.add_argument("--capture", action="store_true",
                    help="bf16 arm: save per-channel L0 K mean/std to --cap_out")
    ap.add_argument("--cap_out", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    o = a.offset
    ids1 = ids[o:o + a.n1].unsqueeze(0).cuda()
    ids2 = ids[o + a.n1:o + a.n1 + a.n2].unsqueeze(0).cuda()
    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values
        if a.capture and a.kv == "bf16" and a.cap_out:
            import numpy as np
            k0 = pkv.layers[0].keys[0].float()   # (H_kv, T, D)
            T = k0.shape[1]
            kc = k0.transpose(1, 2).reshape(-1, T)  # (H_kv*D, T) per channel
            np.savez_compressed(a.cap_out, k_mean=kc.mean(-1).cpu().numpy(),
                                k_std=kc.std(-1).cpu().numpy(), n_tokens=int(T))
            print(f"CAPTURED k stats -> {a.cap_out}", flush=True)
        nq = quantize_cache(pkv) if a.kv == "fp8" else 0
        o2 = model(ids2, past_key_values=pkv, use_cache=False)
    lg = o2.logits[:, :-1, :].float()
    nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                          ids2[:, 1:].reshape(-1)).item()
    row = {"model": a.model.rstrip("/").split("/")[-1], "kv": a.kv,
           "offset": o, "n1": a.n1, "n2": a.n2,
           "nll": round(nll, 4), "n_quantized_tensors": nq}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
