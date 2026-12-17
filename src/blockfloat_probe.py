"""P1.5: software MXFP8 / NVFP4 block-float probe on L0 cache keys.
R6 predicts block-float (shared exponent per block) inherits the
magnitude-proportional step and is therefore vulnerable under DC
dominance, unlike INT8. We quantize a 32-element block with a shared
E8M0 exponent and per-block e4m3 mantissas (MXFP8-like), plus an
NVFP4-like variant with per-block FP8 scale and 4-bit e2m1 mantissa.
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def quant_mxfp8(t, block=32):
    """Shared E8M0 exponent per block, e4m3 mantissa — MXFP8-style."""
    t = t.float()
    shape = t.shape
    flat = t.reshape(-1, block)
    amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    # E8M0: exponent = floor(log2(amax)), scale = 2^exp
    exp = torch.floor(torch.log2(amax))
    scale = torch.exp2(exp)
    q = torch.clamp(flat / scale, -448, 448).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(shape)


def quant_nvfp4(t, block=16):
    """Per-block FP8 scale, 4-bit e2m1-like mantissa (software)."""
    t = t.float()
    shape = t.shape
    flat = t.reshape(-1, block)
    amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / 6.0  # e2m1 max normal = 6
    q = torch.clamp(torch.round((flat / scale) * 4) / 4, -6, 6)
    return (q * scale).reshape(shape)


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
    arms = [("bf16", None), ("fp8_e4m3", "fp8"),
            ("mxfp8", "mxfp8"), ("nvfp4", "nvfp4"),
            ("int8_sym", "int8")]
    with torch.inference_mode():
        for name, cfg in arms:
            pkv = model(ids1, use_cache=True).past_key_values
            for layer in pkv.layers:
                for t in (layer.keys, layer.values):
                    if cfg == "fp8":
                        t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
                    elif cfg == "mxfp8":
                        t.copy_(quant_mxfp8(t).to(t.dtype))
                    elif cfg == "nvfp4":
                        t.copy_(quant_nvfp4(t).to(t.dtype))
                    elif cfg == "int8":
                        amax = t.abs().max().clamp(min=1e-6)
                        t.copy_(torch.clamp(torch.round(t.float() / (amax/127)),
                                            -127, 127).to(t.dtype) * (amax/127))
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
