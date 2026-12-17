"""Matched pre-RoPE vs post-RoPE K quantization probe (review response A).

Same protocol as the unified probe (1024-token prefill, 256-token
continuation NLL), K-only arms so the comparison isolates the key question:

  bf16          reference
  post-rope     quantize the cached (post-RoPE) layer-K to e4m3 in place
                (= the storage path production engines use)
  pre-rope      quantize K BEFORE apply_rotary_pos_emb via a hook, so the
                stored/used keys are RoPE(quantize(K)) instead of
                quantize(RoPE(K))  (the KVQuant design choice)

V is untouched in both quantized arms.
"""
import argparse, json, math
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256


def q(t):
    return t.to(torch.float8_e4m3fn).to(t.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", choices=["bf16", "post", "pre"], required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import transformers.models.qwen2.modeling_qwen2 as q2m
    rope_modules = [q2m]
    try:
        import transformers.models.llama.modeling_llama as lm
        rope_modules.append(lm)
    except ImportError:
        pass
    hook_state = {"on": False}
    origs = {}

    def make_hooked(orig):
        def hooked(*args, **kw):
            k = args[1] if len(args) > 1 else kw.get("k")
            if hook_state["on"] and k is not None:
                k.copy_(q(k))
            return orig(*args, **kw)
        return hooked

    for mod in rope_modules:
        if hasattr(mod, "apply_rotary_pos_emb"):
            origs[mod] = mod.apply_rotary_pos_emb
            mod.apply_rotary_pos_emb = make_hooked(origs[mod])

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[a.offset:a.offset + N1].unsqueeze(0).cuda()
    ids2 = ids[a.offset + N1:a.offset + N1 + N2].unsqueeze(0).cuda()

    with torch.inference_mode():
        if a.arm == "pre":
            hook_state["on"] = True
        pkv = model(ids1, use_cache=True).past_key_values
        hook_state["on"] = False
        if a.arm == "post":
            for layer in pkv.layers:
                layer.keys.copy_(q(layer.keys))
        o2 = model(ids2, past_key_values=pkv, use_cache=False)
    for mod, orig in origs.items():
        mod.apply_rotary_pos_emb = orig

    lg = o2.logits[:, :-1, :].float()
    nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                          ids2[:, 1:].reshape(-1)).item()
    row = {"model": a.model.rstrip("/").split("/")[-1], "arm": a.arm,
           "offset": a.offset, "nll": round(nll, 4),
           "ppl": round(math.exp(min(nll, 20)), 3)}
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
