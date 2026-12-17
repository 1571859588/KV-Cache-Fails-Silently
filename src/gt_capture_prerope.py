"""Capture PRE-RoPE layer-0 K per-channel std (the AC scale the quantizer's
grid arithmetic sees on the un-rotated bias lattice).

R3-review experiment: the cached K in DynamicCache is post-RoPE; a constant
DC rotated by position-dependent angles becomes oscillation at high-frequency
dims, contaminating k_std. opt-1.3b (no RoPE) shows s_w/k_std correlation
+0.866 while every RoPE model is negative -- suggesting the v3.2 E3
"anti-correlation" is partly a RoPE artifact. This hook captures the first
apply_rotary_pos_emb call (layer 0) and stashes the pre-rotation K.
"""
import argparse, json
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    import transformers.models.qwen2.modeling_qwen2 as q2m
    orig = q2m.apply_rotary_pos_emb
    captured = {}

    def patched(*args, **kw):
        k = args[1] if len(args) > 1 else kw.get("k")
        if k is not None and "k_pre" not in captured:
            captured["k_pre"] = k.detach()[0].float().cpu()
        return orig(*args, **kw)

    q2m.apply_rotary_pos_emb = patched
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[:1024].unsqueeze(0).cuda()
    with torch.inference_mode():
        model(ids1, use_cache=True)
    q2m.apply_rotary_pos_emb = orig

    k0 = captured["k_pre"]  # (H_kv, T, D)
    T = k0.shape[1]
    kc = k0.transpose(1, 2).reshape(-1, T)  # (n_ch, T)
    np.savez_compressed(a.out,
                        k_std=kc.std(-1).numpy(), k_mean=kc.mean(-1).numpy(),
                        n_tokens=int(T))
    print(f"CAPTURED pre-RoPE k stats for {a.name} -> {a.out} "
          f"(n_ch={kc.shape[0]}, T={T})", flush=True)


if __name__ == "__main__":
    main()
