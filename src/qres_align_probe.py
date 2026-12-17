"""Cheap query-vs-quantization-residual alignment diagnostic.

For layer 0 we capture q and k after the model's own RoPE via the
attention module's eager path. We compare the distribution of logit
perturbations delta_j = <q_t, tilde r_j>/sqrt(d) for:
  original : trained layer-0 bias;
  synth    : same per-channel |bias|, random signs (keeps |mu|/eta).
The statistic is the variance of delta over query/token pairs, which
is zero if the de-meaned residual is orthogonal to trained queries.
"""
import argparse, json, math
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = None


def qe(x):
    return x.to(torch.float8_e4m3fn).to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", default="wikitext_long.txt")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).cuda().eval()
    attn = model.model.layers[0].self_attn
    cfg = model.config
    H = cfg.num_attention_heads
    KV = cfg.num_key_value_heads
    D = cfg.hidden_size // H

    captured = {}

    def hook(_m, args, kwargs):
        # Newer transformers pass attention inputs via kwargs.
        h = kwargs.get("hidden_states", args[0] if args else None)
        pos = kwargs.get("position_embeddings",
                         args[1] if len(args) > 1 else None)
        if h is None:
            return None
        q = attn.q_proj(h).view(h.shape[0], h.shape[1], H, D).transpose(1, 2)
        k = attn.k_proj(h).view(h.shape[0], h.shape[1], KV, D).transpose(1, 2)
        cos, sin = pos if isinstance(pos, tuple) else (None, None)
        if cos is not None and sin is not None:
            from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        captured["q"] = q.detach()
        captured["k"] = k.detach()
        return None

    handle = attn.register_forward_pre_hook(hook, with_kwargs=True)

    def run(tag):
        captured.clear()
        ids = tok(open(a.text).read() * 4, return_tensors="pt").input_ids[0]
        with torch.inference_mode():
            model(ids[:a.tokens].unsqueeze(0).cuda(), use_cache=False)
        q = captured["q"].float()
        k = captured["k"].float().repeat_interleave(H // KV, dim=1)
        kq = qe(k)
        r = kq - k
        rt = r - r.mean(dim=2, keepdim=True)
        # sample at most 32 queries x 512 keys per head to keep cost small
        q = q[:, :, ::max(1, q.size(2)//32), :]
        rt = rt[:, :, :min(512, rt.size(2)), :]
        delta = torch.einsum("bhtd,bhsd->bhts", q, rt) / math.sqrt(D)
        row = {"model": a.model.rstrip("/").split("/")[-1], "arm": tag,
               "delta_std": round(delta.std().item(), 6),
               "delta_absmean": round(delta.abs().mean().item(), 6),
               "r_norm": round(r.norm().item(), 4)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")

    run("original")
    bias = attn.k_proj.bias
    if bias is not None:
        torch.manual_seed(a.seed)
        with torch.no_grad():
            sign = torch.sign(torch.randn_like(bias.float()))
            sign[sign == 0] = 1
            attn.k_proj.bias.copy_((bias.float() * sign).to(bias.dtype))
        run("synth_sign")
    handle.remove()


if __name__ == "__main__":
    main()
