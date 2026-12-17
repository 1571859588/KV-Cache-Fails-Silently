"""Bias-folding repair: can layer-0 attention relearn its function
with the k_proj DC bias *removed*?

Two arms on the same layer-0-only budget:
  zero_bias : k_proj.bias fixed to 0 (frozen); q/k/v/o weights tunable
  keep_bias : bias kept (control for the effect of fine-tuning itself)

Layer-0 full-parameter fine-tuning on a wikitext training region
disjoint from the probe region; probe PPL (chunked teacher forcing)
is evaluated in BF16 and full-FP8 at several checkpoints.

Question: if the zero-bias arm recovers BF16 PPL close to the
untouched model AND loses the FP8 cliff, the DC offset is a
learnable-away training artifact -> a repair recipe
(bias-free fine-tuning of layer 0) rather than an architectural
necessity.
"""
import argparse, json, math, os
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
N1, N2 = 1024, 256
TRAIN_OFFSET = 6000          # keep training text away from probe tokens


def fake_quant(t):
    return t.to(torch.float8_e4m3fn).to(t.dtype)


def probe(model, ids, kv="bf16"):
    ids1 = ids[:N1].unsqueeze(0).cuda()
    ids2 = ids[N1:N1 + N2].unsqueeze(0).cuda()
    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values
        if kv == "fp8":
            for layer in pkv.layers:
                for t in (layer.keys, layer.values):
                    t.copy_(fake_quant(t))
        o2 = model(ids2, past_key_values=pkv, use_cache=False)
    lg = o2.logits[:, :-1, :].float()
    nll = F.cross_entropy(lg.reshape(-1, lg.size(-1)),
                          ids2[:, 1:].reshape(-1)).item()
    return nll, math.exp(min(nll, 20))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True,
                    choices=["zero_bias", "keep_bias"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    text = open(WT).read()
    ids_all = tok(text, return_tensors="pt").input_ids[0]
    probe_ids = ids_all[: N1 + N2]

    attn0 = model.model.layers[0].self_attn
    old_bias_norm = (attn0.k_proj.bias.norm().item()
                     if attn0.k_proj.bias is not None else 0.0)

    for p in model.parameters():
        p.requires_grad_(False)
    trainable = []
    for n, p in attn0.named_parameters():
        if n.startswith("k_proj.bias"):
            if a.arm == "zero_bias":
                p.data.zero_()          # fold the DC away, keep frozen
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
                trainable.append(p)
            continue
        if "rotary" in n or "rotary_emb" in n:
            continue
        p.requires_grad_(True)
        trainable.append(p)
    n_tr = sum(p.numel() for p in trainable)
    print(f"[{a.arm}] trainable={n_tr/1e6:.1f}M old_bias_norm={old_bias_norm:.1f}",
          flush=True)

    # memory: recompute activations in backward; inputs must require grad
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    opt = torch.optim.AdamW(trainable, lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    start = TRAIN_OFFSET
    seq = a.seq
    n_chunks = (ids_all.numel() - start) // seq

    def batch(i):
        j = start + (i * a.bs) % max(n_chunks - a.bs, 1) * seq
        return torch.stack([ids_all[j + b * seq: j + (b + 1) * seq]
                            for b in range(a.bs)]).cuda()

    def log(step, extra=None):
        nll_b, ppl_b = probe(model, probe_ids, "bf16")
        nll_f, ppl_f = probe(model, probe_ids, "fp8")
        row = {"arm": a.arm, "step": step, "nll_bf16": round(nll_b, 4),
               "ppl_bf16": round(ppl_b, 3), "nll_fp8": round(nll_f, 4),
               "ppl_fp8": round(ppl_f, 3),
               "gap_nll": round(nll_f - nll_b, 4),
               "bias_norm": round(attn0.k_proj.bias.norm().item(), 2)}
        if extra:
            row.update(extra)
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    log(0, {"phase": "pre"})
    model.train()
    for step in range(1, a.steps + 1):
        x = batch(step)
        out = model(x, labels=x)
        loss = out.loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 10 == 0:
            print(f"[{a.arm}] step {step} loss {loss.item():.4f}", flush=True)
        if step % a.eval_every == 0:
            model.eval()
            log(step, {"phase": "train"})
            model.train()
    model.eval()
    log(a.steps, {"phase": "final"})


if __name__ == "__main__":
    main()
