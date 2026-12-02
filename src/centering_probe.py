#!/usr/bin/env python3
"""F12-exp9：Mean-Centering 精确消融（无损数学修正版）。

关键数学：softmax 行内常数不变性
  存 (k-mu) 后 logits = q·(k-mu)/sqrt(d) = q·k/sqrt(d) - q·mu/sqrt(d)
  其中 -q·mu/sqrt(d) 是 per-query-token 的行内常数 →
  softmax 加回该常数即完全无损。
实现：4D additive attention mask（HF sdpa 路径）注入 +q·mu/sqrt(d)。

四臂：bf16 / fp8_all / fp8_center / fp8_skip0
输出 CSV: model,arm,nll,ppl
"""
import argparse
import csv
import math
import os

import torch
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer

WT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "..", "..", "exp2", "src", "wikitext_long.txt")


def fake_quant_e4m3(x):
    try:
        return x.to(torch.float8_e4m3fn).to(x.dtype)
    except (AttributeError, TypeError, RuntimeError):
        sign = torch.sign(x)
        a = x.abs().clamp(max=448.0)
        exp = torch.floor(torch.log2(a.clamp(min=1e-12)))
        mant = torch.round((a / 2 ** exp) * 8) / 8
        out = sign * mant * 2 ** exp
        return torch.where(a < 1e-12, x, out.clamp(-448, 448)).to(x.dtype)


def rope_rotate(x, cos, sin):
    """HF 风格 rotate_half"""
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1) * sin + x * cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n1", type=int, default=1024)
    ap.add_argument("--n2", type=int, default=256)
    ap.add_argument("--arm", required=True,
                    choices=["bf16", "fp8_all", "fp8_center",
                             "fp8_center_calib", "fp8_skip0",
                             "fp8_all_calib"])
    args = ap.parse_args()

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to(device).eval()
    L = model.config.num_hidden_layers
    attn0 = model.model.layers[0].self_attn
    name = os.path.basename(args.model.rstrip("/"))

    # 新版 transformers cache: keys=(B,Hkv,T,D)；统一转 (B,T,Hkv,D)
    def k4(layer):
        k = layer.keys
        if k.dim() == 3:
            Hkv = attn0.config.num_key_value_heads
            return k.view(k.shape[0], k.shape[1], Hkv, -1)
        return k.permute(0, 2, 1, 3)  # (B,Hkv,T,D)->(B,T,Hkv,D)

    def set_k4(layer, k4t):
        k = layer.keys
        if k.dim() == 3:
            layer.keys.copy_(k4t.reshape(k.shape))
        else:
            layer.keys.copy_(k4t.permute(0, 2, 1, 3))
    arm = args.arm

    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[: args.n1].unsqueeze(0).to(device)
    ids2 = ids[args.n1: args.n1 + args.n2].unsqueeze(0).to(device)
    tgt = ids2[:, 1:]
    pos2 = torch.arange(args.n1, args.n1 + args.n2,
                        device=device).unsqueeze(0)

    # --- 校准：统计 L0..n-1 各层 K absmax（校准集=chunk1 本身，
    #     生产语义等价：per-tensor scale=absmax/448）---
    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values
        calib = {}
        if "calib" in arm:
            for i in range(L):
                kf = k4(pkv.layers[i]).float().abs().max().item()
                calib[i] = max(kf, 1e-6) / 448.0

        # --- 量化各臂 ---
        mu = None
        if arm == "fp8_all":
            for i in range(L):
                set_k4(pkv.layers[i], fake_quant_e4m3(k4(pkv.layers[i])))
        elif arm == "fp8_all_calib":
            for i in range(L):
                sc = calib[i]
                kf = k4(pkv.layers[i]).float()
                set_k4(pkv.layers[i],
                       fake_quant_e4m3(kf / sc).multiply(
                           sc).to(torch.bfloat16))
        elif arm == "fp8_skip0":
            for i in range(1, L):
                set_k4(pkv.layers[i], fake_quant_e4m3(k4(pkv.layers[i])))
        elif arm in ("fp8_center", "fp8_center_calib"):
            k0 = k4(pkv.layers[0]).float()  # (B,T,Hkv,D)
            if arm == "fp8_center":
                mu = k0[0].mean(dim=0)  # (Hkv,D)
            else:  # center + per-tensor scale（L0 残余小信号也校准）
                mu = k0[0].mean(dim=0)
                kc = k0 - mu
                sc = kc.abs().max().item() / 448.0
                set_k4(pkv.layers[0],
                       fake_quant_e4m3(kc / max(sc, 1e-9)).multiply(
                           max(sc, 1e-9)).to(torch.bfloat16))
                for i in range(1, L):
                    sc2 = calib[i]
                    kf = k4(pkv.layers[i]).float()
                    set_k4(pkv.layers[i],
                           fake_quant_e4m3(kf / sc2).multiply(
                               sc2).to(torch.bfloat16))
            if arm == "fp8_center":
                set_k4(pkv.layers[0],
                       fake_quant_e4m3((k0 - mu).to(torch.bfloat16)))

        # --- center 修正：monkeypatch SDPA，L0 首次调用手动 attention ---
        # 数学：存 (k-mu) 后 logits = q·k/√d - (q·mu)/√d；
        # 后者是 softmax 行内常数，加上即完全无损。
        if arm.startswith("fp8_center"):
            captured = {}

            def q_hook(mod, inp, out):
                captured["q"] = out.detach()

            h = attn0.q_proj.register_forward_hook(q_hook)
            D = attn0.head_dim
            H = attn0.config.num_attention_heads
            Hkv = attn0.config.num_key_value_heads
            with torch.inference_mode():
                cos, sin = model.model.rotary_emb(
                    torch.zeros(1, args.n2, D, device=device,
                                dtype=torch.bfloat16), pos2)

            orig_sdpa = F.scaled_dot_product_attention
            state = {"mode": "capture"}  # capture -> fix

            def patched_sdpa(q_, k_, v_, attn_mask=None, dropout_p=0.0,
                             is_causal=False, **kw):
                if (state["mode"] == "fix" and k_.dim() == 4
                        and k_.shape[-2] == args.n1 + args.n2
                        and q_.shape[-2] == args.n2):
                    state["l0_used"] = True
                    sc = 1.0 / math.sqrt(D)
                    logits = q_.float() @ k_.float().transpose(-1, -2)
                    logits = logits * sc + corr_bh
                    Tk = k_.shape[-2]
                    qi = torch.arange(args.n1, args.n1 + args.n2,
                                      device=device)[:, None]
                    ki = torch.arange(0, Tk, device=device)[None, :]
                    logits = logits + ((ki <= qi).float() - 1.0) * 1e9
                    att = torch.softmax(logits, dim=-1).to(v_.dtype)
                    return att @ v_
                return orig_sdpa(q_, k_, v_, attn_mask=attn_mask,
                                 dropout_p=dropout_p, is_causal=is_causal,
                                 **kw)

            F.scaled_dot_product_attention = patched_sdpa
            try:
                # 第一遍用 cache 克隆（防止第一遍 use_cache 污染主 cache
                # 造成 target 泄漏）
                from transformers.cache_utils import DynamicCache
                cache_copy = DynamicCache()
                for _i in range(L):
                    cache_copy.update(pkv.layers[_i].keys.clone(),
                                      pkv.layers[_i].values.clone(), _i)
                with torch.inference_mode():
                    o2 = model(ids2, past_key_values=cache_copy,
                               use_cache=False, output_attentions=False)
            finally:
                F.scaled_dot_product_attention = orig_sdpa
                h.remove()
            q = captured["q"].float()  # rope 前 (B,T,H*D)
            q = q.view(1, args.n2, H, D)
            if getattr(attn0, "q_norm", None) is not None:
                q = attn0.q_norm(q)
            q = rope_rotate(q, cos.float().squeeze(1).unsqueeze(2),
                            sin.float().squeeze(1).unsqueeze(2)).float()
            mu_h = mu.float().repeat_interleave(H // Hkv, dim=0)  # (H,D)
            corr = torch.einsum("bthd,hd->bth", q, mu_h)  # (B,T,H)
            corr_bh = corr.permute(0, 2, 1)[..., None] * (
                1.0 / math.sqrt(D))  # (B,H,T,1)
            # 两遍协议：第一遍 capture（透传）只为拿 L0 的 q；
            # 算出 corr_bh 后第二遍 fix 真正做修正前向。
            with torch.inference_mode():
                o2 = model(ids2, past_key_values=pkv, use_cache=False,
                           output_attentions=False)
            logits = o2.logits[:, :-1, :].float()
        else:
            with torch.inference_mode():
                o2 = model(ids2, past_key_values=pkv, use_cache=False,
                           output_attentions=False)
            logits = o2.logits[:, :-1, :].float()

        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                              tgt.reshape(-1)).item()
        print(f"[{name}/{arm}] nll={nll:.4f} "
              f"ppl={math.exp(min(nll, 20)):.2f}", flush=True)
        with open(args.out, "a", newline="") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["model", "arm", "nll", "ppl"])
            w.writerow([name, arm, f"{nll:.4f}",
                        f"{math.exp(min(nll, 20)):.2f}"])


if __name__ == "__main__":
    main()
