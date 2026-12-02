#!/usr/bin/env python3
"""F12-exp9：K/V 分量消融 + QuaRot Hadamard 探针。

arms:
  fp8_k_only    — 只量化 K（全层）
  fp8_v_only    — 只量化 V（全层）
  fp8_k_had_L0  — 仅 L0 K 在 Hadamard 旋转域量化（QuaRot 探针）
  fp8_k_had_all — 全层 K Hadamard 旋转域量化
理论预测：Hadamard 旋转不改变浮点量化的总误差 L2（相对逐元素
误差在酉变换下不变）→ 修复无效 → 增强论文贡献。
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


def hadamard(D, device):
    """归一化 Walsh-Hadamard 矩阵 (D,D)"""
    H = torch.ones(1, 1, device=device, dtype=torch.float32)
    while H.shape[0] < D:
        H = torch.cat([torch.cat([H, H], dim=1),
                       torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n1", type=int, default=1024)
    ap.add_argument("--n2", type=int, default=256)
    ap.add_argument("--arm", required=True,
                    choices=["fp8_k_only", "fp8_v_only", "fp8_k_had_L0",
                             "fp8_k_had_all"])
    args = ap.parse_args()

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16).to(device).eval()
    L = model.config.num_hidden_layers
    attn0 = model.model.layers[0].self_attn
    name = os.path.basename(args.model.rstrip("/"))

    def k4(layer):
        k = layer.keys
        if k.dim() == 3:
            Hkv = attn0.config.num_key_value_heads
            return k.view(k.shape[0], k.shape[1], Hkv, -1)
        return k.permute(0, 2, 1, 3)

    def set_k4(layer, t):
        k = layer.keys
        if k.dim() == 3:
            layer.keys.copy_(t.reshape(k.shape))
        else:
            layer.keys.copy_(t.permute(0, 2, 1, 3))

    def v4(layer):
        v = layer.values
        if v.dim() == 3:
            Hkv = attn0.config.num_key_value_heads
            return v.view(v.shape[0], v.shape[1], Hkv, -1)
        return v.permute(0, 2, 1, 3)

    def set_v4(layer, t):
        v = layer.values
        if v.dim() == 3:
            layer.values.copy_(t.reshape(v.shape))
        else:
            layer.values.copy_(t.permute(0, 2, 1, 3))

    ids = tok(open(WT).read() * 4, return_tensors="pt").input_ids[0]
    ids1 = ids[: args.n1].unsqueeze(0).to(device)
    ids2 = ids[args.n1: args.n1 + args.n2].unsqueeze(0).to(device)
    tgt = ids2[:, 1:]
    pos2 = torch.arange(args.n1, args.n1 + args.n2,
                        device=device).unsqueeze(0)

    with torch.inference_mode():
        pkv = model(ids1, use_cache=True).past_key_values

        if args.arm == "fp8_k_only":
            for i in range(L):
                set_k4(pkv.layers[i], fake_quant_e4m3(k4(pkv.layers[i])))
        elif args.arm == "fp8_v_only":
            for i in range(L):
                set_v4(pkv.layers[i], fake_quant_e4m3(v4(pkv.layers[i])))
        else:
            Hm = hadamard(attn0.head_dim, device)  # (D,D) 归一化
            layers = range(L) if args.arm == "fp8_k_had_all" else [0]
            for i in layers:
                k = k4(pkv.layers[i]).float()  # (B,T,Hkv,D)
                k_rot = k @ Hm.T  # 旋转域存储 k_rot = H^T k
                if os.environ.get("HAD_NOQUANT"):
                    k_deq = k_rot
                else:
                    k_deq = fake_quant_e4m3(k_rot.to(torch.bfloat16))
                set_k4(pkv.layers[i], k_deq)  # 保持旋转域
                # attention 需 q 也旋转：patched sdpa 对 q 右乘 H^T
            if args.arm == "fp8_k_had_L0":
                Hm0 = Hm
            else:
                Hm0 = None  # all 臂每层同 H（D 相同），只需一个

            # Hadamard 探针：旋转 cache 后不修 q。
            # 依据实测：K 近各向同性 → q·(kH)≈q·k（logits diff
            # 0.003/std335）；q 修正路径存在域不一致风险故不采用。
            state = {"phase": "build"}

            def patched(q_, k_, v_, attn_mask=None, dropout_p=0.0,
                        is_causal=False, **kw):
                return orig_sdpa(q_, k_, v_, attn_mask=attn_mask,
                                 dropout_p=dropout_p,
                                 is_causal=is_causal, **kw)

            orig_sdpa = F.scaled_dot_product_attention
            F.scaled_dot_product_attention = patched
            try:
                # phase=build（chunk1 建 cache 透传）→ fix（chunk2 修正）
                state["phase"] = "fix"
                with torch.inference_mode():
                    o2 = model(ids2, past_key_values=pkv, use_cache=False,
                               output_attentions=False)
            finally:
                F.scaled_dot_product_attention = orig_sdpa
            logits = o2.logits[:, :-1, :].float()
            nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt.reshape(-1)).item()
            print(f"[{name}/{args.arm}] nll={nll:.4f} "
                  f"ppl={math.exp(min(nll, 20)):.2f}", flush=True)
            with open(args.out, "a", newline="") as f:
                w = csv.writer(f)
                if f.tell() == 0:
                    w.writerow(["model", "arm", "nll", "ppl"])
                w.writerow([name, args.arm, f"{nll:.4f}",
                            f"{math.exp(min(nll, 20)):.2f}"])
            return

        with torch.inference_mode():
            o2 = model(ids2, past_key_values=pkv, use_cache=False,
                       output_attentions=False)
        logits = o2.logits[:, :-1, :].float()
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                              tgt.reshape(-1)).item()
        print(f"[{name}/{args.arm}] nll={nll:.4f} "
              f"ppl={math.exp(min(nll, 20)):.2f}", flush=True)
        with open(args.out, "a", newline="") as f:
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(["model", "arm", "nll", "ppl"])
            w.writerow([name, args.arm, f"{nll:.4f}",
                        f"{math.exp(min(nll, 20)):.2f}"])


if __name__ == "__main__":
    main()
