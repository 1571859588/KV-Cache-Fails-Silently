#!/usr/bin/env python3
"""F12-exp9：k_proj bias / DC-AC / SQNR 机理统计（审稿 P0-3）。

回应"偏置吞噬尾数精度"假说：
  Qwen2/2.5 系列在 k_proj 带大 bias，L0 Key 均值由 bias 经 RoPE
  旋转贡献；巨大 DC offset 叠加小信号 → FP8 3-bit 尾数被吃光 →
  SNR 崩塌（即使 max|K| < 448 无 clamp）。
统计每个模型每层：
  1. k_proj 是否有 bias 及其 L2 范数
  2. 校准前向收集 rope 后 K：||mu_K||/sigma_K（DC/AC ratio）
  3. e4m3 fake-quant 的 per-layer SQNR（信号/量化噪声功率比）
输出 CSV: model,layer,kproj_bias_norm,dc_ac_ratio,sqnr_db,k_mean_norm,k_std_mean
"""
import argparse
import csv
import math
import os

import torch
import torch.nn.functional as F


def fake_quant_e4m3(x):
    """per-element e4m3 模拟（fp8 数值域）"""
    try:
        return x.to(torch.float8_e4m3fn).to(x.dtype)
    except (AttributeError, TypeError, RuntimeError):
        # 手动模拟：448 上限 + 3bit 尾数逐级舍入
        sign = torch.sign(x)
        a = x.abs().clamp(max=448.0)
        exp = torch.floor(torch.log2(a.clamp(min=1e-12)))
        mant = (a / 2 ** exp) * 8
        mant = torch.round(mant) / 8
        out = sign * mant * 2 ** exp
        return torch.where(a < 1e-12, x, out.clamp(-448, 448)).to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-tok", type=int, default=512)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16).to(device).eval()

    n_layers = model.config.num_hidden_layers
    wt = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "..", "..", "exp2", "src", "wikitext_long.txt")
    ids = tok(open(wt).read()[: args.n_tok * 6],
              return_tensors="pt").input_ids[:, : args.n_tok].to(device)

    # hook 抓 rope 后 K（cache 写入点：past_key_values 构建处）
    captured = {}

    def make_hook(idx):
        def hook(module, inp, out):
            # self_attn forward 输出不含 K；改抓 k_proj 输出不行（要 rope 后）
            captured[idx] = inp  # fallback
        return hook

    # 更可靠：直接用 output_attentions=False + output_hidden_states=False，
    # 通过 forward hook 抓 self_attn 内部。transformers 没有直接接口，
    # 改用 monkeypatch rope 后的 K：抓 q_proj 输入不行。
    # 最实用：重跑 forward，用 Attention 接口的 k 状态——不同版本不同。
    # 通用方案：hook 到 model.model.layers[i].self_attn.k_proj，
    #   再手动复算 RoPE？太复杂。改为 hook capture_output 在 k_proj 上，
    #   然后在前向中直接访问每层的 past_key_value。
    # 简化方案：像 sink_probe 一样先建 cache 再从 past_key_values 读 K。

    mname = os.path.basename(args.model.rstrip("/"))
    with torch.inference_mode():
        # 第一步：k_proj bias 统计（纯权重，无需前向）
        bias_norms = {}
        for i, layer in enumerate(model.model.layers):
            kp = layer.self_attn.k_proj
            if getattr(kp, "bias", None) is not None:
                bias_norms[i] = kp.bias.float().norm().item()
            else:
                bias_norms[i] = -1.0  # 无 bias 标记

        # 第二步：前向建 cache，读 rope 后 K
        out = model(ids, use_cache=True)
        pkv = out.past_key_values

        rows = []
        for i in range(n_layers):
            k = pkv.layers[i].keys[0].float()  # [T, Hkv, D] 或 [T, D']
            kf = k.reshape(-1, k.shape[-1])
            mu = kf.mean(dim=0)
            std = kf.std(dim=0).clamp(min=1e-6)
            dc = mu.norm().item()
            ac = std.mean().item()
            ratio = dc / max(ac, 1e-9)
            # SQNR：e4m3 量化噪声 vs 信号（去均值后有效信号）
            q = fake_quant_e4m3(kf)
            err = (kf - q)
            sig = (kf - mu).pow(2).mean().item()
            noise = err.pow(2).mean().item()
            sqnr = 10 * math.log10(max(sig, 1e-12) / max(noise, 1e-12))
            rows.append((mname, i, f"{bias_norms[i]:.2f}",
                         f"{ratio:.3f}", f"{sqnr:.2f}",
                         f"{dc:.2f}", f"{ac:.3f}"))
            del k

    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["model", "layer", "kproj_bias_norm",
                        "dc_ac_ratio", "sqnr_db", "k_mean_norm",
                        "k_std_mean"])
        w.writerows(rows)
    hi = max(rows, key=lambda r: float(r[3]))
    print(f"[{mname}] max DC/AC = {hi[3]} at L{hi[1]}, "
          f"bias_norm={hi[2]}, SQNR={hi[4]}dB", flush=True)
    print("saved", args.out)


if __name__ == "__main__":
    main()
