#!/usr/bin/env python3
"""F12-exp9：放大器可预测特征（W2/Q2）——routing 灵敏度对比。

假说：7B 的 L0 是放大器而 3B 不是，因为 L0 的 attention logits
（q·k/√d）分布差异大（softmax 温度有效值高）→ 扰动 K 后
注意力权重重分布更剧烈。
测每个模型每层：
  - logits_var: q·k/√d 在 keys 维度的方差（softmax 灵敏度）
  - attn_entropy: softmax 后的平均熵（低熵=尖锐路由）
  - effective_rank: 注意力权重矩阵的参与度 exp(entropy)
预测：7B L0 的 logits_var/entropy 应显著异于 3B L0 与深层。
"""
import argparse
import csv
import math
import os

import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

WT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "..", "..", "exp2", "src", "wikitext_long.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-tok", type=int, default=512)
    args = ap.parse_args()

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation="eager").to(device).eval()
    n_layers = model.config.num_hidden_layers

    ids = tok(open(WT).read()[: args.n_tok * 6],
              return_tensors="pt").input_ids[:, : args.n_tok].to(device)

    mname = os.path.basename(args.model.rstrip("/"))
    with torch.inference_mode():
        o = model(ids, use_cache=False, output_attentions=True)
    atts = o.attentions  # tuple of (B,H,T,T)
    print(f'DEBUG atts type={type(atts)} len={len(atts) if atts else 0}')
    assert atts and len(atts) == n_layers, \
        f'no attentions: len={len(atts) if atts else 0}'

    rows = []
    for i in range(n_layers):
        A = atts[i][0].float()  # (H, T, T)
        # logits 方差：softmax 的 logit = log(A) + logsumexp；
        # 用 log A 在 key 维的方差（softmax 输入平移不变）
        logA = torch.log(A.clamp(min=1e-12))
        logits_var = logA.var(dim=-1).mean().item()  # per (h,q) 平均
        ent = -(A * logA).sum(dim=-1).mean().item()
        eff_rank = math.exp(ent)
        rows.append((mname, i, f"{logits_var:.3f}", f"{ent:.3f}",
                     f"{eff_rank:.1f}"))

    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["model", "layer", "logits_var",
                        "attn_entropy", "effective_rank"])
        w.writerows(rows)
    l0 = rows[0]
    mid = rows[len(rows) // 2]
    print(f"[{mname}] L0: logits_var={l0[2]} ent={l0[3]} "
          f"rank={l0[4]} | mid: var={mid[2]} ent={mid[3]} "
          f"rank={mid[4]}", flush=True)


if __name__ == "__main__":
    main()
