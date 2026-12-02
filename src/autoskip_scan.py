#!/usr/bin/env python3
"""F12-exp7：AutoSkip 敏感谱工具（机制→自动化应用）。

对每一层单独做 e4m3 假量化（其余层保 BF16），测 chunk-2 NLL：
  spectrum[i] = NLL(只量化层 i) - NLL(clean)
敏感谱直接给出"哪些层必须保 BF16"。AutoSkip 规则：
  skip = argmax(spectrum)（若峰值 > 阈值，否则不 skip）
在 7B 上应给出峰=layer 0；在 Llama/3B 上谱平坦（无需 skip）。
这就是机制研究到部署工具的转化：一行扫描替代人工诊断。

输出 CSV: layer,nll,delta
"""
import argparse
import csv
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                  "..", "..", "exp2", "src", "wikitext_long.txt")
with open(WT) as f:
    WTEXT = f.read()


def fake_e4m3(x):
    return x.to(torch.float8_e4m3fn).to(x.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n1", type=int, default=1024)
    ap.add_argument("--n2", type=int, default=256)
    args = ap.parse_args()

    device = "cuda:0"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16,
        attn_implementation="eager", device_map=device)
    model.eval()

    big = WTEXT * 4
    ids = tok(big, return_tensors="pt").input_ids[0]
    ids1 = ids[:args.n1].unsqueeze(0).to(device)
    ids2 = ids[args.n1:args.n1 + args.n2].unsqueeze(0).to(device)
    n_layers = model.config.num_hidden_layers
    tgt = ids2[:, 1:]

    def nll_with_quant(q_layers):
        with torch.inference_mode():
            out1 = model(ids1, use_cache=True)
            pkv = out1.past_key_values
            for i in q_layers:
                pkv.layers[i].keys.copy_(fake_e4m3(pkv.layers[i].keys))
                pkv.layers[i].values.copy_(fake_e4m3(pkv.layers[i].values))
            out2 = model(ids2, past_key_values=pkv, use_cache=False)
            logits = out2.logits[:, :-1, :].float()
            v = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                tgt.reshape(-1)).item()
            del pkv, out1, out2
            return v

    base = nll_with_quant([])
    print(f"clean NLL = {base:.4f}", flush=True)
    rows = []
    with torch.inference_mode():
        for i in range(n_layers):
            v = nll_with_quant([i])
            d = v - base
            rows.append((i, f"{v:.4f}", f"{d:.4f}"))
            print(f"layer {i:2d}: nll={v:.4f} delta={d:+.4f}", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "nll", "delta"])
        w.writerows(rows)
    best = max(rows, key=lambda r: float(r[2]))
    print(f"AutoSkip: skip layer {best[0]} "
          f"(delta {best[2]}; threshold suggestion: skip if >0.02)",
          flush=True)


if __name__ == "__main__":
    main()
