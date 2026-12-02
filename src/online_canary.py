#!/usr/bin/env python3
"""F12-exp9：在线悬崖 canary 原型（Idea-2）。

部署场景：服务平台动态加载未知模型，无法离线 AutoSkip 扫描。
运行时监控两个信号（复用 GSM8K 实测的失效签名）：
  1. NLL 漂移：流式 sliding-window mean NLL，与窗口前半对比，
     漂移超阈值报警（对应长文本静默退化）
  2. 长度触顶率：生成请求中触 max_tokens 比例滑动均值
     （对应 CoT 无限思考 0/100 签名）
报警动作：建议切换 layer0 到 BF16（engine flag 重启生效）。

演示：对 Qwen2.5-7B 在 fp8 与 bf16 下跑长前缀续写，
canary 应在 fp8 下触发、bf16 下不触发。
"""
import argparse
import csv
import math

import torch
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer

WT = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/exp2/src/wikitext_long.txt"


class CliffCanary:
    def __init__(self, win=128, nll_jump=0.55, cap_rate=0.5):
        self.win = win
        self.nll_jump = nll_jump
        self.cap_rate = cap_rate
        self.nll_hist = []

    def feed_nll(self, seq_nll):
        self.nll_hist.append(seq_nll)
        if len(self.nll_hist) < 6:
            return None
        w = self.nll_hist[-self.win * 6:]
        half = len(w) // 2
        drift = sum(w[half:]) / (len(w) - half) - sum(w[:half]) / half
        if drift > self.nll_jump:
            return ("NLL_DRIFT", f"+{drift:.2f} nats")
        return None

    def feed_batch(self, capped, total):
        rate = capped / max(total, 1)
        if rate > self.cap_rate:
            return ("LEN_CAP", f"{rate:.0%} capped")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv", default="auto")
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = {}
    if args.kv == "fp8":
        kw["kv_cache_dtype_skip_layers"] = (
            [int(x) for x in args.skip.split(",")] if args.skip else [])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16).to(device).eval()
    fq = args.kv == "fp8"
    skip = set(int(x) for x in args.skip.split(",")) if args.skip else set()

    ids = tok(open(WT).read() * 3, return_tensors="pt").input_ids[0]
    canary = CliffCanary()
    alarms = []
    seg = 512
    n_eval = 24
    past = None
    cur = ids[:seg].unsqueeze(0).to(device)
    for i in range(n_eval):
        with torch.inference_mode():
            o = model(cur if past is None else cur,
                      past_key_values=past, use_cache=True)
        logits = o.logits[:, -args.n2 if False else -1:, :].float()
        # 该段教师强制 NLL
        logits_full = o.logits[:, :-1, :].float()
        tgt = cur[:, 1:]
        nll = F.cross_entropy(
            logits_full.reshape(-1, logits_full.size(-1)),
            tgt.reshape(-1)).item()
        alarm = canary.feed_nll(nll)
        if alarm:
            alarms.append((i, nll, alarm))
            canary.nll_hist = []  # 重置避免重复报警
        past = o.past_key_values
        if fq:
            # 模拟 FP8 E4M3 存储：每层 cache 软量化（跳过 skip 层）
            with torch.inference_mode():
                for li, layer in enumerate(past.layers):
                    if li in skip:
                        continue
                    for t in (layer.keys, layer.values):
                        t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
        cur = ids[seg * (i + 1): seg * (i + 2)].unsqueeze(0).to(device)

    name = args.model.rstrip("/").split("/")[-1]
    status = "ALARM" if alarms else "CLEAN"
    first = alarms[0][0] if alarms else -1
    print(f"[{name}/kv={args.kv}] canary={status} "
          f"first_alarm_seg={first} n_alarms={len(alarms)}", flush=True)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["model", "kv", "status", "first_seg",
                        "n_alarms"])
        w.writerow([name, args.kv, status, first, len(alarms)])


if __name__ == "__main__":
    main()
