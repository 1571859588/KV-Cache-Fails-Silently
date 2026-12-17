"""Correlate weight-only DC-residual predictor scores with uniform
ground-truth full-FP8 gaps, overall and within the hard (biased) subset."""
import json, math
from collections import defaultdict

R = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results/"
gt = defaultdict(dict)
for l in open(R + "exp10_gt16.jsonl"):
    r = json.loads(l)
    gt[r["model"]][r["kv"]] = r["nll"]
pred = {}
for l in open(R + "exp10_pred.jsonl"):
    r = json.loads(l)
    pred.setdefault(r["model"], r)   # dedupe repeated runs
# name alignment: pred uses short names, GT uses dir basenames
alias = {
    "Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
    "Qwen2.5-7B-base": "Qwen2.5-7B-base",
    "Qwen2-7B-Instruct": "Qwen2-7B-Instruct",
    "R1-Distill-Qwen-7B": "DeepSeek-R1-Distill-Qwen-7B",
    "Qwen2.5-1.5B": "Qwen2.5-1.5B",
    "Qwen2.5-0.5B": "Qwen2.5-0.5B",
    "Llama-3.1-8B-Instruct": "Meta-Llama-3.1-8B-Instruct",
    "Qwen3-8B": "Qwen3-8B",
    "Phi-3-mini-4k-instruct": "Phi-3-mini-4k-instruct",
    "Yi-1.5-6B": "Yi-1.5-6B",
}

rows = []
for short, gname in alias.items():
    v = gt.get(gname, {})
    if "bf16" not in v or "fp8" not in v or short not in pred:
        continue
    rows.append({"model": short, "gap": v["fp8"] - v["bf16"],
                 **pred[short]})
rows.sort(key=lambda r: -r["gap"])
print(f"n={len(rows)} pairs")
print(f"{'model':26s} {'gap':>7s} {'bias':>5s} {'dc/ac':>7s} {'flip':>8s} {'pred_q':>10s}")
for r in rows:
    print(f"{r['model']:26s} {r['gap']:+7.3f} {str(r['has_bias']):>5s} "
          f"{r['dc_over_ac_w']:7.2f} {r['flip_mass']:8.2f} "
          f"{r['pred_q']:10.3e}")


def rankdata(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs, ys):
    rx, ry = rankdata(xs), rankdata(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) *
                    sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def auc(xs, ys, thr=0.5):
    pos = [x for x, y in zip(xs, ys) if y >= thr]
    neg = [x for x, y in zip(xs, ys) if y < thr]
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (
        len(pos) * len(neg))


print("\nSpearman vs gap / AUC(cliff if gap>=0.5):")
hard = [r for r in rows if r["has_bias"]]
print(f"hard (biased) subset n={len(hard)}")
for stat in ("dc_norm", "dc_over_ac_w", "flip_mass", "frac_near_tie",
             "pred_u", "pred_q", "pred_q_norm"):
    xs = [r[stat] for r in rows]
    xh = [r[stat] for r in hard]
    gh = [r["gap"] for r in hard]
    print(f"{stat:16s} spearman(all)={spearman(xs,[r['gap'] for r in rows]):+.3f} "
          f"spearman(hard)={spearman(xh,gh):+.3f} "
          f"AUC(all)={auc(xs,[r['gap'] for r in rows]):.3f} "
          f"AUC(hard)={auc(xh,gh):.3f}")
