"""P1.6: leave-one-out evaluation of the weight-only tie-straddling
mass M predictor, plus a threshold sweep and the hard (biased-only)
subset. Uses the 10 uniformly re-measured checkpoints from exp10_pred
and exp10_gt16."""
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
    pred.setdefault(r["model"], r)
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
                 "M": pred[short]["flip_mass"],
                 "bias": pred[short]["has_bias"]})
rows.sort(key=lambda r: -r["gap"])
print(f"n={len(rows)} pairs; positives (gap>=0.5)={sum(r['gap']>=0.5 for r in rows)}")


def auc(pairs):
    pos = [x for x, y in pairs if y >= 0.5]
    neg = [x for x, y in pairs if y < 0.5]
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (
        len(pos) * len(neg))


pairs = [(r["M"], r["gap"]) for r in rows]
print("in-sample AUC:", round(auc(pairs), 4))

# LOO: for each held-out point, fit threshold as midpoint between the
# largest negative M and smallest positive M among the other 9 points.
correct = 0
for i, hold in enumerate(rows):
    train = [r for j, r in enumerate(rows) if j != i]
    posM = [r["M"] for r in train if r["gap"] >= 0.5]
    negM = [r["M"] for r in train if r["gap"] < 0.5]
    thr = (min(posM) + max(negM)) / 2 if posM and negM else 350
    verdict = hold["M"] > thr
    truth = hold["gap"] >= 0.5
    correct += (verdict == truth)
    print(f"LOO {hold['model']:26s} M={hold['M']:7.2f} thr={thr:7.2f} "
          f"pred={'cliff' if verdict else 'safe':5s} "
          f"truth={'cliff' if truth else 'safe':5s} "
          f"{'OK' if verdict == truth else 'MISS'}")
print(f"LOO accuracy: {correct}/{len(rows)} = {correct/len(rows):.3f}")

# hard subset (biased only)
hard = [r for r in rows if r["bias"]]
print(f"\nhard biased-only subset n={len(hard)} AUC: "
      f"{auc([(r['M'], r['gap']) for r in hard]):.4f}")
# threshold stability: range of thresholds that classify all in-sample
posM = [r["M"] for r in rows if r["gap"] >= 0.5]
negM = [r["M"] for r in rows if r["gap"] < 0.5]
print(f"threshold window: ({max(negM):.2f}, {min(posM):.2f}), "
      f"width {min(posM)-max(negM):.2f}; midpoint {(max(negM)+min(posM))/2:.2f}")
