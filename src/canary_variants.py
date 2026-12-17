"""Detector variants on the 24 collected trajectories (offline).
V1: absolute drift (baseline). V2: relative drift / baseline NLL.
V3: z-score of the last half vs first half variance. V4: cumulative
rise (last-window mean minus the min over all earlier windows)."""
import json, statistics as st
R = "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/exps/results"
rows = []
for tag in ["cliff", "safe"]:
    rows += json.load(open(f"{R}/exp10_canary_{tag}.json"))["rows"]
SEG = 512
pos = [r for r in rows if r["tag"] == "cliff" and r["arm"] == "fp8_full"]
neg = [r for r in rows if not (r["tag"] == "cliff" and r["arm"] == "fp8_full")]

def score(nlls, variant):
    hist, first, best_score = [], -1, 0.0
    for i, x in enumerate(nlls):
        hist.append(x)
        if len(hist) < 6:
            continue
        w = hist[-768:]
        half = len(w) // 2
        a, b = w[:half], w[half:]
        drift = sum(b) / len(b) - sum(a) / len(a)
        if variant == "abs":
            s = drift
        elif variant == "rel":
            s = drift / max(sum(a) / len(a), 0.1)
        elif variant == "z":
            sd = st.pstdev(a) + 1e-3
            s = drift / sd
        elif variant == "rise":
            s = sum(b) / len(b) - min(min(a), min(hist[:-len(b)] or [1e9]))
        best_score = max(best_score, s)
    # use maximum score over the trajectory as the detection statistic
    return best_score

def auc(vals_p, vals_n):
    # empirical AUC: P(score_pos > score_neg)
    wins = sum(1 for p in vals_p for n in vals_n if p > n)
    ties = sum(1 for p in vals_p for n in vals_n if p == n)
    return (wins + 0.5 * ties) / (len(vals_p) * len(vals_n))

for variant in ["abs", "rel", "z", "rise"]:
    vp = [score(r["nlls"], variant) for r in pos]
    vn = [score(r["nlls"], variant) for r in neg]
    A = auc(vp, vn)
    # best threshold by max TPR at zero FPR
    best = None
    for thr in sorted(set(vp + vn)):
        tp = sum(v > thr for v in vp)
        fp = sum(v > thr for v in vn)
        if fp == 0 and (best is None or tp > best[1]):
            best = (thr, tp)
    print(f"{variant:5s} AUC={A:.3f} pos={[round(v,3) for v in vp]} "
          f"neg_max={round(max(vn),3)} zeroFPR_TPR="
          f"{(best[1]/len(pos) if best else 0):.2f}")
