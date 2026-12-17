"""R2-review response analyses: window-averaged metrics, true-AC-scale
substitution, held-out evaluation. Run after the probe queues finish."""
import json, math, os, sys
from collections import defaultdict
import numpy as np

AGSCI = "/das/ts02/home/yuntaonie/nyt/gpu-infra/topics/topicF12/agsci"
sys.path.insert(0, os.path.join(AGSCI, "f12-predictor"))
from evaluate import GT_GAPS, CLIFF_THRESHOLD, auc, spearman, loo_balanced_accuracy

CACHE = os.path.join(AGSCI, "f12-predictor/resources/cache")
KSTATS = os.path.join(AGSCI, "kstats")
RUN = ("/das/ts02/home/yuntaonie/nyt/gpu-infra/topics/topicF12/agsci/runs/"
       "f12-predictor/claude/20261216_160212")

def ulp_e4m3(x):
    ax = np.abs(x)
    eta = np.where(ax >= 2**-6, np.exp2(np.floor(np.log2(np.maximum(ax, 1e-30))) - 3), 2**-9)
    return np.where(ax > 0, eta, 0.0)

def phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

ZGRID = np.linspace(-8.0, 8.0, 801)
ZW = np.exp(-0.5 * ZGRID ** 2); ZW = ZW / ZW.sum()


def bennett(b, s):
    if not np.any(b != 0): return 0.0
    eta = ulp_e4m3(b); v = eta > 0
    return float(np.mean(eta[v] ** 2 / (12.0 * np.maximum(s[v], 1e-12) ** 2)))


def gated_m(b, s):
    if not np.any(b != 0): return 0.0
    rho_w = float(np.sqrt(np.mean(b ** 2)) / np.mean(s))
    eta = ulp_e4m3(b); v = eta > 0
    f = np.mod(np.abs(b[v]) / eta[v], 1.0)
    dist = (0.5 - np.abs(f - 0.5)) * eta[v]
    pflip = np.minimum(2 * phi(-dist / np.maximum(s[v], 1e-8)), 1.0)
    return float(np.sum(pflip)) if rho_w >= 5.0 else 0.0


def cler(b, s, q, Wk):
    if not np.any(b != 0): return 0.0
    keep = (s > 1e-12) & (q > 0.0)
    if not np.any(keep): return 0.0
    idx = np.nonzero(keep)[0]
    bd, sd, qd = b[idx], s[idx], q[idx]
    V = bd[None, :] + sd[None, :] * ZGRID[:, None]
    eta = ulp_e4m3(V)
    Q = np.where(eta > 0, np.round(V / np.maximum(eta, 1e-300)) * eta, V)
    Q = np.clip(Q, -448.0, 448.0)
    surv = (ZW[:, None] * ZGRID[:, None] * Q).sum(axis=0) / sd
    coupling = surv - 1.0
    coef_c = np.zeros(len(b)); coef_g = np.zeros(len(b))
    coef_c[idx] = qd * coupling; coef_g[idx] = qd
    c = Wk.T @ coef_c; g = Wk.T @ coef_g
    gn = float(np.linalg.norm(g))
    return float(np.linalg.norm(c) / gn) if gn > 0 else 0.0


def load_cache(name):
    man = json.loads(open(os.path.join(CACHE, "manifest.json")).read())
    with np.load(os.path.join(CACHE, man[name])) as d:
        return (np.asarray(d["b0"], dtype=np.float64),
                np.asarray(d["s0"], dtype=np.float64),
                np.asarray(d["qmag0"], dtype=np.float64),
                np.asarray(d["Wk0"], dtype=np.float64))


def kstd(name):
    p = os.path.join(KSTATS, name + ".npz")
    if not os.path.exists(p): return None
    with np.load(p) as d:
        return np.asarray(d["k_std"], dtype=np.float64)


def metrics(scores, gaps):
    names = sorted(gaps)
    sc = [scores[n] for n in names]; g = [gaps[n] for n in names]
    labels = [1 if x >= CLIFF_THRESHOLD else 0 for x in g]
    a = auc([x for x, y in zip(sc, labels) if y], [x for x, y in zip(sc, labels) if not y])
    with open("/dev/null") as _:
        pass
    bias = [n for n in names if scores_biasflag(n)]
    spb = spearman([scores[n] for n in bias], [gaps[n] for n in bias])
    spa = spearman(sc, g)
    loo = loo_balanced_accuracy(sc, labels)
    return a, spb, spa, loo, 0.25 * a + 0.40 * spb + 0.20 * spa + 0.15 * loo


_BIAS = {}
def scores_biasflag(name):
    if name not in _BIAS:
        b, *_ = load_cache(name)
        _BIAS[name] = bool(np.any(b != 0))
    return _BIAS[name]


def window_gaps():
    """All measured (model, window) gaps from both probe batches."""
    g = defaultdict(dict)
    for fn in ("gt_windows.jsonl", "gt_windows2.jsonl"):
        p = os.path.join(AGSCI, fn)
        if not os.path.exists(p): continue
        for line in open(p):
            r = json.loads(line)
            if r["n1"] != 1024: continue
            g[r["model"]][(r["offset"], r["kv"])] = r["nll"]
    out = {}
    for m, d in g.items():
        gaps = {o: d[(o, "fp8")] - d[(o, "bf16")]
                for o in {k[0] for k in d} if (o, "fp8") in d and (o, "bf16") in d}
        if gaps: out[m] = gaps
    return out


if __name__ == "__main__":
    wg = window_gaps()
    print("=== window gaps (n1=1024) ===")
    for m in sorted(wg):
        gs = sorted(wg[m].values())
        print(f"{m:34s} " + " ".join(f"{x:+.3f}" for x in gs) +
              f"  mean={np.mean(gs):+.3f}")


def stats_for(name, s_override=None):
    """(b, s, q, Wk) with optional true-AC substitution from kstats."""
    b, s, q, Wk = load_cache(name)
    if s_override is not None:
        k = s_override
        if k is not None and len(k) == len(b):
            s = k
    return b, s, q, Wk


def all_scores(s_act=False):
    out = {"gatedM": {}, "Bennett": {}, "CLeR": {}}
    man = json.loads(open(os.path.join(CACHE, "manifest.json")).read())
    for name in man:
        so = kstd(KNAME.get(name, name)) if s_act else None
        b, s, q, Wk = stats_for(name, so)
        out["gatedM"][name] = gated_m(b, s)
        out["Bennett"][name] = bennett(b, s)
        out["CLeR"][name] = cler(b, s, q, Wk)
    return out


KNAME = {"DeepSeek-R1-Distill-Qwen-7B": "R1-Distill",
         "Llama-3.1-8B-Instruct": "Llama",
         "Mistral-7B-Instruct-v0.2": "Mistral",
         "Phi-3-mini-4k-instruct": "Phi-3",
         "Qwen2-7B-Instruct": "Qwen2-7B-Instruct",
         "Qwen2.5-3B-Instruct": "Qwen2.5-3B"}


def run_full():
    wg = window_gaps()
    names13 = sorted(GT_GAPS)
    # four complete gap vectors: window offsets 0/1024/2048/3072 where measured
    offs = (0, 1024, 2048, 3072)
    print("\n=== E1: per-window-set metrics (mean over 4 windows; models without "
          "window data use the registered offset-0 gap) ===")
    sw = all_scores(s_act=False)
    for label, sd in sw.items():
        rows = []
        for off in offs:
            gaps = {}
            for n in names13:
                m = MODEL_KEY.get(n, n)
                g = wg.get(m, {}).get(off)
                gaps[n] = g if g is not None else GT_GAPS[n]
            a, spb, spa, loo, comb = metrics(sd, gaps)
            rows.append((a, spb, spa, loo, comb))
        arr = np.array(rows)
        print(f"{label:>8}: AUC={arr[:,0].mean():.3f}±{arr[:,0].std():.3f} "
              f"sp_b={arr[:,1].mean():+.3f}±{arr[:,1].std():.3f} "
              f"sp_a={arr[:,2].mean():+.3f}±{arr[:,2].std():.3f} "
              f"LOO={arr[:,3].mean():.3f}±{arr[:,3].std():.3f} "
              f"comb={arr[:,4].mean():.3f}±{arr[:,4].std():.3f}")

    print("\n=== E3: true-AC (k_std) substitution, registered gaps ===")
    sa = all_scores(s_act=True)
    for label in sw:
        a, spb, spa, loo, comb = metrics(sw[label], dict(GT_GAPS))
        a2, spb2, spa2, loo2, comb2 = metrics(sa[label], dict(GT_GAPS))
        print(f"{label:>8}: weight-proxy comb={comb:.3f} (sp_b={spb:+.3f}) -> "
              f"true-AC comb={comb2:.3f} (sp_b={spb2:+.3f})  delta={comb2-comb:+.3f}")

    print("\n=== E2: held-out checkpoints (pre-registered predictions vs measured) ===")
    for ho, gapset in (("Qwen2.5-7B-Instruct-yarn128k", None), ("Qwen2.5-3B-Instruct", None)):
        m = MODEL_KEY.get(ho, ho)
        gs = sorted(wg.get(m, {}).values())
        pred = {k: sw[k].get(ho, sw[k].get("Qwen2.5-7B-Instruct") if "yarn" in ho else None) for k in sw}
        print(f"{ho:34s} windows={gs}  mean={np.mean(gs):+.3f}")
        for k, v in pred.items():
            print(f"   {k:>8} predicted score = {v if v is None else round(v,4)}")


MODEL_KEY = {"DeepSeek-R1-Distill-Qwen-7B": "DeepSeek-R1-Distill-Qwen-7B"}


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "full":
    run_full()
