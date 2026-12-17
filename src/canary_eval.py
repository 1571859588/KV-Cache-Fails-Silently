"""Exp10h — Reviewer Q6: canary FPR/FNR, detection latency, overhead.

Collect streaming teacher-forced NLL trajectories for several text
streams x cache arms on one model load, then replay the drift
detector offline over a threshold grid. Reports:
  - detection latency (first alarm segment -> tokens of context)
  - FPR/FNR at the deployed threshold 0.55 and the best threshold
  - wall-clock overhead of the detector itself (us/token)
Positive = full FP8 on a cliff model; negatives = BF16, skip-0,
and (optionally) full FP8 on a safe model.
"""
import argparse, csv, json, time
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")
SEG = 512
N_EVAL = 24


def trajectory(model, tok, ids, stream, arm, skip0=False):
    off = stream * 4096
    seq = ids[off: off + SEG * (N_EVAL + 2)]
    past = None
    cur = seq[:SEG].unsqueeze(0).cuda()
    nlls, fwd_t = [], 0.0
    for i in range(N_EVAL):
        t0 = time.perf_counter()
        with torch.inference_mode():
            o = model(cur, past_key_values=past, use_cache=True)
        fwd_t += time.perf_counter() - t0
        lf = o.logits[:, :-1, :].float()
        nll = F.cross_entropy(lf.reshape(-1, lf.size(-1)),
                              cur[:, 1:].reshape(-1)).item()
        nlls.append(nll)
        past = o.past_key_values
        if arm == "fp8":
            with torch.inference_mode():
                for li, layer in enumerate(past.layers):
                    if skip0 and li == 0:
                        continue
                    for t in (layer.keys, layer.values):
                        t.copy_(t.to(torch.float8_e4m3fn).to(t.dtype))
        cur = seq[SEG * (i + 1): SEG * (i + 2)].unsqueeze(0).cuda()
    return nlls, fwd_t


def detect(nlls, thr, win=128):
    """Return first alarm segment index or -1. Mirrors CliffCanary."""
    hist = []
    first = -1
    for i, x in enumerate(nlls):
        hist.append(x)
        if len(hist) < 6:
            continue
        w = hist[-win * 6:]
        half = len(w) // 2
        drift = sum(w[half:]) / (len(w) - half) - sum(w[:half]) / half
        if drift > thr:
            if first < 0:
                first = i
            hist = []
    return first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="cliff or safe")
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16).cuda().eval()
    ids = tok(open(WT).read() * 6, return_tensors="pt").input_ids[0]
    rows = []
    arms = [("bf16", False), ("fp8_full", False), ("fp8_skip0", True)]
    for s in range(a.streams):
        for arm, sk in arms:
            nlls, fwd_t = trajectory(model, tok, ids, s,
                                     "fp8" if arm.startswith("fp8") else "bf16",
                                     skip0=sk)
            rows.append({"tag": a.tag, "stream": s, "arm": arm,
                         "nlls": nlls, "fwd_s": fwd_t})
            print(f"ROW {a.tag} s{s} {arm} nll_first={nlls[0]:.2f} "
                  f"nll_last={nlls[-1]:.2f} fwd={fwd_t:.1f}s", flush=True)
    # offline replay
    thrs = [0.30, 0.40, 0.50, 0.55, 0.60, 0.70, 0.85, 1.00]
    results = []
    for thr in thrs:
        pos = [r for r in rows if r["tag"] == "cliff" and r["arm"] == "fp8_full"]
        neg = [r for r in rows if not (r["tag"] == "cliff" and r["arm"] == "fp8_full")]
        tp = sum(detect(r["nlls"], thr) >= 0 for r in pos)
        fp = sum(detect(r["nlls"], thr) >= 0 for r in neg)
        fnr = (len(pos) - tp) / max(len(pos), 1)
        fpr = fp / max(len(neg), 1)
        lat = [detect(r["nlls"], thr) * SEG for r in pos
               if detect(r["nlls"], thr) >= 0]
        results.append({"thr": thr, "FPR": round(fpr, 3),
                        "FNR": round(fnr, 3),
                        "latency_tokens_mean": round(sum(lat) / len(lat), 0)
                        if lat else None,
                        "latency_tokens_min": min(lat) if lat else None})
        print(f"METRIC thr={thr} FPR={fpr:.3f} FNR={fnr:.3f} "
              f"lat_mean={results[-1]['latency_tokens_mean']}", flush=True)
    # overhead: replay the detector over every trajectory, pure CPU time
    t0 = time.perf_counter()
    reps = 200
    for _ in range(reps):
        for r in rows:
            detect(r["nlls"], 0.55)
    det_s = (time.perf_counter() - t0) / reps
    n_tokens = sum(len(r["nlls"]) for r in rows)
    fwd_total = sum(r["fwd_s"] for r in rows)
    overhead = {"detector_ms_per_replay": round(det_s * 1e3, 3),
                "us_per_token": round(det_s / n_tokens * 1e6, 3),
                "forward_s_total": round(fwd_total, 1),
                "detector_pct_of_forward": round(det_s / fwd_total * 100, 4)}
    print("OVERHEAD", json.dumps(overhead), flush=True)
    with open(a.out, "w") as f:
        json.dump({"tag": a.tag, "rows": rows, "metrics": results,
                   "overhead": overhead}, f)


if __name__ == "__main__":
    main()
