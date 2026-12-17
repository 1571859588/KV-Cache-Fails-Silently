"""P0.1: serving-level DC alpha sweep in vLLM.
Per alpha: (a) NLL probe via logprobs at 2K and 32K windows;
(b) application F1 on a fixed LongBench subset (hotpotqa/qasper, 30 each);
(c) decode TPOT at b=8 x 12K.
All with kv_cache_dtype=fp8_e4m3 (production path).
"""
import argparse, csv, json, math, os, sys, time
from vllm import LLM, SamplingParams

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--alpha", required=True)
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["ppl", "app", "tpot"], required=True)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.92,
              max_model_len=16384, enable_prefix_caching=False,
              kv_cache_dtype="fp8_e4m3")
    row = {"alpha": a.alpha, "mode": a.mode, "model": a.model.split("/")[-1]}
    if a.mode == "ppl":
        text = open(WT).read()
        tok = llm.get_tokenizer()
        ids = tok(text * 3, return_tensors="pt").input_ids[0].tolist()
        for ctx in (2048, 16384):
            inp = ids[:ctx + 1]
            p = llm.generate([{"prompt_token_ids": inp[:-1]}],
                             SamplingParams(max_tokens=1, prompt_logprobs=1))
            lps = p[0].prompt_logprobs
            if not lps:
                continue
            terms = []
            for i in range(1, len(inp)):
                d = lps[i - 1] if i - 1 < len(lps) else (lps[i] if i < len(lps) else None)
                if d and inp[i] in d:
                    terms.append(d[inp[i]].logprob)
            if terms:
                nll = -sum(terms) / len(terms)
                row[f"nll_{ctx}"] = round(nll, 4)
                row[f"ppl_{ctx}"] = round(math.exp(min(nll, 20)), 3)
    elif a.mode == "app":
        sys.path.insert(0, "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/"
                        "topicF12/exps/exp10/src")
        import longbench_eval as le
        tok = llm.get_tokenizer()
        scores = {}
        for s in ("hotpotqa", "qasper"):
            items = [json.loads(l) for l in
                     open(os.path.join(le.DATA, s + ".jsonl"))][:15]
            prompts = []
            for it in items:
                base = le.TEMPLATES[s].format(context="", input=it["input"])
                overhead = len(tok(base).input_ids) + 32
                budget = 16384 - le.MAXLEN[s] - overhead
                ctx = le.trunc_middle(it["context"], tok, budget)
                p = le.TEMPLATES[s].format(context=ctx, input=it["input"])
                if tok.chat_template is not None:
                    p = tok.apply_chat_template(
                        [{"role": "user", "content": p}],
                        tokenize=False, add_generation_prompt=True)
                prompts.append(p)
            sp = SamplingParams(max_tokens=le.MAXLEN[s], temperature=0.0,
                                min_tokens=1)
            outs = llm.generate(prompts, sp)
            scs = []
            for o, it in zip(outs, items):
                golds = it["answers"] if isinstance(it["answers"], list) \
                    else [it["answers"]]
                scs.append(le.score(s, o.outputs[0].text.strip(),
                                    [str(g) for g in golds]))
            scores[s] = scs
            row[f"f1_{s}"] = round(sum(scs) / len(scs), 4)
        row["f1_mean"] = round(sum(sum(v) for v in scores.values()) /
                               sum(len(v) for v in scores.values()), 4)
    elif a.mode == "tpot":
        text = open(WT).read()
        prompts = [text[:12000]] * 8
        sp = SamplingParams(max_tokens=66, min_tokens=66, ignore_eos=True,
                            temperature=0.0)
        llm.generate(prompts, sp)
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp)
        wall = time.perf_counter() - t0
        n = sum(len(o.outputs[0].token_ids) for o in outs) / len(outs)
        row["tpot_ms"] = round(wall / n * 1e3, 2)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("ROW", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
