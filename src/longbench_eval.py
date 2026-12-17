"""Official LongBench-protocol evaluator (English subset) for the
BF16 vs full-FP8 KV comparison. Prompts, max-gen lengths and metrics
follow the LongBench v2 English chat templates and the official
metrics (F1 / ROUGE-L / accuracy / code-similarity), implemented
locally so no jieba/rouge/nltk install is required.

Usage:
  python3 longbench_eval.py --model M --arm bf16|fp8 --out CSVs \
      [--per-set N] [--sets hotpotqa,2wikimqa,...]
"""
import argparse, csv, json, math, os, re, string, sys, time
from collections import Counter
from difflib import SequenceMatcher

DATA = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
        "exps/exp3/longbench/data")

# --- LongBench official generation lengths (English sets) ---
MAXLEN = {
    "narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64,
    "hotpotqa": 32, "2wikimqa": 32, "musique": 32,
    "gov_report": 512, "qmsum": 512, "multi_news": 512,
    "passage_count": 32, "passage_retrieval_en": 32, "lcc": 64,
    "trec": 64, "triviaqa": 32, "samsum": 128,
}
F1_SETS = {"narrativeqa", "qasper", "multifieldqa_en", "hotpotqa",
           "2wikimqa", "musique", "triviaqa"}
ROUGE_SETS = {"gov_report", "qmsum", "multi_news", "samsum"}
ACC_SETS = {"passage_count", "passage_retrieval_en", "trec"}
CODE_SETS = {"lcc"}

TEMPLATES = {
    "narrativeqa": ("You are given a story, which can be either a novel "
        "or a movie script, and a question about the story. Answer the "
        "question as concisely as you can, using a single phrase if "
        "possible. Do not provide any explanation.\n\nStory: {context}\n\n"
        "Now, based on the above story, answer the following question: "
        "{input}\n\nAnswer:"),
    "qasper": ("You are given a scientific article and a question. Answer "
        "the question as concisely as you can, using a single phrase or "
        "sentence if possible. If the question cannot be answered based "
        "on the information in the article, write \"unanswerable\". If the "
        "question is a yes/no question, answer \"yes\", \"no\", or "
        "\"unanswerable\".\n\nArticle: {context}\n\n Question: {input}\n\n"
        "Answer:"),
    "multifieldqa_en": ("Answer the question based on the given documents. "
        "Only give me the answer and do not output any other words.\n\n"
        "The following are given documents.\n\n{context}\n\nAnswer the "
        "question based on the given documents. Only give me the answer "
        "and do not output any other words.\n\nQuestion: {input}\nAnswer:"),
    "hotpotqa": ("Answer the question based on the given passages. Only "
        "give me the answer and do not output any other words.\n\nThe "
        "following are given passages.\n{context}\n\nAnswer the question "
        "based on the given passages. Only give me the answer and do not "
        "output any other words.\n\nQuestion: {input}\nAnswer:"),
    "2wikimqa": ("Answer the question based on the given passages. Only "
        "give me the answer and do not output any other words.\n\nThe "
        "following are given passages.\n{context}\n\nAnswer the question "
        "based on the given passages. Only give me the answer and do not "
        "output any other words.\n\nQuestion: {input}\nAnswer:"),
    "musique": ("Answer the question based on the given passages. Only "
        "give me the answer and do not output any other words.\n\nThe "
        "following are given passages.\n{context}\n\nAnswer the question "
        "based on the given passages. Only give me the answer and do not "
        "output any other words.\n\nQuestion: {input}\nAnswer:"),
    "gov_report": ("You are given a report by a government agency. Write a "
        "one-page summary of the report.\n\nReport:\n{context}\n\nNow, "
        "write a one-page summary of the report.\n\nSummary:"),
    "qmsum": ("You are given a meeting transcript and a query containing a "
        "question or instruction. Answer the query in one or more "
        "sentences.\n\nTranscript:\n{context}\n\nNow, answer the query "
        "based on the above meeting transcript in one or more sentences."
        "\n\nQuery: {input}\nAnswer:"),
    "multi_news": ("You are given several news passages. Write a one-page "
        "summary of all news. \n\nNews:\n{context}\n\nNow, write a "
        "one-page summary of all the news.\n\nSummary:"),
    "passage_count": ("There are some paragraphs below sourced from "
        "Wikipedia. Each paragraph is from a different Wikipedia page. "
        "Some may be duplicate entries of the same page, and some may be "
        "unique. Please carefully read these paragraphs and determine how "
        "many unique paragraphs there are after deduplicating the "
        "duplicates. In other words, how many different pages are there "
        "among these paragraphs?\n\n{context}\n\nPlease enter the final "
        "count of unique paragraphs after deduplicating duplicates. "
        "Please respond with a single number.\n\nAnswer:"),
    "passage_retrieval_en": ("Here are 30 paragraphs from Wikipedia, along "
        "with an abstract. Please determine which paragraph the abstract "
        "is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}"
        "\n\nPlease enter the number of the paragraph that the abstract is "
        "from. The answer format must be like \"Paragraph 1\", \"Paragraph "
        "2\", etc.\n\nAnswer:"),
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
    "trec": ("Please determine the type of the question below. Here are "
        "some examples of questions.\n\n{context}\n{input}\n"),
    "triviaqa": ("Answer the question based on the given passages. Only "
        "give me the answer and do not output any other words.\n\nThe "
        "following are given passages.\n{context}\n\nAnswer the question "
        "based on the given passages. Only give me the answer and do not "
        "output any other words.\n\nQuestion: {input}\nAnswer:"),
    "samsum": ("Summarize the dialogue into a few short sentences. The "
        "following are some examples.\n\n{context}\n\n{input}\n"),
}

ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
PUNCT = set(string.punctuation)


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    return " ".join(ARTICLES.sub(" ", s).split())


def f1_single(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def lcs(a, b):
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0
    prev = [0] * (lb + 1)
    for i in range(la):
        cur = [0] * (lb + 1)
        for j in range(lb):
            cur[j + 1] = (prev[j] + 1 if a[i] == b[j]
                          else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[lb]


def rouge_l(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    m = lcs(p, g)
    prec, rec = m / len(p), m / len(g)
    return 2 * prec * rec / (prec + rec) if m else 0.0


def digits(s):
    return re.sub(r"[^\d]", "", s)


def trunc_middle(ctx, tok, budget):
    """Official LongBench-style middle truncation: keep head and tail."""
    ids = tok(ctx).input_ids
    if len(ids) <= budget:
        return ctx
    half = budget // 2
    return tok.decode(ids[:half]) + "...\n" + tok.decode(ids[-half:])


def score(setname, pred, golds):
    if setname in F1_SETS:
        return max(f1_single(pred, g) for g in golds)
    if setname in ROUGE_SETS:
        return max(rouge_l(pred, g) for g in golds)
    if setname in ACC_SETS:
        if setname == "passage_count":
            m = re.search(r"-?\d+", pred)
            return float(bool(m) and digits(golds[0]) == m.group())
        if setname == "passage_retrieval_en":
            mp = re.search(r"\d+", pred)
            return float(bool(mp) and digits(golds[0]) == mp.group())
        return float(norm(pred) == norm(golds[0]) or
                     norm(pred).startswith(norm(golds[0])))
    if setname in CODE_SETS:
        return SequenceMatcher(None, pred, golds[0]).ratio()
    return max(f1_single(pred, g) for g in golds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True,
                    choices=["bf16", "fp8", "fp8_e5m2", "skip0"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-set", type=int, default=40)
    ap.add_argument("--sets", default=(
        "narrativeqa,qasper,multifieldqa_en,hotpotqa,2wikimqa,musique,"
        "gov_report,qmsum,multi_news,passage_count,"
        "passage_retrieval_en,lcc,trec,triviaqa,samsum"))
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--chat", action="store_true", default=True,
                    help="apply the model chat template (instruct models)")
    ap.add_argument("--no-chat", dest="chat", action="store_false")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    tok_model = a.model
    sets = [s for s in a.sets.split(",") if s in TEMPLATES]

    kw = {}
    if a.arm in ("fp8", "skip0"):
        kw["kv_cache_dtype_skip_layers"] = [] if a.arm == "fp8" else ["0"]
    kvdt = {"bf16": "auto", "fp8": "fp8_e4m3",
            "fp8_e5m2": "fp8_e5m2", "skip0": "fp8_e4m3"}[a.arm]
    llm = LLM(model=tok_model, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=a.max_model_len, enable_prefix_caching=False,
              kv_cache_dtype=kvdt, **kw)
    tok = llm.get_tokenizer()

    rows = []
    t0 = time.perf_counter()
    for s in sets:
        path = os.path.join(DATA, s + ".jsonl")
        items = [json.loads(l) for l in open(path)]
        items = items[: a.per_set]
        prompts, meta = [], []
        for it in items:
            ctx = it["context"]
            q = it["input"]
            # budget: reserve gen tokens + template overhead, truncate
            # the CONTEXT from the middle (question/abstract stays intact)
            base = TEMPLATES[s].format(context="", input=q)
            overhead = len(tok(base).input_ids) + 32
            budget = a.max_model_len - MAXLEN[s] - overhead
            ctx = trunc_middle(ctx, tok, budget)
            prompt = TEMPLATES[s].format(context=ctx, input=q)
            if a.chat and tok.chat_template is not None:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True)
            prompts.append(prompt)
            meta.append(it)
        sp = SamplingParams(max_tokens=MAXLEN[s], temperature=0.0,
                            min_tokens=1)
        outs = llm.generate(prompts, sp)
        scs = []
        for o, it in zip(outs, meta):
            pred = o.outputs[0].text.strip()
            golds = it["answers"] if isinstance(it["answers"], list) \
                else [it["answers"]]
            sc = score(s, pred, [str(g) for g in golds])
            scs.append(sc)
            rows.append({"set": s, "arm": a.arm, "score": sc,
                         "pred": pred[:200], "_id": it.get("_id", "")})
        mean = sum(scs) / len(scs) if scs else 0.0
        print(f"[{a.arm}] {s:22s} n={len(scs):3d} score={mean:.4f}",
              flush=True)
    wall = time.perf_counter() - t0
    agg = {}
    for r in rows:
        agg.setdefault(r["set"], []).append(r["score"])
    overall = sum(sum(v) / len(v) for v in agg.values()) / len(agg)
    print(f"[{a.arm}] OVERALL(mean of sets)={overall:.4f} wall={wall:.0f}s",
          flush=True)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["arm", "set", "n", "score"])
        for s, v in agg.items():
            w.writerow([a.arm, s, len(v), f"{sum(v)/len(v):.4f}"])
        w.writerow([a.arm, "OVERALL", len(rows), f"{overall:.4f}"])
    with open(a.out.replace(".csv", "_inst.jsonl"), "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    del llm


if __name__ == "__main__":
    main()
