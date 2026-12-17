"""P0.1 control: bf16 baseline on the alpha_1.00 model, same app subset,
to check the harness and distinguish 'FP8 breaks' from 'harness broken'."""
import argparse, json, os, sys, time
from vllm import LLM, SamplingParams

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    base = ("/media/4T/yuntaonie/alpha_models/alpha_1.00")
    llm = LLM(model=base, dtype="bfloat16", gpu_memory_utilization=0.92,
              max_model_len=16384, enable_prefix_caching=False,
              kv_cache_dtype="auto")
    sys.path.insert(0, "/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/"
                    "topicF12/exps/exp10/src")
    import longbench_eval as le
    tok = llm.get_tokenizer()
    for s in ("hotpotqa", "qasper"):
        items = [json.loads(l) for l in
                 open(os.path.join(le.DATA, s + ".jsonl"))][:15]
        prompts = []
        for it in items:
            b = le.TEMPLATES[s].format(context="", input=it["input"])
            overhead = len(tok(b).input_ids) + 32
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
            golds = it["answers"] if isinstance(it["answers"], list) else [it["answers"]]
            scs.append(le.score(s, o.outputs[0].text.strip(),
                                [str(g) for g in golds]))
        row = {"arm": "bf16_baseline", "set": s,
               "score": round(sum(scs) / len(scs), 4)}
        print("ROW", json.dumps(row), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
