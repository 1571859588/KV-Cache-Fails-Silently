"""P0.1 supplement: serving alpha sweep PPL arm with lower GPU util
(0.80) to avoid the 0.92 startup OOM when sharded sequentially."""
import argparse, json, math, os
from vllm import LLM, SamplingParams

WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
      "exps/exp2/src/wikitext_long.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    model = f"/media/4T/yuntaonie/alpha_models/alpha_{a.alpha}"
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.80,
              max_model_len=8192, enable_prefix_caching=False,
              kv_cache_dtype="fp8_e4m3")
    tok = llm.get_tokenizer()
    ids = tok(open(WT).read() * 2, return_tensors="pt").input_ids[0].tolist()
    row = {"alpha": a.alpha, "mode": "ppl"}
    for ctx in (2048, 8192):
        inp = ids[:ctx]
        p = llm.generate([{"prompt_token_ids": inp[:-1]}],
                         SamplingParams(max_tokens=1, prompt_logprobs=1))
        lps = p[0].prompt_logprobs
        if not lps:
            continue
        terms = []
        for i in range(1, len(inp)):
            d = lps[i - 1] if i - 1 < len(lps) else None
            if d and inp[i] in d:
                terms.append(d[inp[i]].logprob)
        if terms:
            nll = -sum(terms) / len(terms)
            row[f"nll_{ctx}"] = round(nll, 4)
            row[f"ppl_{ctx}"] = round(math.exp(min(nll, 20)), 3)
    print("ROW", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
