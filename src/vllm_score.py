#!/usr/bin/env python3
"""vLLM serving-level NLL probe: BF16 KV vs FP8 (storage-only) on the same GPU.

Scores the first N tokens of a text file with prompt_logprobs, so the only
difference between the two runs is the KV-cache dtype actually used by vLLM.

Usage:
  python vllm_score.py <model_path> <auto|fp8_e4m3> <out.jsonl> [N]
"""
import json
import math
import sys

from vllm import LLM, SamplingParams

model = sys.argv[1]
kv = sys.argv[2]
out = sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 1024

llm = LLM(
    model=model,
    kv_cache_dtype=("auto" if kv in ("bf16", "auto") else kv),
    gpu_memory_utilization=0.85,
    max_model_len=max(N + 64, 2048),
    max_num_seqs=1,
    enforce_eager=True,          # no CUDA graphs: isolate the KV dtype
    disable_log_stats=True,
)

tok = llm.get_tokenizer()
text = open("/mnt/public/nyt1/sci/kv_cache/corpus.txt", encoding="utf-8").read()
ids = tok(text, return_tensors="pt").input_ids[0][:N].tolist()

sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
res = llm.generate([{"prompt_token_ids": ids}], sampling_params=sp)[0]

lp = res.prompt_logprobs
tot, cnt = 0.0, 0
for i in range(1, len(ids)):
    d = lp[i]
    if not d:
        continue
    item = d.get(ids[i])
    if item is None:            # token not in returned dict (rare)
        continue
    tot += -float(item.logprob)
    cnt += 1

nll = tot / max(cnt, 1)
row = {
    "model": model.rstrip("/").split("/")[-1],
    "kv": kv,
    "kv_cache_dtype": "auto" if kv in ("bf16", "auto") else kv,
    "nll": round(nll, 4),
    "ppl": round(math.exp(min(nll, 20)), 3),
    "n_tokens": cnt,
    "protocol": "vllm_storage_only_eager",
}
print("ROW", json.dumps(row), flush=True)
with open(out, "a") as f:
    f.write(json.dumps(row) + "\n")
