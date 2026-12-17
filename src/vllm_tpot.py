#!/usr/bin/env python3
"""Decode TPOT for vLLM auto vs fp8_e4m3 KV cache.

Times max_tokens=1 (prefill-dominated) and max_tokens=M (prefill+decode)
on the same batch; the difference isolates decode, so TPOT is robust to
prefill differences between KV dtypes.

Usage: python vllm_tpot.py <model> <auto|fp8_e4m3> <out.jsonl> [B] [L] [M]
"""
import json, sys, time
from vllm import LLM, SamplingParams

model, kv, out = sys.argv[1], sys.argv[2], sys.argv[3]
B = int(sys.argv[4]) if len(sys.argv) > 4 else 8
L = int(sys.argv[5]) if len(sys.argv) > 5 else 512
M = int(sys.argv[6]) if len(sys.argv) > 6 else 128

llm = LLM(
    model=model,
    kv_cache_dtype=("auto" if kv in ("bf16", "auto") else kv),
    gpu_memory_utilization=0.85,
    max_model_len=L + M + 64,
    max_num_seqs=B,
    disable_log_stats=True,
)
tok = llm.get_tokenizer()
text = open("/mnt/public/nyt1/sci/kv_cache/corpus.txt", encoding="utf-8").read()
ids = tok(text, return_tensors="pt").input_ids[0].tolist()
prompts = [{"prompt_token_ids": ids[i * L:(i + 1) * L]} for i in range(B)]

def timed(mt):
    sp = SamplingParams(max_tokens=mt, temperature=0.0, ignore_eos=True)
    t0 = time.perf_counter()
    o = llm.generate(prompts, sp)
    dt = time.perf_counter() - t0
    n = sum(len(r.outputs[0].token_ids) for r in o)
    return dt, n

# warmup (captures CUDA graphs / compiles kernels for this shape)
timed(8)
t1, _ = timed(1)
t2, n2 = timed(M)
decode = max(t2 - t1, 1e-9)
row = {
    "model": model.rstrip("/").split("/")[-1],
    "kv": kv,
    "batch": B, "prompt_len": L, "gen_len": M,
    "prefill_s": round(t1, 3),
    "total_s": round(t2, 3),
    "tpot_ms": round(decode / (M - 1) * 1000, 3),
    "decode_tok_per_s": round(B * (M - 1) / decode, 1),
    "protocol": "vllm_storage_only_cudagraph",
}
print("ROW", json.dumps(row), flush=True)
with open(out, "a") as f:
    f.write(json.dumps(row) + "\n")
