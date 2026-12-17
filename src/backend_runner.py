import os, sys, time, csv
import torch
from vllm import LLM, SamplingParams


def main():
    arm, model, out = sys.argv[1], sys.argv[2], sys.argv[3]
    kv = {"bf16_fa": "auto", "bf16_fi": "auto", "fp8_fi": "fp8"}[arm]
    WT = ("/home/yuntaonie/yuntaonie/nyt/gpu-infra/topics/topicF12/"
          "exps/exp2/src/wikitext_long.txt")
    T = open(WT).read()
    prompts = [T[:12000]] * 8
    kw = {}
    if arm == "fp8_fi":
        kw["kv_cache_dtype_skip_layers"] = []
    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.90,
              max_model_len=16384, enable_prefix_caching=False,
              kv_cache_dtype=kv, **kw)
    sp = SamplingParams(max_tokens=66, min_tokens=66, ignore_eos=True,
                        temperature=0.0)
    llm.generate(prompts, sp)
    t0 = time.perf_counter()
    out_ = llm.generate(prompts, sp)
    wall = time.perf_counter() - t0
    n = sum(len(o.outputs[0].token_ids) for o in out_) / len(out_)
    tpot = wall / n * 1e3
    print(f"[{arm}] TPOT(b8,12K) = {tpot:.2f} ms", flush=True)
    with open(out, "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["arm", "tpot_ms", "n_seq", "ctx"])
        w.writerow([arm, f"{tpot:.2f}", 8, 12000])
    del llm
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
