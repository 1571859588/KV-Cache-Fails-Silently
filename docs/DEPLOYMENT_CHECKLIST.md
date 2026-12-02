# Deployment Checklist: FP8 KV-Cache on Consumer GPUs

Print-and-follow operator checklist distilled from the paper.

## 0. Before enabling FP8 KV-Cache

- [ ] Run `bias_bias_stats.py`: does layer 0 carry a large
      `k_proj.bias` (norm > 100)? If no (Qwen3/Llama/Gemma/Mistral),
      FP8 is safe → enable and skip to step 4.
- [ ] If yes (Qwen2/2.5 family), run `router_sensitivity.py`: is
      layer-0 attention effective rank above the model's median?
- [ ] Bias + high routing rank → **high risk**: run the full
      5-minute AutoSkip scan for the ground-truth verdict.

## 1. Enable with repair

- [ ] vLLM: `kv_cache_dtype="fp8_e4m3",
      kv_cache_dtype_skip_layers=[0]` (or the layer AutoSkip flags).
- [ ] Budget 3.4–6.25% KV-capacity loss (or ~1.7% if your engine
      supports key-only protection — the damage is keys-only).
- [ ] Verify the flag actually engaged: dump 16 bytes of the cache
      and check the byte pattern differs from BF16 (catches the
      Mistral-SWA silent no-op class).

## 2. Capacity check (speed attribution)

- [ ] Compute KV bytes per token × batch × context vs KV pool.
- [ ] If the FP8-freed memory is NOT converted into more batch, do
      not expect FP8 speedups at low batch (bandwidth-bound only).
- [ ] Watch for preemption logs: nonlinear TPOT growth at high
      batch is pool overflow + recompute, not dequant cost.

## 3. Online monitoring

- [ ] Alert on mean generation length pinned at max_tokens
      (the "infinite thinking" canary — GSM8K damage mode).
- [ ] Optional: sliding-window NLL drift monitor
      (`online_canary.py` prototype).

## 4. Known traps

| Architecture | Status | Action |
|---|---|---|
| Qwen2/2.5 (7B scale) | cliff | skip layer 0 (mandatory) |
| Qwen2.5-3B | mild | skip layer 0 (cheap insurance) |
| Qwen3 / Llama / Gemma-2 / Mistral | safe | FP8 direct |
| Mistral (SWA) | flag no-op | BF16 KV or verify bytes |
| DeepSeek-V2 (MLA) | kernel fails on SM89 | BF16 KV |
| Qwen2.5-14B-AWQ | safe | FP8 direct |

## 5. Topology

- [ ] 7B-class on 8-card PCIe node: TP ceiling is 4 (28 heads do
      not divide by 8); use TP4×DP2 for throughput.
- [ ] Expect FP8-KV decode gain to dilute with TP (−5.2% at TP1 →
      −3.9% at TP4 on PCIe); allocate freed memory to batch, not
      wider TP.
