# AutoSkip Artifact: FP8 KV-Cache Safety Audit for Consumer GPUs

Companion artifact for *"When It Pays, When It Breaks: A
Measurement-Driven Decision Framework for FP8 KV-Cache Serving on
Consumer GPUs"*.

This artifact does **not** propose a new KV compression algorithm.
It audits the FP8 KV-Cache path that production engines (vLLM,
SGLang) already ship, explains where its speed comes from, exposes a
silent-failure cliff on specific model families, and provides a
5-minute diagnostic with a one-line repair.

## Contents

```
src/
  autoskip_scan.py        # AutoSkip: per-layer sensitivity scan (5 min/GPU)
  bias_bias_stats.py      # Factor-1 screen: k_proj bias / DC-AC / SQNR per layer
  router_sensitivity.py   # Factor-2 screen: layer-0 attention entropy / effective rank
  online_canary.py        # Runtime NLL-drift + length-cap canary (prototype)
  centering_probe.py      # Mean-centering causal ablation (softmax-invariant fix)
  kv_component_probe.py   # K/V split ablation + Hadamard (QuaRot-style) probe
docs/
  DEPLOYMENT_CHECKLIST.md # Operator decision checklist
  REPRODUCE.md            # Measurement protocol + known pitfalls
results/
  *.csv                   # All tables in the paper (regenerable)
```

## Quick start

```bash
pip install -r requirements.txt
# 1) Zero-GPU pre-screen (weights only, seconds)
python src/bias_bias_stats.py --model Qwen/Qwen2.5-7B-Instruct --out bias.csv
# 2) Five-minute verdict (one forward pass per context length)
python src/autoskip_scan.py --model Qwen/Qwen2.5-7B-Instruct --out scan.csv
# 3) If verdict = "skip layer 0", enable in vLLM:
#    kv_cache_dtype="fp8_e4m3",
#    kv_cache_dtype_skip_layers=[0]
```

## Decision rule (AutoSkip)

For each layer, the scanner computes the probe-PPL delta between
full FP8 and FP8-with-that-layer-kept-BF16. Let `d_i` be the delta
at layer `i` and `p90` the 90th percentile over layers. Verdict:

- `argmax(d_i) > 4 * p90` → skip that layer (usually layer 0)
- otherwise → full FP8 is safe

Cross-checked on 11 model/scale points in 5 families; the three
failing points (Qwen2.5-7B, Qwen2-7B, R1-Distill-Qwen-7B) are
exactly the ones the rule flags.

## Two-factor pre-screen (no scan needed)

1. `||k_proj.bias||` at layer 0 large (Qwen2/2.5 family: 245–634;
   Qwen3/Llama/Gemma-2/Mistral: absent)
2. Layer-0 attention effective rank **above** the model's median
   layer (amplifier present)

Both → high risk. Either alone → safe. Verified: 3B has bias but
ratio 0.7 (no amplifier); Llama has amplifier-like routing but no
bias; the three cliff models have both.

## Known pitfalls (documented measurement bugs)

- **Silent no-op flag**: Mistral (SWA) accepts the FP8 KV flag and
  silently ignores it (all three arms bit-identical). DeepSeek-V2
  (MLA) fails kernel launch on SM89. Always verify cache bytes,
  not just engine logs.
- **Preemption masquerading as dequant cost**: high-batch FP8
  "regression" on 24 GiB cards was KV-pool overflow + recompute;
  isolated by a 48 GiB comparison.
- **Probe leakage**: a two-pass probe that reuses a mutable KV cache
  will leak targets into the second pass (PPL improbably *below*
  BF16). Clone the cache for any capture pass.
- **New transformers cache layout**: keys are `(B, H_kv, T, D)`;
  older scripts assuming `(B, T, H_kv*D)` will compute wrong
  statistics.

## Hardware

All serving numbers: RTX 4090 (sm_89), vLLM (see REPRODUCE.md for
versions). Probes (fake-quantization) are hardware-independent
plain-PyTorch casts; the cliff reproduces identically on
BF16-weighted and AWQ-weighted variants, and we expect it on any
hardware honoring e4m3 storage semantics — re-run the 5-minute
scan on new silicon before trusting a cross-hardware "safe"
verdict.

## License

MIT
