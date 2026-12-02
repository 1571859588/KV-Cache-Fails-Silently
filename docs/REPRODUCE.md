# Reproduction Protocol

Versions used for the paper (record exact versions for your run):
- vLLM >= 0.6.x (kv_cache_dtype + kv_cache_dtype_skip_layers)
- transformers (note: cache layout (B, H_kv, T, D) in new versions)
- PyTorch >= 2.x, CUDA 13.0 runtime on sm_89

## Measurement protocol

1. **Probe PPL**: wikitext-103-long contiguous chunks, teacher
   forcing; chunk 1 builds the cache, chunk 2 is evaluated. Clone
   the cache for any capture-only pass (see pitfall below).
2. **Serving PPL**: vLLM offline generate, greedy, 32K context,
   teacher-forced continuation on prefix (exp4/exp6 scripts).
3. **TPOT**: `--tpot-batch` decode loop over a prefilled cache,
   3K/32K contexts, batch 1/4/16/32/64/128; 3 warmup + 30 measured
   steps; report median.
4. **Application suites**: NIAH (needle haystack), RAG passage
   retrieval (answers are "Paragraph N" labels — beware template
   mismatch, see pitfalls), GSM8K (100 test items, greedy,
   max_tokens cap recorded as a failure signature).
5. **Scanner**: one forward per (layer-skip) configuration at 2K
   context; total ≈ 5 min on one 4090.

## Known pitfalls (each cost us real time — do not repeat)

1. **Cache mutation leaks targets.** A capture pass with
   `use_cache=True` appends new K/V; a later "clean" pass will
   attend to target-derived entries and report impossibly low PPL
   (we saw PPL 1.2 vs BF16 4.9). Fix: clone the DynamicCache for
   capture passes.
2. **Template mismatch zeroes an application suite.** Passage
   retrieval scored ~0 on ALL arms because the answer format was a
   label alias, not a content match. Validate that the BF16 arm
   scores sanity-high before interpreting FP8 deltas.
3. **Silent flag no-op.** Mistral SWA accepts the FP8 KV dtype and
   ignores it. Compare raw cache bytes across arms, not logs.
4. **Cache layout migration.** transformers ≥ 4.5x stores keys as
   (B, H_kv, T, D). Permute before per-head statistics; naive
   flatten-and-mean over the wrong axes silently corrupts DC/AC
   numbers.
5. **Preemption, not dequant.** At high batch on 24 GiB cards,
   FP8's "regression" was KV-pool overflow recompute; confirmed by
   48 GiB card showing no regression. Check vLLM preemption logs.
6. **Eager vs graph.** SGLang CUDA-graph capture fails on SM89;
   eager mode erases the FP8 decode gain. Attribute gains to the
   fused+graph path only.

## Cross-checks

- Softmax-invariance: any "repair" that shifts logits by a
  per-row constant must be NLL-neutral up to cache quantization
  noise (used to validate mean-centering).
- Units test: inject Gaussian noise at 5% of per-tensor RMS; layer
  0 of a cliff model amplifies ~216x, layers 1+ are harmless.
