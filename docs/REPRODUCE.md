# Reproduction Protocol

Versions used for the paper (record exact versions for your run):
- vLLM >= 0.6.x (kv_cache_dtype + kv_cache_dtype_skip_layers)
- transformers (note: cache layout (B, H_kv, T, D) in new versions)
- PyTorch >= 2.x. HF-level probes run on any recent CUDA; the
  vLLM/FlashInfer **JIT compilation** requires nvcc >= 12.8 (we use
  `CUDA_HOME=/usr/local/cuda-13.0`) because older nvcc rejects
  `--compress-mode=size` (see pitfall 7).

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
7. **FlashInfer JIT cache corruption under concurrency.** Running
   several vLLM instances that JIT-compile into the same
   `~/.cache/flashinfer` corrupts ninja builds. Clear the cache and
   run arms sequentially. A `nvcc fatal: Unknown option
   --compress-mode=size` means the default nvcc is < 12.8; set
   `CUDA_HOME` to a newer toolkit as above.
8. **Legacy remote-code caches.** InternLM2 remote code calls the
   removed `DynamicCache.from_legacy_cache` and uses `.attention`
   (fused `wqkv`, no bias) instead of `.self_attn`. See
   `src/gt_probe_generic.py` for a compatibility shim.

## Mechanistic experiments (exp10, added for the ICML revision)

| Script | Result file | What it establishes |
|---|---|---|
| `bias_surgery.py` | `exp10_bias_surgery.jsonl` | bias necessary, not sufficient (4-point causal matrix) |
| `dose_response.py` | `exp10_dose.csv` | L0 threshold amplifier, 5 seeds |
| `full_gain_matrix.py` | `exp10_fullgain_v2.json` | all 28 layers: L0 214x, others 1.00-1.08x |
| `quant_semantics.py` | `exp10_semantics.jsonl` | INT8 immune, e4m3 cliffs (format, not bit width) |
| `binade_map.py` | `exp10_binade.jsonl` | non-monotonic DC-placement destructiveness (3 orders of magnitude) |
| `dscore_anatomy.py` | `exp10_dscore.jsonl` | common-mode score shift 0.73 (e4m3) vs 0.14 (INT8) |
| `rope_residual.py` | `exp10_rope_residual.jsonl` | centering residual under RoPE (3.5%) |
| `canary_eval.py` / `canary_variants.py` | `exp10_canary_*.json` | FPR/FNR/AUC/latency/overhead of the online detector |
| `backend_runner.py` | `exp10_backend.csv` | same-backend FP8 control |
| `gt_probe_generic.py` | `exp10_gt_generic.jsonl` | GT probes for legacy-cache architectures |
| `gen_binade_fig.py` | (figure) | `figs/binade_map.pdf` |

GSM8K: `exp10_gsm8k_500_inst.csv` (500 questions, bootstrap CIs),
`exp10_gsm8k_cap{2048,4096}.csv` (cap sweep). Held-out screening:
`exp10_heldout_{bias,router}.csv`.

## Cross-checks

- Softmax-invariance: any "repair" that shifts logits by a
  per-row constant must be NLL-neutral up to cache quantization
  noise (used to validate mean-centering).
- Units test: inject Gaussian noise at 5% of per-tensor RMS; layer
  0 of a cliff model amplifies ~216x, layers 1+ are harmless.

## 2026-12-17 增量：预测器重评估（论文 §I.2 / v3.4）

- `src/agsci_task/`：排名协议任务定义（task.md、evaluate.py——四分量评分
  + 交换检验）、机制背景（CONTEXT.md）、基线程序（program_0 = 论文 M）、
  获胜程序（winner/predict.py = coherent logit-error ratio）。
  模型缓存可用 `src/extract_cache.py` 从本地权重重生成（命令在文件头）。
- `src/gt_probe_windows.py`：统一协议窗口探针（--capture 捕获 L0 K 逐通道
  mean/std）；`src/gt_capture_prerope.py`：pre-RoPE 捕获（apply_rotary_pos_emb
  钩子）；`src/analyze_r2.py`：全部重评估分析（三口径对照可复跑）。
- `results/gt_windows*.jsonl`：10 模型 × 4 窗口 GT；`results/kstats/`（14 个
  post-RoPE 捕获）、`results/kstats_pre/`（7 个 pre-RoPE 捕获）。
- 论文数字对账：谱比值 346×=L0/次高（exp7_spectrum_7b.csv）；314×=argmax
  相对 4×p90 判决下限；速度保留 93-116%（tab:skip0 TPOT 对）。
