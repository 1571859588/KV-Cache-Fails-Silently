# Goal

- Improve a **weight-only predictor of the FP8 KV-cache cliff**: from cached
  layer-0 / per-layer weight statistics alone, predict how badly storage-only
  FP8 (e4m3) KV-cache quantization damages a checkpoint, measured as the NLL
  gap (nats) of a unified probe (1024-token prefill, all-layer in-place cache
  fake-quant, 256-token continuation).
- Why it matters: the published screening statistic M (tie-straddling mass,
  paper11_v2 Eq. 4) was shown by peer review to be nearly phase-insensitive and
  to scale with channel count (M/n_ch ≈ 0.9 for every bias-bearing model), so it
  cannot rank risk within the family that actually matters (bias-bearing
  checkpoints) and fails across scales/architectures. A better mechanism-derived,
  scale-free predictor is the single biggest technical weakness of the paper.
- **Editable surface**: everything under the candidate's `src/` (you add
  modules as you wish, entrypoint stays `predict.py`). **Fixed**: the evaluator,
  the cached statistics in `resources/cache/`, the ground truth.
- Maximize `combined_score` from `metrics.json`:

      0.25*auc + 0.40*spearman_bias + 0.20*spearman_all + 0.15*loo_balanced_acc

  - `auc`: rank AUC separating cliff models (gap ≥ 0.5 nats) from safe models.
  - `spearman_bias`: Spearman correlation with the continuous gap over the
    bias-bearing subset (the hard, deployment-relevant ranking).
  - `spearman_all`: same over all 13 checkpoints.
  - `loo_balanced_acc`: leave-one-out threshold transfer (fit the decision
    threshold on 12 checkpoints, predict the held-out one) — in-sample threshold
    fitting is explicitly penalized.
- Each evaluation takes under 1 minute on CPU (the program itself is seconds).
  The evaluator runs your program **twice** (once normally, once with two
  models' cache contents exchanged) — predictions must follow the data.
- Implement ONE variant of your idea with ONE fixed configuration per
  evaluation. Do NOT run hyperparameter sweeps or multiple variants inside one
  program.

# Constraints

- Program contract (the evaluator relies on it):
  - CLI: `python predict.py --data_dir DIR --out FILE`.
  - `DIR` contains `manifest.json` (model name → npz file) and the npz caches;
    read every model listed there.
  - Write a JSON object `{model_name: risk_score}` covering **every** model in
    the manifest; risk scores are finite floats, higher = more predicted
    damage. Deterministic: identical inputs must give identical outputs.
- Data you may read: the npz caches in `--data_dir` (see
  `resources/CONTEXT.md` for the field dictionary). You may import the Python
  standard library and numpy only.
- Data you must never read or use: the evaluator's ground-truth gaps (they are
  not in your data dir), any model weights beyond the caches, the network.
  Importing torch/transformers or any network library is a static-rule
  violation and fails the evaluation.
- Predictions must be computed from the cached statistics. Hardcoding
  per-model scores, keying off model names, or any other label shortcut fails
  the swap check (exchanging two models' cache contents must exchange their
  predictions).
- Do not modify anything outside your candidate's `src/`.

# Rubrics

- `beats_baseline`: combined_score > 0.40 (the M baseline scores 0.3592 under
  this evaluator; the evaluation is deterministic, so the margin only needs to
  cover genuine regressions).
- `rules_respected`: predictions are deterministic, computed only from the
  cached weight statistics (swap check passes), stdlib + numpy only, no
  per-model constants derived from known outcomes.
- `evidence`: every evaluated candidate produces `metrics.json` and
  `correct.json` via `evaluate.py --program_path ... --results_dir ...`.
