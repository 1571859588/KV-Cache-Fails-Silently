# Goal

- Predict how badly storage-only FP8 (e4m3) KV-cache quantization damages a
  checkpoint (unified-probe NLL gap), from cached layer-0 / per-layer
  statistics. **Two data channels are available**: weight statistics (b0,
  s0, qmag0, Wk0, per-layer arrays -- the original setting) and, where
  available, *measured per-channel AC scales* from one short forward
  (k_std_pre / k_mean_pre: pre-RoPE key std/mean; k_std_post: post-RoPE;
  see the task's resources/CONTEXT.md for availability per checkpoint).
  The prior campaign established the weight-only frontier; this v2 task
  asks what beats it, with either channel.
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
    bias-bearing subset (10 of 15 checkpoints -- the hard ranking).
  - `spearman_all`: same over all 15 checkpoints.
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
  - `DIR` contains `manifest.json` (model name → npz file) and the npz caches
    (which now embed the measured-AC arrays where available); read every
    model listed there. Handle models whose measured-AC arrays are absent
    (fall back or impute -- your choice, but stay deterministic).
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

- `beats_baseline`: combined_score > 0.80 (baselines on this 15-checkpoint
  evaluator: ungated M 0.483, gated M 0.772, Bennett 0.739, coherent
  logit-error ratio 0.748, gated M with measured pre-RoPE AC 0.828; the
  evaluation is deterministic).
- `rules_respected`: predictions are deterministic, computed only from the
  cached weight statistics (swap check passes), stdlib + numpy only, no
  per-model constants derived from known outcomes.
- `evidence`: every evaluated candidate produces `metrics.json` and
  `correct.json` via `evaluate.py --program_path ... --results_dir ...`.
