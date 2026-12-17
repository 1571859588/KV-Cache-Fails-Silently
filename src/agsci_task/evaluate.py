"""Search evaluator for the F12 weight-only FP8-KV-cliff predictor task.

Called by the AI-Scientist-v3 harness as

    python evaluate.py --program_path <program_k>/src/predict.py --results_dir <dir> \
        [--num_replications N] [--profile smoke|search|full]

The candidate is a weight-only predictor: it reads per-channel / per-layer
statistics cached under resources/cache/ (npz + manifest.json) and must write a
JSON object mapping every model name to a finite float risk score (higher =
more predicted FP8-KV damage). The evaluator owns the ground truth (NLL gaps
from a unified probe protocol), all metric machinery, and two legality checks:

  * swap check: two models' cache contents are exchanged and the program is
    re-run; a data-driven predictor's outputs must follow the data.
  * static check: no torch/transformers/network imports.

Score components (higher is better):
  auc                rank AUC, cliff (gap >= 0.5) vs safe, over all models
  spearman_bias      Spearman vs continuous gap over bias-bearing models
  spearman_all       Spearman vs continuous gap over all models
  loo_balanced_acc   leave-one-out threshold transfer (fit on 12, predict 1)
  combined_score     0.25*auc + 0.40*spearman_bias + 0.20*spearman_all
                     + 0.15*loo_balanced_acc
"""

import argparse
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# --- Task settings ---------------------------------------------------------------------

UPSTREAM_SUBDIR: str | None = None
PROGRAM_TIMEOUT_SECONDS = {"smoke": 120, "search": 600, "full": 600}
WORST_SCORE = -1e9
FORBIDDEN_PATTERNS: dict[str, str] = {
    "no_torch": r"\bimport\s+torch\b|\bfrom\s+torch\b",
    "no_transformers": r"\bimport\s+transformers\b|\bfrom\s+transformers\b",
    "no_network": r"\bimport\s+(requests|urllib|socket|http\.client|ftplib)\b|\bfrom\s+(requests|urllib|socket)\b",
}
PROGRAM_LOG_NAME = "stdout.log"
PROGRAM_LOG_TAIL_BYTES = 4 * 1024 * 1024
CONSOLE_ECHO_BUDGET_BYTES = 24 * 1024
CONSOLE_LINE_BYTES = 400
CONSOLE_ECHO_PATTERN = re.compile(r"model|score|auc|spearman|Error|Traceback|Exception|FAIL", re.IGNORECASE)
SECRET_ENV_TOKENS = ("AUTH", "CREDENTIAL", "KEY", "PASSWORD", "PROXY", "SECRET", "TOKEN")
DROPPED_ENV = {"PYTHONPATH", "PYTHONHOME", "SSH_AUTH_SOCK", "TASK_SOURCE_DIR", "DATA_DIR", "AGENTIC_DATA_DIR"}

# Ground truth: full-FP8 minus bf16 NLL gap (nats) under one unified protocol
# (1024-token prefill, all-layer e4m3 in-place cache fake-quant, 256-token
# continuation NLL), measured 2026-11/12 on RTX 4090. Positive = cliff.
GT_GAPS: dict[str, float] = {
    "Qwen2-7B-Instruct": 2.4981,
    "Qwen2.5-7B-Instruct": 2.4077,
    "Qwen2.5-7B-base": 1.9088,
    "DeepSeek-R1-Distill-Qwen-7B": 0.6753,
    "bloom-560m": 0.1559,
    "Qwen2.5-1.5B": 0.1037,
    "Qwen2.5-0.5B": 0.0130,
    "Qwen3-8B": 0.0085,
    "Yi-1.5-6B": 0.0034,
    "Mistral-7B-Instruct-v0.2": 0.0017,
    "Llama-3.1-8B-Instruct": -0.0006,
    "opt-1.3b": -0.0031,
    "Phi-3-mini-4k-instruct": -0.0044,
}
CLIFF_THRESHOLD = 0.5  # gap >= this is a cliff deployment risk
# Cache files whose contents get exchanged in the swap check (a cliff model
# and a safe no-bias model).
SWAP_PAIR = ("Qwen2.5-7B-Instruct", "Llama-3.1-8B-Instruct")
SWAP_TOL = 1e-6  # relative tolerance for swapped-output consistency

W = {"auc": 0.25, "spearman_bias": 0.40, "spearman_all": 0.20, "loo_balanced_acc": 0.15}


class CandidateFailure(Exception):
    """The candidate broke a rule, crashed, or timed out: correct=false, evaluation completed."""


def task_dir() -> Path:
    source = os.environ.get("TASK_SOURCE_DIR", "").strip()
    return Path(source).resolve() if source else Path(__file__).resolve().parent


def code_root_of(entrypoint: Path) -> Path:
    for parent in entrypoint.parents:
        if (parent / "program_spec.toml").is_file():
            return parent / "src"
    raise FileNotFoundError(f"no program_spec.toml above {entrypoint}")


def assemble_work_tree(code_root: Path, work: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv")
    shutil.copytree(code_root, work, ignore=ignore)


def check_static_rules(code_root: Path) -> None:
    for path in sorted(code_root.rglob("*.py")):
        source = path.read_text(encoding="utf-8", errors="replace")
        for rule, pattern in FORBIDDEN_PATTERNS.items():
            if re.search(pattern, source):
                raise CandidateFailure(f"rule {rule}: {path.relative_to(code_root)} matches {pattern!r}")


def program_environment(scratch: Path) -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items()
        if key not in DROPPED_ENV and not any(token in key.upper() for token in SECRET_ENV_TOKENS)
    }
    caches = scratch / "cache"
    home = scratch / "home"
    home.mkdir(exist_ok=True)
    env.update(
        HOME=str(home),
        PYTHONUNBUFFERED="1",
        XDG_CACHE_HOME=str(caches),
    )
    return env


# --- candidate execution ----------------------------------------------------------------

def run_candidate(work: Path, data_dir: Path, out_path: Path, scratch: Path,
                  log_path: Path, timeout: float) -> None:
    """Run predict.py --data_dir --out once; raise CandidateFailure on any problem."""
    command = [sys.executable, "-u", "predict.py",
               "--data_dir", str(data_dir), "--out", str(out_path)]
    env = program_environment(scratch)
    started = time.monotonic()
    with open(log_path, "wb") as log:
        child = subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        echoed = 0
        assert child.stdout is not None
        for raw in child.stdout:
            log.write(raw)
            line = raw.decode("utf-8", errors="replace")
            if echoed < CONSOLE_ECHO_BUDGET_BYTES and CONSOLE_ECHO_PATTERN.search(line):
                line = line.rstrip("\n")[:CONSOLE_LINE_BYTES]
                print(line, flush=True)
                echoed += len(line) + 1
        returncode = child.wait(timeout=max(1.0, timeout - (time.monotonic() - started)))
    if returncode is None:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        raise CandidateFailure(f"timed out after {timeout:.0f} s")
    if returncode != 0:
        raise CandidateFailure(f"program exited with code {returncode}; see {PROGRAM_LOG_NAME}")


def stop_on_signal(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)


# --- metrics (pure python, tie-aware) ---------------------------------------------------

def average_ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return 0.0
    rx, ry = average_ranks(xs), average_ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0 or den_y == 0:
        return 0.0  # constant predictor carries no ranking information
    return num / (den_x * den_y)


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.5
    total, good = 0, 0.0
    for p in pos:
        for n in neg:
            total += 1
            if p > n:
                good += 1.0
            elif p == n:
                good += 0.5
    return good / total


def loo_balanced_accuracy(scores: list[float], labels: list[int]) -> float:
    """Leave-one-out: fit the best balanced-accuracy threshold on n-1 points, predict the held-out."""
    accs = []
    for i in range(len(scores)):
        train = [(scores[j], labels[j]) for j in range(len(scores)) if j != i]
        train_scores = sorted(s for s, _ in train)
        cands = [-math.inf] + [(train_scores[k] + train_scores[k + 1]) / 2.0
                               for k in range(len(train_scores) - 1)] + [math.inf]
        best_thr, best_acc = -math.inf, -1.0
        for thr in cands:
            tp = sum(1 for s, y in train if s >= thr and y == 1)
            fn = sum(1 for s, y in train if s < thr and y == 1)
            tn = sum(1 for s, y in train if s < thr and y == 0)
            fp = sum(1 for s, y in train if s >= thr and y == 0)
            tpr = tp / (tp + fn) if tp + fn else 1.0
            tnr = tn / (tn + fp) if tn + fp else 1.0
            acc = 0.5 * (tpr + tnr)
            if acc > best_acc + 1e-12:  # deterministic: first maximum wins
                best_acc, best_thr = acc, thr
        pred = 1 if scores[i] >= best_thr else 0
        accs.append(1.0 if pred == labels[i] else 0.0)
    return statistics.fmean(accs)


def load_predictions(path: Path) -> dict[str, float]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CandidateFailure(f"unreadable predictions: {exc}") from exc
    if not isinstance(payload, dict):
        raise CandidateFailure("predictions must be a JSON object model->float")
    preds: dict[str, float] = {}
    for name, value in payload.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise CandidateFailure(f"prediction for {name!r} is not a finite number")
        preds[name] = float(value)
    missing = sorted(set(GT_GAPS) - set(preds))
    if missing:
        raise CandidateFailure(f"missing predictions for: {missing}")
    return preds


def has_bias(npz_paths: dict[str, Path]) -> dict[str, bool]:
    """Read b0 from each npz with the lightest possible loader (stdlib zipfile+struct free:
    np.load may be unavailable, so we shell out to nothing — numpy IS a task dependency)."""
    import numpy as np  # evaluator-side only; the task venv installs requirements.txt
    out = {}
    for name, path in npz_paths.items():
        with np.load(path) as data:
            b0 = data["b0"]
            out[name] = bool((b0 != 0).any())
    return out


def score_metrics(preds: dict[str, float], bias_flags: dict[str, bool]) -> dict[str, float]:
    names = sorted(GT_GAPS)
    gaps = [GT_GAPS[n] for n in names]
    scores = [preds[n] for n in names]
    pos = [preds[n] for n in names if GT_GAPS[n] >= CLIFF_THRESHOLD]
    neg = [preds[n] for n in names if GT_GAPS[n] < CLIFF_THRESHOLD]
    bias_names = [n for n in names if bias_flags[n]]
    a = auc(pos, neg)
    sp_bias = spearman([preds[n] for n in bias_names], [GT_GAPS[n] for n in bias_names])
    sp_all = spearman(scores, gaps)
    labels = [1 if g >= CLIFF_THRESHOLD else 0 for g in gaps]
    loo = loo_balanced_accuracy(scores, labels)
    combined = (W["auc"] * a + W["spearman_bias"] * sp_bias +
                W["spearman_all"] * sp_all + W["loo_balanced_acc"] * loo)
    return {"auc": round(a, 6), "spearman_bias": round(sp_bias, 6),
            "spearman_all": round(sp_all, 6), "loo_balanced_acc": round(loo, 6),
            "n_bias_models": len(bias_names), "combined_score": round(combined, 6)}


def evaluate(program_path: Path, results_dir: Path, profile: str, replications: int) -> None:
    code_root = code_root_of(program_path.resolve())
    entrypoint = program_path.resolve()
    if entrypoint.name != "predict.py":
        raise CandidateFailure(f"entrypoint must be predict.py, got {entrypoint.name}")
    cache_src = task_dir() / "resources" / "cache"
    manifest = json.loads((cache_src / "manifest.json").read_text(encoding="utf-8"))
    scratch = Path(tempfile.mkdtemp(prefix="task-eval-"))
    try:
        check_static_rules(code_root)
        metrics_runs = []
        for replication in range(replications):
            work = scratch / f"work_{replication}"
            assemble_work_tree(code_root, work)
            data = scratch / f"data_{replication}"
            shutil.copytree(cache_src, data)
            npz_paths = {name: data / fname for name, fname in manifest.items()}
            # bias flags must be read BEFORE the swap check renames files below
            bias_flags = has_bias(npz_paths)
            log_a = scratch / f"program_{replication}_a.log"
            preds_a_path = scratch / f"preds_{replication}_a.json"
            t0 = time.monotonic()
            run_candidate(work, data, preds_a_path, scratch, log_a,
                          PROGRAM_TIMEOUT_SECONDS[profile])
            preds_a = load_predictions(preds_a_path)

            # swap check: exchange two models' cache contents, re-run, outputs must follow
            name_x, name_y = SWAP_PAIR
            fx, fy = npz_paths[name_x], npz_paths[name_y]
            tmp = data / "_swap_tmp.npz"
            fx.rename(tmp); fy.rename(fx); tmp.rename(fy)
            preds_b_path = scratch / f"preds_{replication}_b.json"
            log_b = scratch / f"program_{replication}_b.log"
            run_candidate(work, data, preds_b_path, scratch, log_b,
                          PROGRAM_TIMEOUT_SECONDS[profile])
            preds_b = load_predictions(preds_b_path)
            for a_name, b_name in ((name_x, name_y), (name_y, name_x)):
                pa, pb = preds_a[b_name], preds_b[a_name]
                if abs(pa - pb) > SWAP_TOL * (1.0 + max(abs(pa), abs(pb))):
                    raise CandidateFailure(
                        f"swap check failed: prediction for {a_name!r} did not follow its data "
                        f"(got {pa!r} vs {pb!r}); predictions must be computed from the cached "
                        "weight statistics, not from model identity or memorized labels")

            metrics = score_metrics(preds_a, bias_flags)
            metrics["wall_seconds"] = round(time.monotonic() - t0, 2)
            metrics_runs.append(metrics)
            for log_name, log in (("a", log_a), ("b", log_b)):
                tail = results_dir / f"stdout_{log_name}.log"
                if log.is_file():
                    tail.write_bytes(log.read_bytes()[-PROGRAM_LOG_TAIL_BYTES:])
        metrics = {key: statistics.fmean(run[key] for run in metrics_runs) for key in metrics_runs[0]}
        metrics["combined_score_std"] = statistics.pstdev(run["combined_score"] for run in metrics_runs)
        metrics["num_replications"] = len(metrics_runs)
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
        (results_dir / "correct.json").write_text(json.dumps({"correct": True}, indent=2), encoding="utf-8")
        print(f"[evaluate] combined_score={metrics['combined_score']:.6g} "
              f"(auc={metrics['auc']:.4f} sp_bias={metrics['spearman_bias']:.4f} "
              f"sp_all={metrics['spearman_all']:.4f} loo={metrics['loo_balanced_acc']:.4f})", flush=True)
    except CandidateFailure as failure:
        print(f"[evaluate] candidate failed: {failure}", file=sys.stderr, flush=True)
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "metrics.json").write_text(
            json.dumps({"combined_score": WORST_SCORE}, indent=2), encoding="utf-8")
        (results_dir / "correct.json").write_text(
            json.dumps({"correct": False, "error": str(failure)[:500]}, indent=2), encoding="utf-8")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--program_path", type=Path, required=True)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--num_replications", type=int, default=int(os.environ.get("NUM_REPLICATIONS", "1")))
    parser.add_argument("--profile", choices=("smoke", "search", "full"), default="search")
    args = parser.parse_args()
    if args.num_replications < 1:
        parser.error("--num_replications must be >= 1")
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop_on_signal)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    evaluate(args.program_path, args.results_dir, args.profile, args.num_replications)
    return 0


if __name__ == "__main__":
    sys.exit(main())
