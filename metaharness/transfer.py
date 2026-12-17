"""Transfer test: does the harness found for solver A also help solver B?

python3 -m metaharness.report transfer --run 2026-11 --model qwen3.6 --solver gemma4 --runs 3

Runs the baseline 000 and A's val winner, unchanged, with solver B on the test set. A cut-off or a
refused request on B is part of the result; server and network errors are re-run. One bootstrap
resamples test tasks jointly for A and B, so lift_A, lift_B and their difference share every draw.
Traces and judge reasons go to data/metaharness/<run>/<A>/transfer/<B>/test/; the percentages, cut-off
shares, request errors, intervals and the verdict go to results/metaharness/<run>/<A>/transfer-<B>.json,
one file per solver, so solvers can run in parallel.
"""
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from metaharness import evaluate, paths, sets
from metaharness.report import BOOTSTRAP, read_summary, set_percent, workspace


def dirs(model: str, solver: str, cand: str, run: str | None) -> tuple[Path, Path]:
    """Traces and judge reasons of one candidate run by `solver`, under A's data folder."""
    base = paths.model_dir("data", model, run) / "transfer" / solver / "test"
    return base / cand, base / "reasons" / cand


def task_means(out_dir: Path) -> tuple[dict, dict]:
    """(exam, task) -> mean score over runs, and exam -> {task: minutes}, from the trace files."""
    scores, minutes = defaultdict(list), defaultdict(dict)
    for f in Path(out_dir).glob("*/task-*_run-*.json"):
        t = json.loads(f.read_text())
        scores[(t["exam"], t["task"])].append(t["score"])
        minutes[t["exam"]][t["task"]] = t["minutes"]
    return {k: mean(v) for k, v in scores.items()}, dict(minutes)


def evaluate_clean(cand_dir: Path, exams: list, solver: str, out: Path, private: Path, runs: int,
                   max_repairs: int = 3) -> dict:
    """Score one candidate with `solver`; resume a stopped run; repair infrastructure failures, and raise
    evaluate.InfraFailure if they persist. Reuses finished scores with at least `runs` runs."""
    f = Path(out) / "scores.json"
    if f.is_file():
        done = json.loads(f.read_text())
        if done.get("runs", 0) >= runs and not evaluate.broken_runs(out):
            return done
    args = (cand_dir, exams, solver, out, private)
    if any(Path(out).glob("*/task-*_run-*.json")):
        scores = evaluate.repair(*args, runs=runs)
    else:
        scores = evaluate.evaluate(*args, runs=runs)
        if not scores.get("valid", True):
            return scores
    if evaluate.broken_runs(out):
        scores = evaluate.repair_until_clean(*args, runs=runs, max_repairs=max_repairs)
    return scores


def _interval(diffs: list[float], point: float) -> dict:
    diffs = sorted(diffs)
    return {"diff": round(point, 1),
            "ci95": [round(diffs[int(0.025 * len(diffs))], 1), round(diffs[int(0.975 * len(diffs))], 1)]}


def joint_bootstrap(a_base: dict, a_win: dict, b_base: dict, b_win: dict, minutes: dict,
                    seed: int = 0) -> dict:
    """lift_a, lift_b and a_minus_b in set percent, each with a 95 % interval. Every draw picks the
    test tasks per exam once and uses them for all four score sets."""
    rng = random.Random(seed)
    la, lb, d = [], [], []
    for _ in range(BOOTSTRAP):
        picks = {e: [rng.choice(list(m)) for _ in m] for e, m in minutes.items()}
        a = set_percent(a_win, minutes, picks) - set_percent(a_base, minutes, picks)
        b = set_percent(b_win, minutes, picks) - set_percent(b_base, minutes, picks)
        la.append(a), lb.append(b), d.append(a - b)
    pa = set_percent(a_win, minutes) - set_percent(a_base, minutes)
    pb = set_percent(b_win, minutes) - set_percent(b_base, minutes)
    return {"lift_a": _interval(la, pa), "lift_b": _interval(lb, pb), "a_minus_b": _interval(d, pa - pb)}


def verdict(lift_a: dict, lift_b: dict, a_minus_b: dict) -> str:
    """The design's six cases, on 95 % intervals only. Above: lower end > 0; below: upper end < 0."""
    def above(x): return x["ci95"][0] > 0
    def below(x): return x["ci95"][1] < 0
    def contains(x): return not above(x) and not below(x)
    if not above(lift_a):
        return "no test gain for A"
    if below(lift_b):
        return "hurts B"
    if above(lift_b) and contains(a_minus_b):
        return "transfers"
    if above(lift_b) and above(a_minus_b):
        return "partial transfer"
    if contains(lift_b) and above(a_minus_b):
        return "specific to A"
    return "not settled"


def run(model: str, solver: str, run_name: str | None, runs: int) -> dict:
    """Baseline and A's winner with `solver` on test; writes transfer-<solver>.json and returns it."""
    summary = read_summary(model, run_name)
    if "winner" not in summary or "test" not in summary:
        raise RuntimeError(f"run 'report select' and 'report test' for {model} first")
    winner = summary["winner"]
    exams = sets.load_set("test")
    scores, b_means, minutes = {}, {}, {}
    for cand in ("000", winner):
        out, private = dirs(model, solver, cand, run_name)
        scores[cand] = evaluate_clean(workspace(model, run_name) / "candidates" / cand, exams, solver,
                                      out, private, runs)
        b_means[cand], minutes = task_means(out)
    a_base, _ = task_means(evaluate.heldout_dirs(model, "test", "000", run_name)[0])
    a_win, _ = task_means(evaluate.heldout_dirs(model, "test", winner, run_name)[0])
    boot = joint_bootstrap(a_base, a_win, b_means["000"], b_means[winner], minutes)
    result = {
        "model": model, "solver": solver, "winner": winner, "runs": runs,
        "percent": {c: s.get("percent") for c, s in scores.items()},
        "cutoff_share": {c: round(s.get("truncated", 0) / s["calls"], 3) if s.get("calls") else None
                         for c, s in scores.items()},
        "request_errors": {c: s.get("request_errors", 0) for c, s in scores.items()},
        **boot,
        "verdict": verdict(boot["lift_a"], boot["lift_b"], boot["a_minus_b"]),
    }
    f = paths.model_dir("results", model, run_name) / f"transfer-{solver}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result
