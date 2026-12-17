"""Run one candidate harness on every task of a set of exams, grade each answer, write traces and scores.

Usage: python3 -m metaharness.evaluate <candidate dir> --model qwen3.6 --set val --runs 3
Writes <out>/<exam>/task-NN_run-R.json (every model call, the answer, the score) and <out>/scores.json.
Judge reasons quote the solution, so they go to <private>/ under data/ and never into the workspace
the proposer reads. data/ is tracked in the private repo since commit fecd74e; the proposer is kept
out of it by its permissions, not by git.
"""
import argparse
import json
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from baseline import judge, models
from baseline.score import exam_score
from metaharness import candidate, paths, sets


def run_task(module, ctx: candidate.Context) -> tuple[str | None, str | None]:
    """The harness answer for one task, or the error that stopped it."""
    try:
        return str(module.answer(ctx)), None
    except Exception as exc:  # recorded, never silent
        return None, "".join(traceback.format_exception_only(type(exc), exc)).strip()


def judge_grade(exam: sets.Exam, task: dict, answer: str | None, task_text: str) -> dict:
    """The default grader: the open judge against the exam's solution pages."""
    if not answer or not answer.strip():
        return {"score": 0, "garbage": False, "reason": "no answer"}
    return judge.grade(task, answer, exam.reference(task), task_text=task_text)


def _one(job, module, chat, model, grade, out_dir, private_dir, max_calls):
    exam, manifest, task, run = job
    ctx = candidate.Context(chat, model, exam.items_dir, task, manifest, max_calls)
    answer, error = run_task(module, ctx)
    try:
        g, judge_error = grade(exam, task, answer, ctx.task_text), None
    except Exception as exc:
        # The message can quote the judge's reply, and so the solution: only its head goes into the
        # trace the proposer reads, the whole of it into the private reasons file.
        detail = f"{type(exc).__name__}: {exc}"
        g = {"score": 0, "garbage": False, "reason": "", "judge_error": detail}
        judge_error = f"{type(exc).__name__}: {str(exc).split(':')[0]}"
    name = f"task-{task['n']:02d}_run-{run}.json"
    trace = {"exam": exam.name, "task": task["n"], "title": task["title"], "minutes": task["minutes"],
             "run": run, "answer": answer, "error": error, "score": g["score"], "garbage": g["garbage"],
             "judge_error": judge_error, "calls": ctx.calls}
    (out_dir / exam.name / name).write_text(json.dumps(trace, indent=2, ensure_ascii=False))
    (private_dir / exam.name / name).write_text(json.dumps(g, indent=2, ensure_ascii=False))
    print(f"  {exam.name} task {task['n']:02d} run {run}: {g['score']:>2}/10  {len(ctx.calls)} calls"
          + (f"  ERROR {error.splitlines()[-1]}" if error else "")
          + (f"  JUDGE ERROR {judge_error[:80]}" if judge_error else ""), flush=True)
    return trace


def summarize(name: str, model: str, runs: int, traces: list[dict], minutes: dict) -> dict:
    """Exam percent per exam and run, set percent = mean over exams, plus calls, tokens, errors.

    minutes: exam -> {task: minutes}.
    """
    per_exam = {}
    for exam, mins in minutes.items():
        mine = [t for t in traces if t["exam"] == exam]
        per_run = [exam_score({t["task"]: t["score"] for t in mine if t["run"] == r}, mins)
                   for r in range(1, runs + 1)]
        per_exam[exam] = {"percent": round(mean(per_run), 1), "percent_per_run": per_run,
                          "per_task": {n: round(mean(t["score"] for t in mine if t["task"] == n), 1)
                                       for n in mins}}
    per_run = [round(mean(e["percent_per_run"][r] for e in per_exam.values()), 1) for r in range(runs)]
    calls = [c for t in traces for c in t["calls"]]
    return {
        "candidate": name, "model": model, "valid": True, "runs": runs,
        "percent": round(mean(per_run), 1), "percent_per_run": per_run, "per_exam": per_exam,
        "calls": len(calls),
        "tokens_in": sum(c.get("tokens_in") or 0 for c in calls),
        "tokens_out": sum(c.get("tokens_out") or 0 for c in calls),
        "truncated": sum(c.get("finish_reason") == "length" for c in calls),
        "harness_errors": sum(t["error"] is not None for t in traces),
        "request_errors": sum(bool(REQUEST_ERROR.search(c.get("error") or "")) for c in calls),
        "judge_errors": sum(t["judge_error"] is not None for t in traces),
        "garbage": sum(bool(t["garbage"]) for t in traces),
    }


def evaluate(cand_dir: Path, exams: list[sets.Exam], model: str, out_dir: Path, private_dir: Path,
             runs: int = 3, workers: int = 6, chat=models.chat, grade=judge_grade,
             max_calls: int = candidate.MAX_CALLS) -> dict:
    """Score one candidate on every task, exam and run. Returns and writes <out_dir>/scores.json.

    grade: (exam, task, answer, task_text) -> {"score", "garbage", "reason"}.
    """
    cand_dir, out_dir = Path(cand_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = candidate.check_source((cand_dir / "harness.py").read_text())
    if problems:
        scores = {"candidate": cand_dir.name, "model": model, "valid": False, "problems": problems}
        (out_dir / "scores.json").write_text(json.dumps(scores, indent=2))
        print(f"candidate {cand_dir.name} invalid: {problems}")
        return scores
    module = candidate.load(cand_dir / "harness.py")
    jobs, minutes = [], {}
    for exam in exams:
        manifest = json.loads((exam.items_dir / "exam.json").read_text())
        minutes[exam.name] = {t["n"]: t["minutes"] for t in manifest["tasks"]}
        (out_dir / exam.name).mkdir(parents=True, exist_ok=True)
        (Path(private_dir) / exam.name).mkdir(parents=True, exist_ok=True)
        jobs += [(exam, manifest, t, r) for r in range(1, runs + 1) for t in manifest["tasks"]]
    # Longest tasks first, so the slow ones do not trail at the end.
    jobs.sort(key=lambda j: -j[2]["minutes"])
    work = partial(_one, module=module, chat=chat, model=model, grade=grade, out_dir=out_dir,
                   private_dir=Path(private_dir), max_calls=max_calls)
    print(f"candidate {cand_dir.name}: {len(jobs)} task runs on {[e.name for e in exams]}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        traces = list(pool.map(work, jobs))
    scores = summarize(cand_dir.name, model, runs, traces, minutes)
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2))
    print(f"candidate {cand_dir.name}: {scores['percent']} % (runs {scores['percent_per_run']})", flush=True)
    return scores


# Errors without an HTTP status that come from the network or a broken server reply.
INFRA_ERRORS = ("Timeout", "ConnectionError", "NameResolution", "ChunkedEncodingError", "JSONDecodeError",
                "no choices")
HTTP_STATUS = re.compile(r"HTTP (\d{3})")
REQUEST_ERROR = re.compile(r"HTTP 4(?!29)\d\d")  # the request itself was refused: part of the result
REPAIR_WAIT_S = 600  # between repair rounds, so a short outage does not use up every round


class InfraFailure(RuntimeError):
    """Task runs are still hit by server or network errors after every repair round."""


def _infra(error: str | None) -> bool:
    """With an HTTP status, only 429 and 5xx are infrastructure; without one, the network markers."""
    error = error or ""
    m = HTTP_STATUS.search(error)
    if m:
        return m.group(1) == "429" or m.group(1).startswith("5")
    return any(mark in error for mark in INFRA_ERRORS)


def needs_redo(trace: dict) -> bool:
    """A task run hurt by the infrastructure: the judge failed, or a model call hit a rate limit,
    a server error (5xx) or the network. A refused request (HTTP 4xx but 429) is a result, not this."""
    return trace["judge_error"] is not None or any(_infra(c.get("error")) for c in trace["calls"])


def repair(cand_dir: Path, exams: list[sets.Exam], model: str, out_dir: Path, private_dir: Path,
           runs: int = 3, workers: int = 6, chat=models.chat, grade=judge_grade,
           max_calls: int = candidate.MAX_CALLS) -> dict:
    """Re-run only missing task runs and those needs_redo flags, then rescore from the files on disk."""
    cand_dir, out_dir = Path(cand_dir), Path(out_dir)
    module = candidate.load(cand_dir / "harness.py")
    jobs, minutes = [], {}
    for exam in exams:
        manifest = json.loads((exam.items_dir / "exam.json").read_text())
        minutes[exam.name] = {t["n"]: t["minutes"] for t in manifest["tasks"]}
        (out_dir / exam.name).mkdir(parents=True, exist_ok=True)
        (Path(private_dir) / exam.name).mkdir(parents=True, exist_ok=True)
        for t in manifest["tasks"]:
            for r in range(1, runs + 1):
                f = out_dir / exam.name / f"task-{t['n']:02d}_run-{r}.json"
                if not f.is_file() or needs_redo(json.loads(f.read_text())):
                    jobs.append((exam, manifest, t, r))
    print(f"candidate {cand_dir.name}: repairing {len(jobs)} task runs", flush=True)
    work = partial(_one, module=module, chat=chat, model=model, grade=grade, out_dir=out_dir,
                   private_dir=Path(private_dir), max_calls=max_calls)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, jobs))
    traces = [json.loads(f.read_text()) for e in minutes for f in sorted((out_dir / e).glob("task-*_run-*.json"))]
    scores = summarize(cand_dir.name, model, runs, traces, minutes)
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2))
    print(f"candidate {cand_dir.name}: {scores['percent']} % (runs {scores['percent_per_run']})", flush=True)
    return scores


def broken_runs(out_dir: Path) -> int:
    """Trace files under out_dir that needs_redo flags."""
    return sum(needs_redo(json.loads(f.read_text())) for f in Path(out_dir).glob("*/task-*_run-*.json"))


def repair_until_clean(cand_dir: Path, exams: list[sets.Exam], model: str, out_dir: Path, private_dir: Path,
                       runs: int = 3, workers: int = 6, chat=models.chat, grade=judge_grade,
                       max_calls: int = candidate.MAX_CALLS, max_repairs: int = 3,
                       wait_s: float = REPAIR_WAIT_S, sleep=time.sleep) -> dict:
    """Repair until no trace needs a redo: the first round at once, then wait_s before each further one.

    Raises InfraFailure if task runs are still broken after max_repairs rounds, so a server or network
    error never stays in the scores as a 0. Running the same command again resumes from the trace files.
    """
    scores = None
    for i in range(max_repairs):
        if not broken_runs(out_dir):
            break
        if i:
            print(f"candidate {Path(cand_dir).name}: {broken_runs(out_dir)} task runs still broken; "
                  f"waiting {wait_s:.0f} s", flush=True)
            sleep(wait_s)
        scores = repair(cand_dir, exams, model, out_dir, private_dir, runs=runs, workers=workers, chat=chat,
                        grade=grade, max_calls=max_calls)
    n = broken_runs(out_dir)
    if n:
        raise InfraFailure(f"candidate {Path(cand_dir).name}: {n} task runs still hit by server or network "
                           f"errors after {max_repairs} repairs; run the command again to resume")
    return scores if scores is not None else json.loads((Path(out_dir) / "scores.json").read_text())


def heldout_dirs(model: str, set_name: str, cand_name: str, run: str | None = None) -> tuple[Path, Path]:
    """Traces and reasons of val and test runs live in data/, outside the workspace the proposer reads."""
    base = paths.model_dir("data", model, run) / set_name
    return base / cand_name, base / "reasons" / cand_name


def main(argv: list[str]) -> None:
    """Command line entry point: score one candidate folder on one set."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path, help="folder with harness.py")
    p.add_argument("--model", required=True, choices=sorted(models.MODELS))
    p.add_argument("--set", required=True, choices=["search", "val", "test"])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-calls", type=int, default=candidate.MAX_CALLS)
    p.add_argument("--run", default=None, help="run name; folders go one level down, e.g. 2026-11")
    a = p.parse_args(argv)
    models.load_env()
    out, private = heldout_dirs(a.model, a.set, a.candidate.name, a.run)
    evaluate(a.candidate, sets.load_set(a.set), a.model, out, private, a.runs, a.workers,
             max_calls=a.max_calls)


if __name__ == "__main__":
    main(sys.argv[1:])
