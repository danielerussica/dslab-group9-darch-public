"""The full ensemble run: every exam, every condition, every run, graded by the baseline judge. Resumable.

Usage: python3 -m ensemble.run_all --runs 3 --workers 8 --judge-workers 3

- One process answers all task runs of all exams and conditions with one pool of workers, so no exam
  waits for another. All run-1 jobs go first, then run 2, then run 3. So a run that stops early still
  has complete runs of both conditions.
- The judge grades a run of an exam and condition as soon as all answers of that run are written, in
  its own pool, while the student keeps going. Gradings of one exam and condition never overlap.
- After a pass, answers with an error and grades that failed are redone in the next pass, after a
  wait, up to --passes passes. Running the command again resumes from the files on disk.
- At the end it writes results/ensemble/leaderboard.{md,csv} and run_stats.json (counts only).
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from baseline import exams, judge, models
from baseline.score import write_leaderboard
from ensemble.conditions import CONDITIONS
from ensemble.student import GRADES, ensemble_exam, pending_jobs

RESULTS = exams.REPO / "results" / "ensemble"
PASS_WAIT_S = 600  # between passes, so a short outage does not use up every pass


def all_exams() -> list[str]:
    return list(exams.spec())


def ungraded_run(condition: str, exam: exams.Exam, run: int) -> int:
    """Tasks of one run of one exam and condition without a grade (missing or failed)."""
    f = exam.grades_dir / f"{condition}_run-{run}.json"
    graded = len(json.loads(f.read_text())["tasks"]) if f.is_file() else 0
    return len(exam.manifest()["tasks"]) - graded


def ungraded(condition: str, exam: exams.Exam, runs: int) -> int:
    """Task runs of one exam and condition without a grade (missing or failed)."""
    return sum(ungraded_run(condition, exam, run) for run in range(1, runs + 1))


def grade(condition: str, exam: exams.Exam, chat, lock=None) -> None:
    """The baseline judge on one exam and condition. It keeps existing grades and retries failed ones.

    grade_student grades every run that has answers. A task whose answer is not written yet goes to
    "failed" without a judge call, and a later call grades it. lock: one per exam and condition, so two
    gradings never write the same grade file at the same time.
    """
    with lock or threading.Lock():
        try:
            judge.grade_student(condition, exam, chat=chat)
        except Exception as exc:  # recorded, never silent; the next pass tries again
            print(f"JUDGE {condition} {exam.name}: {type(exc).__name__}", flush=True)


def one_pass(conditions: list[str], exam_names: list[str], runs: int, workers: int, judge_workers: int,
             max_tokens: int, chat) -> None:
    """Answer every pending task run, and grade each run of an exam and condition once its answers are complete."""
    loaded = {e: ensemble_exam(exams.load(e)) for e in exam_names}
    jobs = [j for c in conditions for e in exam_names for j in pending_jobs(loaded[e], c, runs, max_tokens, chat)]
    left = {(c, e, r): 0 for c in conditions for e in exam_names for r in range(1, runs + 1)}
    for j in jobs:
        left[(j.condition, j.exam, j.run)] += 1
    lock = threading.Lock()
    grade_locks = {(c, e): threading.Lock() for c in conditions for e in exam_names}
    print(f"pass: {len(jobs)} task runs to answer", flush=True)
    with ThreadPoolExecutor(max_workers=judge_workers) as judges:
        def judge_if_needed(c: str, e: str, r: int) -> None:
            if ungraded_run(c, loaded[e], r):
                judges.submit(grade, c, loaded[e], chat, grade_locks[(c, e)])

        for (c, e, r), n in left.items():
            if n == 0:
                judge_if_needed(c, e, r)

        def work(job) -> None:
            try:
                job.run_job()
            except Exception as exc:  # recorded, never silent; the file stays missing and the next pass redoes it
                print(f"STUDENT {job.condition} {job.exam} task {job.task:02d} run {job.run}: "
                      f"{type(exc).__name__}: {exc}", flush=True)
            key = (job.condition, job.exam, job.run)
            with lock:
                left[key] -= 1
                done = left[key] == 0
            if done:
                judge_if_needed(*key)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(work, sorted(jobs, key=lambda j: (j.run, -j.minutes))))
        # leaving the `judges` block waits for every submitted grading


def broken(conditions: list[str], exam_names: list[str], runs: int) -> int:
    """Task runs that still have no good answer or no grade."""
    n = 0
    for e in exam_names:
        exam = ensemble_exam(exams.load(e))
        for c in conditions:
            n += len(pending_jobs(exam, c, runs, chat=None)) + ungraded(c, exam, runs)
    return n


def run_stats(conditions: list[str], exam_names: list[str], runs: int) -> dict:
    """Counts per condition from the answer files: no answer text, so it may go to results/."""
    stats = {}
    for c in conditions:
        s = dict.fromkeys(["task_runs", "answered", "proposal_retries", "proposals_dropped", "proposals_cut_off",
                           "aggregation_retries", "final_cut_off", "calls", "tokens_total"], 0)
        for e in exam_names:
            for f in sorted(ensemble_exam(exams.load(e)).answers_dir(c).glob("task-*_run-*.json")):
                r = json.loads(f.read_text())
                if r["run"] > runs:
                    continue
                s["task_runs"] += 1
                s["answered"] += r["error"] is None
                s["proposal_retries"] += sum(len(p.get("failed_attempts", [])) for p in r["proposals"])
                s["proposals_dropped"] += sum(p["error"] is not None for p in r["proposals"])
                s["proposals_cut_off"] += sum(bool(p.get("truncated")) for p in r["proposals"])
                s["aggregation_retries"] += len(r.get("aggregate_failed_attempts", []))
                s["final_cut_off"] += bool(r.get("truncated"))
                s["calls"] += r["calls"]
                s["tokens_total"] += r["tokens_total"]
        stats[c] = s
    return stats


def run_all(conditions: list[str], exam_names: list[str], runs: int = 3, workers: int = 8,
            judge_workers: int = 3, max_tokens: int = 4000, passes: int = 3, wait_s: float = PASS_WAIT_S,
            chat=models.chat, out_dir: Path = RESULTS, sleep=time.sleep) -> dict:
    """Passes until every task run has an answer and a grade, or `passes` passes are used up."""
    for i in range(passes):
        if i:
            n = broken(conditions, exam_names, runs)
            if not n:
                break
            print(f"{n} task runs still without an answer or a grade; waiting {wait_s:.0f} s", flush=True)
            sleep(wait_s)
        print(f"=== pass {i + 1} of {passes}  {time.strftime('%H:%M:%S')}", flush=True)
        one_pass(conditions, exam_names, runs, workers, judge_workers, max_tokens, chat)
    left = broken(conditions, exam_names, runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_leaderboard(GRADES, out_dir)
    stats = {"runs": runs, "exams": exam_names, "still_broken": left,
             "conditions": run_stats(conditions, exam_names, runs)}
    (out_dir / "run_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"=== done {time.strftime('%H:%M:%S')}: {left} task runs still without an answer or a grade", flush=True)
    return stats


def main(argv: list[str]) -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conditions", nargs="+", default=sorted(CONDITIONS), choices=sorted(CONDITIONS))
    p.add_argument("--exams", nargs="+", default=all_exams(), choices=all_exams())
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--workers", type=int, default=8, help="task runs answered at the same time")
    p.add_argument("--judge-workers", type=int, default=3, help="runs of exams graded at the same time")
    p.add_argument("--max-tokens", type=int, default=4000)
    p.add_argument("--passes", type=int, default=3)
    a = p.parse_args(argv)
    models.load_env()
    run_all(a.conditions, a.exams, a.runs, a.workers, a.judge_workers, a.max_tokens, a.passes)


if __name__ == "__main__":
    main(sys.argv[1:])
