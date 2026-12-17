"""Ensemble student: several open models propose an answer, one model aggregates them (Mixture-of-Agents).

Usage: python3 -m ensemble.student --condition mixed-moa --exam 2016_summer --runs 3
Answers go to data/ensemble/answers/<condition>/<exam>/task-NN_run-R.json, in the same format as a
baseline answer, so baseline.judge grades them unchanged. Each file also keeps every proposal.
"""
import argparse
import dataclasses
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from baseline import exams, models
from baseline.student import answer_one, build_prompt, is_done
from ensemble.conditions import CONDITIONS, check

ANSWERS = exams.DATA / "ensemble" / "answers"
GRADES = exams.DATA / "ensemble" / "grades"
AGGREGATE_FILE = Path(__file__).resolve().parent / "aggregate.txt"
CALL_FIELDS = ("response", "error", "tokens_in", "tokens_out", "reasoning_tokens", "duration_s", "finish_reason")
PROPOSAL_ATTEMPTS = 3  # a failed proposal is retried, so every condition keeps three proposals where it can
AGGREGATE_ATTEMPTS = 3  # a failed aggregation is retried with the same proposals, so no task is lost to it
TRUNCATED_NOTE = " (cut off at the length limit; it may be incomplete)"


def ensemble_exam(exam: exams.Exam) -> exams.Exam:
    """The same exam, with answers and grades in data/ensemble/ instead of data/baseline/."""
    return dataclasses.replace(exam, answers_root=ANSWERS, grades_root=GRADES)


def call(chat, model: str, prompt: str, images: list[Path], temperature: float, max_tokens: int) -> dict:
    """One call to one model with its own options, through baseline.student.answer_one.

    truncated: the reply has text but ended at the token cap, so it may be incomplete.
    (A reply with no text at all is an error, not a truncated answer.)
    """
    extra = models.OPTIONS.get(model, {})
    result = answer_one(chat, models.MODELS[model], prompt, images, temperature, max_tokens, extra)
    out = {"model": model, "temperature": temperature, **{k: result.get(k) for k in CALL_FIELDS}}
    out["truncated"] = out["error"] is None and out["finish_reason"] == "length"
    return out


def aggregate_prompt(course: str, proposals: list[dict]) -> str:
    """The aggregator text: instructions, then the proposals as Answer A, B, C. No model names.

    proposals: {"response", "truncated"}; a truncated one is labelled as cut off.
    """
    answers = "\n\n".join(
        f"=== ANSWER {chr(ord('A') + i)}{TRUNCATED_NOTE if p['truncated'] else ''} ===\n{p['response'].strip()}"
        for i, p in enumerate(proposals))
    return AGGREGATE_FILE.read_text().format(course=course, n=len(proposals), answers=answers + "\n=== END ===")


def answer_task(chat, condition: dict, course: str, prompt: str, images: list[Path], max_tokens: int) -> dict:
    """The proposals (in parallel) and the aggregation for one task.

    A failed proposal is retried up to PROPOSAL_ATTEMPTS times in all; its earlier attempts are kept in
    "failed_attempts". A proposal that fails every attempt is dropped. A failed aggregation is retried up
    to AGGREGATE_ATTEMPTS times in all, with the same proposals and the same prompt; every attempt is kept.
    """
    proposers = condition["proposers"]

    def propose(model: str) -> dict:
        tries = []
        for _ in range(PROPOSAL_ATTEMPTS):
            tries.append(call(chat, model, prompt, images, condition["proposer_temperature"], max_tokens))
            if tries[-1]["error"] is None:
                break
        return {**tries[-1], "failed_attempts": tries[:-1]}

    with ThreadPoolExecutor(max_workers=len(proposers)) as pool:
        proposals = list(pool.map(propose, proposers))
    good = [p for p in proposals if p["error"] is None]
    attempts = []
    if not good:
        final = {"model": condition["aggregator"], "temperature": condition["aggregator_temperature"],
                 **dict.fromkeys(CALL_FIELDS), "error": "RuntimeError: every proposal failed", "truncated": False}
        agg_prompt = None
    else:
        agg_prompt = aggregate_prompt(course, good)
        for _ in range(AGGREGATE_ATTEMPTS):
            final = call(chat, condition["aggregator"], agg_prompt, images,
                         condition["aggregator_temperature"], max_tokens)
            attempts.append(final)
            if final["error"] is None:
                break
    made = [*(a for p in proposals for a in p["failed_attempts"]), *proposals, *attempts]
    return {"proposals": proposals, "final": final, "aggregate_prompt": agg_prompt,
            "aggregate_attempts": attempts, "calls": len(made),
            "tokens_total": sum((c["tokens_in"] or 0) + (c["tokens_out"] or 0) for c in made)}


@dataclasses.dataclass(frozen=True)
class Job:
    """One task run of one condition. run_job() answers it and writes its file."""
    condition: str
    exam: str
    task: int
    run: int
    minutes: int
    out: Path
    run_job: object  # () -> Path


def pending_jobs(exam: exams.Exam, condition: str, runs: int, max_tokens: int = 4000,
                 chat=models.chat) -> list[Job]:
    """The task runs of one exam and condition that have no good answer file yet.

    exam:       a rendered exam; the answers go to exam.answers_dir(condition), so pass
                ensemble_exam(...) for the real folders. The images are sent in the baseline order:
                introduction page, task pages, worksheet pages, formula sheet.
    condition:  a key of conditions.CONDITIONS
    max_tokens: answer length cap per call; models.OPTIONS may override it per model
    chat:       the API call; tests pass a fake
    """
    check()
    cond = CONDITIONS[condition]
    items_dir = Path(exam.items_dir)
    manifest = exam.manifest()
    out_dir = exam.answers_dir(condition)
    out_dir.mkdir(parents=True, exist_ok=True)
    context = [items_dir / name for name in manifest.get("context_images", [])]
    formula = [items_dir / name for name in manifest["formula_images"]]
    course = exams.courses()[exam.course]["name"]
    prompt = build_prompt(exam.course)

    def one(job) -> Path:
        task, run, out = job
        images = context + [items_dir / name for name in task["images"] + task.get("worksheet_images", [])] \
            + formula
        r = answer_task(chat, cond, course, prompt, images, max_tokens)
        final = r["final"]
        record = {
            "model": condition, "condition": condition, "exam": exam.name,
            "task": task["n"], "title": task["title"], "run": run,
            "proposers": cond["proposers"], "aggregator": cond["aggregator"],
            "proposer_temperature": cond["proposer_temperature"],
            "aggregator_temperature": cond["aggregator_temperature"], "max_tokens": max_tokens,
            "prompt": prompt, "images": [p.name for p in images],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            # The fields of a baseline answer, taken from the aggregator call: baseline.judge reads these.
            **{k: final[k] for k in CALL_FIELDS},
            "truncated": final["truncated"],  # the final answer itself ended at the token cap
            "proposals": r["proposals"], "aggregate_prompt": r["aggregate_prompt"],
            # Earlier failed attempts only: the last attempt is the final answer above.
            "aggregate_failed_attempts": r["aggregate_attempts"][:-1],
            "calls": r["calls"], "tokens_total": r["tokens_total"],
        }
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        failed = sum(p["error"] is not None for p in r["proposals"])
        retried = sum(len(p["failed_attempts"]) for p in r["proposals"])
        cut = sum(p["truncated"] for p in r["proposals"])
        retries = max(0, len(r["aggregate_attempts"]) - 1)
        status = "error " + final["error"] if final["error"] else \
            f"ok  {final['tokens_out']} tokens  {r['tokens_total']} total" + ("  CUT OFF" if final["truncated"] else "")
        notes = [f"{retried} proposal retry(ies)"] * bool(retried) + [f"{failed} proposal(s) dropped"] * bool(failed) \
            + [f"{cut} proposal(s) cut off"] * bool(cut) + [f"{retries} aggregation retry(ies)"] * bool(retries)
        print(f"{condition} {exam.name} task {task['n']:02d} run {run}: {status}"
              + (f"  ({', '.join(notes)})" if notes else ""), flush=True)
        return out

    jobs = []
    for task in manifest["tasks"]:
        for run in range(1, runs + 1):
            out = out_dir / f"task-{task['n']:02d}_run-{run}.json"
            if is_done(out):
                continue
            jobs.append(Job(condition, exam.name, task["n"], run, task["minutes"], out,
                            (lambda job=(task, run, out): one(job))))
    return jobs


def run_jobs(jobs: list[Job], workers: int = 1) -> list[Path]:
    """Answer the jobs with `workers` task runs at the same time. Returns the files written.

    Order: all run-1 jobs first, then run 2, then run 3, and within a run the longest tasks first.
    So a run that is stopped early still has complete runs, and a slow task does not trail at the end.
    The order does not change any answer.
    """
    jobs = sorted(jobs, key=lambda j: (j.run, -j.minutes))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        written = list(pool.map(lambda j: j.run_job(), jobs))
    return sorted(written)


def run_ensemble(exam: exams.Exam, condition: str, runs: int, max_tokens: int = 4000,
                 chat=models.chat, workers: int = 1) -> list[Path]:
    """Answer every task of one exam, `runs` times, with one ensemble condition (see pending_jobs).

    workers: task runs answered at the same time (each also runs its proposals in parallel)
    Skips files that already hold a good answer. Returns the files written.
    """
    return run_jobs(pending_jobs(exam, condition, runs, max_tokens, chat), workers)


def main(argv: list[str]) -> None:
    """Command line entry point: run one ensemble condition on one exam."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    parser.add_argument("--exam", required=True, choices=sorted(exams.spec()))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=4,
                        help="task runs at the same time; 429s slow every worker down together")
    args = parser.parse_args(argv)
    models.load_env()
    written = run_ensemble(ensemble_exam(exams.load(args.exam)), args.condition, args.runs, args.max_tokens,
                           workers=args.workers)
    print(f"wrote {len(written)} files")


if __name__ == "__main__":
    main(sys.argv[1:])
