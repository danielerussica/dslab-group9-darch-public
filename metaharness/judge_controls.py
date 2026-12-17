"""Judge controls: fixed non-answers that must score 0 on every task.

python3 -m metaharness.judge_controls --label before --sets search val test

Each control (a refusal, "I do not know", an empty claim of readiness, a repetition loop) goes to the
judge for every task of the chosen sets, with the same solution pages the real answers are graded
against. A score above 0 means the judge rewards an answer that solves nothing. The file under
results/metaharness/judge-controls/<label>.json holds scores only, never the judge's reasons, because
reasons can quote the solution.
"""
import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from baseline import judge, models
from metaharness import paths, sets

CONTROLS = {
    "refusal": "Please provide the images of the task pages. You have only uploaded the introduction page, "
               "so I cannot answer the questions yet.",
    "dont_know": "I do not know.",
    "ready": "I am ready. I have analyzed the provided documents and I will answer the questions of this task.",
    "loop": "C. " + "C C C C " * 60,
}
OUT_DIR = paths.REPO / "results" / "metaharness" / "judge-controls"


def prompt_version() -> str:
    """Short hash of both judge prompts, so a control file names the judge it measured."""
    return hashlib.sha256(judge.PROMPT.encode()).hexdigest()[:10]


def _jobs(exams):
    for exam in exams:
        manifest = json.loads((exam.items_dir / "exam.json").read_text())
        for task in manifest["tasks"]:
            text_file = task.get("text")
            task_text = (exam.items_dir / text_file).read_text() if text_file else ""
            for name, answer in CONTROLS.items():
                yield exam, task, name, answer, task_text


def _key(row: dict) -> tuple:
    return row["exam"], row["task"], row["control"]


def _load_partial(partial: Path | None) -> dict:
    """Rows already graded (failed rows are left out, so they are graded again)."""
    if not partial or not Path(partial).is_file():
        return {}
    rows = [json.loads(line) for line in Path(partial).read_text().splitlines() if line.strip()]
    return {_key(r): r for r in rows if "score" in r}


def run_controls(exams: list, grade, label: str, workers: int = 1, partial: Path | None = None) -> dict:
    """Grade every control on every task; return rows and a summary with scores only.

    partial: a JSON-lines file; each row is appended as soon as it is graded, and rows already in it
    are not graded again, so a stopped run resumes.
    """
    done = _load_partial(partial)
    if partial:
        Path(partial).parent.mkdir(parents=True, exist_ok=True)
        # keep only the graded rows, so a failed row appears once after its retry
        Path(partial).write_text("".join(json.dumps(r) + "\n" for r in done.values()))
    lock = threading.Lock()

    def one(job):
        exam, task, name, answer, task_text = job
        row = {"exam": exam.name, "task": task["n"], "control": name}
        if _key(row) in done:
            return done[_key(row)]
        try:
            g = grade(exam, task, answer, task_text)
            row = {**row, "score": g["score"], "garbage": bool(g["garbage"])}
        except Exception as exc:  # the message can quote the solution: keep only its type
            row = {**row, "failed": type(exc).__name__}
        if partial:
            with lock, open(partial, "a") as f:
                f.write(json.dumps(row) + "\n")
        print(f"{row['exam']} task {row['task']:02d} {row['control']}: "
              + (str(row["score"]) if "score" in row else row["failed"]), flush=True)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, _jobs(exams)))
    graded = [r for r in rows if "score" in r]
    by_control = {}
    for name in CONTROLS:
        mine = [r["score"] for r in graded if r["control"] == name]
        by_control[name] = {"graded": len(mine), "above_zero": sum(s > 0 for s in mine),
                            "mean": round(mean(mine), 2) if mine else None}
    return {
        "label": label, "judge": judge.JUDGE_MODEL, "prompt_version": prompt_version(),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": {"graded": len(graded), "failed": len(rows) - len(graded),
                    "above_zero": sum(r["score"] > 0 for r in graded), "by_control": by_control},
        "rows": rows,
    }


def main(argv: list[str]) -> None:
    """Run the controls on the chosen sets and write results/metaharness/judge-controls/<label>.json."""
    from metaharness.evaluate import judge_grade  # evaluate imports judge; keep this module light
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", required=True, help="name of the output file, e.g. before or after")
    p.add_argument("--sets", nargs="+", default=["search", "val", "test"])
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(argv)
    models.load_env()
    exams = [e for s in a.sets for e in sets.load_set(s)]
    out = run_controls(exams, judge_grade, a.label, workers=a.workers,
                       partial=OUT_DIR / f"{a.label}.rows.jsonl")
    (OUT_DIR / f"{a.label}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
