"""Re-grade stored answers with the current judge, into a new folder. The original traces stay as they are.

python3 -m metaharness.rejudge --src data/metaharness/2026-11/qwen3.6 --dst data/metaharness/2026-11-rejudged/qwen3.6

Every trace (<src>/**/task-NN_run-R.json) is copied to the same path under <dst> with the new score,
garbage flag and judge_error; the old score is kept as old_score. Reasons are never stored. A trace
already graded in <dst> is skipped, so a stopped run resumes.
"""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from baseline import judge
from metaharness import sets


def _exams() -> dict:
    return {e.name: e for s in ("search", "val", "test") for e in sets.load_set(s)}


def _task(exam, n: int) -> tuple[dict, str]:
    manifest = json.loads((exam.items_dir / "exam.json").read_text())
    task = next(t for t in manifest["tasks"] if t["n"] == n)
    text = (exam.items_dir / task["text"]).read_text() if task.get("text") else ""
    return task, text


def answer_files(src: Path, parts: list[str]) -> list[Path]:
    """Stored answer traces under src/<part>, never the private reasons folders."""
    return sorted(f for part in parts for f in (src / part).rglob("task-*_run-*.json")
                  if "reasons" not in f.relative_to(src).parts)


def rejudge_one(src_file: Path, src: Path, dst: Path, exams: dict, grade) -> dict:
    """Grade one stored answer again and write it under dst. Returns {path, old, new} or {path, failed}."""
    out = dst / src_file.relative_to(src)
    if out.is_file() and "judge_error" in (prev := json.loads(out.read_text())) and not prev["judge_error"]:
        return {"path": str(out), "old": prev.get("old_score"), "new": prev["score"], "skipped": True}
    trace = json.loads(src_file.read_text())
    exam = exams[trace["exam"]]
    task, text = _task(exam, trace["task"])
    new = {**trace, "old_score": trace["score"], "judge": judge.JUDGE_MODEL}
    try:
        g = grade(exam, task, trace.get("answer"), text)
        new.update(score=g["score"], garbage=bool(g["garbage"]), judge_error=None)
    except Exception as exc:  # the message can quote the solution: keep only its type
        new.update(score=0, garbage=False, judge_error=type(exc).__name__)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(new, indent=1))
    return {"path": str(out), "old": trace["score"], "new": new["score"], "failed": new["judge_error"]}


def main(argv: list[str]) -> None:
    from metaharness.evaluate import judge_grade
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--parts", nargs="+", default=["test", "transfer", "val"])
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    files = answer_files(a.src, a.parts)
    exams, lock, done = _exams(), threading.Lock(), [0]
    print(f"{len(files)} answers to re-judge with {judge.JUDGE_MODEL}", flush=True)

    def one(f):
        r = rejudge_one(f, a.src, a.dst, exams, judge_grade)
        with lock:
            done[0] += 1
            print(f"{done[0]}/{len(files)} {f.relative_to(a.src)}: {r.get('old')} -> {r.get('new')}"
                  + (f" FAILED {r['failed']}" if r.get("failed") else ""), flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(one, files))


if __name__ == "__main__":
    main(sys.argv[1:])
