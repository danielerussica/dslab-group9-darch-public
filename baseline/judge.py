"""Open-model judge: grades one answer against the official solution pages, on the Swiss AI endpoint only.

The judge is an open model. Grade the answers of one baseline student:
python3 -m baseline.judge --model gemma4 --exam 2010_spring
Grades go to data/baseline/grades/<exam>/<model>_run-R.json, which baseline.score reads.
Prints scores only, never reasons, because reasons quote the solution.
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from baseline import exams, models

JUDGE_MODEL = "qwen3.5"
PROMPT = """You grade one answer from the ETH exam "{course}".
Below is the task "{title}" as the students saw it (text extracted from the task pages, without drawings),
then the official solution of this task. The attached images are the official solution pages: they hold
the force diagrams and drawings, read them. Then comes the student's answer.

Rules:
- Score 0 to 10, an integer: the share of the task the student solved correctly.
  Weight each sub-question by its points if the solution shows points, else weight them equally.
- A number counts as correct within 10 % of the official value, because graphic methods are imprecise.
  A correct method with a wrong result gets at most half the credit of that sub-question.
- garbage is true only for repetition loops, random scripts or an answer with no task content; score 0 then.
- Verbosity earns nothing. Confidence earns nothing. Only content that matches the official solution.
- A statement earns credit only when it answers a sub-question of this task as the solution states it. A true statement that the solution does not ask for earns nothing.
- A text description of a drawing counts when it would let a draughtsman reproduce the correct figure.

=== TASK ===
{task_text}

=== OFFICIAL SOLUTION (text of the attached solution pages) ===
{solution_text}

=== STUDENT ANSWER ===
{answer}

=== END ===
Reply with one JSON object on the last line and nothing after it:
{{"score": <0-10>, "garbage": <true|false>, "reason": "<one sentence: what was right, what was wrong>"}}
"""
PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()[:8]  # which rules produced a grade


def parse_grade(text: str) -> dict:
    """The last JSON object with a score in the judge reply, score clamped to 0..10."""
    chunks = re.findall(r"\{[^{}]*\}", text)
    for chunk in reversed([c for c in chunks if '"score"' in c] or chunks):
        try:
            g = json.loads(chunk)
        except ValueError:
            continue
        if "score" in g:
            return {"score": max(0, min(10, int(g["score"]))), "garbage": bool(g.get("garbage")),
                    "reason": str(g.get("reason", ""))}
    raise ValueError(f"no grade in judge reply: {text[-200:]!r}")


def grade(task: dict, answer: str | None, ref: dict, chat=models.chat,
          model: str = JUDGE_MODEL, task_text: str = "", course: str = "Structural Design I and II") -> dict:
    """Score one answer 0..10. Tries twice if the reply has no readable grade.

    ref: {"images": [solution PNGs], "text": solution text}, as Exam.reference returns it.
    course: the course name in the prompt, from exams.courses().
    """
    if not answer or not answer.strip():
        return {"score": 0, "garbage": False, "reason": "no answer"}
    prompt = PROMPT.format(course=course, title=task["title"], task_text=task_text, solution_text=ref["text"], answer=answer)
    extra = models.OPTIONS.get(model, {})
    for attempt in (1, 2):
        # The retry only runs when the first reply had no grade, usually because it was cut off.
        reply = chat(models.MODELS[model], prompt, list(ref["images"]), temperature=0.0,
                     max_tokens=2000 * attempt, extra=extra)
        try:
            return parse_grade(reply["text"])
        except ValueError:
            if attempt == 2:
                raise


def grade_student(student: str, exam: exams.Exam, chat=models.chat) -> list[Path]:
    """Grade every answer of one student on one exam, one grade file per run.

    Answers are read from exam.answers_dir(student)/task-NN_run-R.json.
    Grades go to exam.grades_dir/<student>_run-R.json, which baseline.score reads.
    Grades already in a file are kept. An answer that failed or a judge call that failed goes to
    "failed" instead of scoring 0, and the next call tries it again. Returns the grade files.
    """
    manifest = exam.manifest()
    exam.reference(manifest["tasks"][0])  # fail now, not on every task, if the solutions are not rendered
    answer_dir = exam.answers_dir(student)
    course = exams.courses()[exam.course]["name"]
    runs = sorted({int(f.stem.split("_run-")[1]) for f in answer_dir.glob("task-*_run-*.json")})
    if not runs:
        raise FileNotFoundError(f"no answers in {answer_dir}")
    out_dir = exam.grades_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for run in runs:
        out = out_dir / f"{student}_run-{run}.json"
        record = json.loads(out.read_text()) if out.exists() else {
            "model": student, "run": run, "judge": JUDGE_MODEL, "prompt_sha": PROMPT_SHA,
            "date": datetime.now(timezone.utc).date().isoformat(), "tasks": {}}
        record["failed"] = {}
        for task in manifest["tasks"]:
            n = str(task["n"])
            label = f"{student} run {run} task {task['n']:02d}"
            if n in record["tasks"]:
                print(f"{label}: exists")
                continue
            try:
                done = json.loads((answer_dir / f"task-{task['n']:02d}_run-{run}.json").read_text())
                if done["error"]:
                    raise RuntimeError(f"the student call failed: {done['error']}")
                task_text = (exam.items_dir / task["text"]).read_text()
                g = grade(task, done["response"], exam.reference(task), chat=chat, task_text=task_text,
                          course=course)
                record["tasks"][n] = g
                print(f"{label}: {g['score']:>2}/10" + ("  garbage" if g["garbage"] else ""), flush=True)
            except Exception as exc:  # recorded, never silent
                record["failed"][n] = f"{type(exc).__name__}: {exc}"
                print(f"{label}: FAILED {type(exc).__name__}", flush=True)  # the message may quote the solution
            out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        written.append(out)
    return written


def main(argv: list[str]) -> None:
    """Command line entry point: grade the answers of one student on one exam."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="short model name of the student whose answers to grade")
    p.add_argument("--exam", required=True, choices=sorted(exams.spec()))
    a = p.parse_args(argv)
    models.load_env()
    written = grade_student(a.model, exams.load(a.exam))
    print(f"wrote {len(written)} grade files to {exams.load(a.exam).grades_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
