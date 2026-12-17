"""Baseline student: one model, one call per task, no harness.

Usage: python3 -m baseline.student --model gemma4 --exam 2016_summer --runs 3 --temperature 0.2
Answers go to data/baseline/answers/<model>/<exam>/task-NN_run-R.json.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from baseline import exams, models

PROMPT_FILE = Path(__file__).resolve().parent / "prompt.txt"


def build_prompt(course: str = "sd12") -> str:
    """Return the instruction text sent with every task of the course (prompt.txt for sd12)."""
    return (PROMPT_FILE.parent / exams.courses()[course]["prompt"]).read_text()


def answer_one(chat, model_id: str, prompt: str, images: list[Path], temperature: float,
               max_tokens: int = 4000, extra: dict | None = None) -> dict:
    """Ask the model one task. Returns the reply fields, or an error string in place of a reply.

    An empty reply is an error, but it keeps the token counts and finish reason: they show
    whether hidden reasoning used up the token budget.
    """
    try:
        reply = chat(model_id, prompt, images, temperature=temperature, max_tokens=max_tokens,
                     extra=extra)
    except Exception as exc:  # recorded, never silent
        return {"response": None, "tokens_in": None, "tokens_out": None,
                "duration_s": None, "finish_reason": None, "error": f"{type(exc).__name__}: {exc}"}
    if not reply["text"].strip():
        return {**reply, "response": None,
                "error": f"RuntimeError: empty response (finish_reason {reply.get('finish_reason')})"}
    return {**reply, "response": reply["text"], "error": None}


def is_done(path: Path) -> bool:
    """True only if the file holds a readable record with no error."""
    try:
        return json.loads(path.read_text())["error"] is None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run_student(exam: exams.Exam, model: str, runs: int, temperature: float,
                max_tokens: int = 4000, chat=models.chat) -> list[Path]:
    """Answer every task of one exam, `runs` times, writing one JSON file per task and run.

    exam:         a rendered exam; each task sends the exam's introduction page if it has one,
                  the task pages, the task's worksheet pages, then the formula sheet if it has one.
                  exam.course picks the prompt file.
                  Answers go to exam.answers_dir(model)/task-NN_run-R.json
    model:        short name, a key of models.MODELS; also picks models.OPTIONS
    runs:         how many answers per task
    temperature:  sampling temperature for every call
    max_tokens:   answer length cap; models.OPTIONS may override it
    chat:         the API call; tests pass a fake
    Skips files that already hold a good answer. Returns the files written.
    """
    items_dir = Path(exam.items_dir)
    model_id = models.MODELS[model]
    extra = models.OPTIONS.get(model, {})
    manifest = exam.manifest()
    out_dir = exam.answers_dir(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    context = [items_dir / name for name in manifest.get("context_images", [])]
    formula = [items_dir / name for name in manifest["formula_images"]]

    written = []
    for task in manifest["tasks"]:
        for run in range(1, runs + 1):
            out = out_dir / f"task-{task['n']:02d}_run-{run}.json"
            if is_done(out):
                print(f"task {task['n']:02d} run {run}: exists")
                continue
            if out.exists():
                print(f"task {task['n']:02d} run {run}: redo")
            prompt = build_prompt(exam.course)
            images = context + [items_dir / name for name in task["images"] + task.get("worksheet_images", [])] \
                + formula
            result = answer_one(chat, model_id, prompt, images, temperature, max_tokens, extra)
            record = {
                "model": model, "model_id": model_id, "exam": exam.name,
                "task": task["n"], "title": task["title"], "run": run,
                "temperature": temperature, "max_tokens": extra.get("max_tokens", max_tokens),
                "options": extra,
                "prompt": prompt, "images": [p.name for p in images],
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                **{k: result[k] for k in
                   ("response", "tokens_in", "tokens_out", "duration_s", "finish_reason", "error")},
                "image_format": result.get("image_format"),  # "jpeg" after an HTTP 413, else "png"
                "reasoning_tokens": result.get("reasoning_tokens"),  # hidden thinking, part of tokens_out
            }
            out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
            written.append(out)
            status = "error " + result["error"] if result["error"] else \
                f"ok  {result['tokens_out']} tokens  {result['duration_s']} s"
            print(f"task {task['n']:02d} run {run}: {status}")
    return written


def main(argv: list[str]) -> None:
    """Command line entry point: run the baseline student for one model and exam."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(models.MODELS))
    parser.add_argument("--exam", required=True, choices=sorted(exams.spec()))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=4000)
    args = parser.parse_args(argv)
    models.load_env()
    written = run_student(exams.load(args.exam), args.model, args.runs, args.temperature, args.max_tokens)
    print(f"wrote {len(written)} files")


if __name__ == "__main__":
    main(sys.argv[1:])
