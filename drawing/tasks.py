"""Drawing-only test: which tasks, which correct text answer each drawer gets, and where files go.

A drawing task has worksheet pages or asks for a drawing in its text. Its reference answer is the best
text answer of the baseline with a score of 8 or more, not garbage and not hand-flagged (on a tie,
the shortest). Only scores and flags are read from the grade files, never the judge's reasons.
"""
import json
import re
from pathlib import Path

from baseline import exams

TUNING_EXAMS = ("2016_summer", "2016_winter", "2014_summer")
MEASURE_EXAMS = ("2010_spring", "2012_winter", "2011_summer", "2010_summer",
                 "sd34_2014_winter", "sd34_2014_summer", "sd34_2015_summer", "sd34_2016_winter")
MIN_SCORE = 8
DRAWING_WORDS = re.compile(
    r"\b(draw|sketch|force diagram|force polygon|funicular|thrust line|zeichne\w*|skizz\w*|grafisch\w*|"
    r"graphisch\w*|kr(ä|ae)ftepl\w*|seilpolygon\w*|seillinie\w*|lageplan\w*|stützlinie\w*)", re.IGNORECASE)


def is_drawing_task(task: dict, task_text: str) -> bool:
    return bool(task.get("worksheet_images")) or bool(DRAWING_WORDS.search(task_text or ""))


def _manifest(exam: exams.Exam) -> list[dict]:
    return json.loads((exam.items_dir / "exam.json").read_text())["tasks"]


def reference(exam: exams.Exam, n: int) -> dict | None:
    """The best correct text answer of task n, or None."""
    best = None
    for f in sorted(exam.grades_dir.glob("*_run-*.json")):
        rec = json.loads(f.read_text())
        g = rec["tasks"].get(str(n))
        if not g or g.get("garbage") or "flag" in g or g["score"] < MIN_SCORE:
            continue
        ans = exam.answers_dir(rec["model"]) / f"task-{n:02d}_run-{rec['run']}.json"
        text = json.loads(ans.read_text()).get("response") if ans.is_file() else None
        if not text:
            continue
        row = {"exam": exam.name, "task": n, "model": rec["model"], "run": rec["run"], "score": g["score"],
               "text": text}
        if best is None or (row["score"], -len(text)) > (best["score"], -len(best["text"])):
            best = row
    return best


def select(exam_names, load=exams.load) -> list[dict]:
    """Every drawing task of these exams that has a reference answer, with its title."""
    rows = []
    for name in exam_names:
        exam = load(name)
        for task in _manifest(exam):
            text = (exam.items_dir / task["text"]).read_text() if task.get("text") else ""
            if is_drawing_task(task, text) and (ref := reference(exam, task["n"])):
                rows.append(ref | {"title": task["title"]})
    return rows


def canvas_pages(exam: exams.Exam, task: dict) -> list[Path]:
    """The pages the drawer draws on: the worksheet pages, else the first task page."""
    names = task.get("worksheet_images") or task["images"][:1]
    return [exam.items_dir / p for p in names]


def out_dir(exam_name: str, date: str, private: bool = False) -> Path:
    """results/drawing-only/<date> for an open exam; data/drawing-only/<date> for a held-out exam or reasons."""
    heldout = exams.spec().get(exam_name, {}).get("heldout", True)
    kind = "data" if private or heldout else "results"
    return exams.REPO / kind / "drawing-only" / date
