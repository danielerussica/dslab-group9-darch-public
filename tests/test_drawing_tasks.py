"""Drawing-only test: which tasks, which reference text answer, where the files go."""
import json
from pathlib import Path

from baseline import exams
from drawing import tasks
from metaharness import sets

TEST_SET = {e.name for e in sets.load_set("test")}


def _exam(tmp_path: Path) -> exams.Exam:
    items = tmp_path / "items"
    items.mkdir()
    (items / "t1.txt").write_text("Zeichnen Sie den Kräfteplan.")
    (items / "t2.txt").write_text("Describe the construction site.")
    (items / "t3.txt").write_text("Compute the moment.")
    (items / "exam.json").write_text(json.dumps({"tasks": [
        {"n": 1, "title": "Cable", "minutes": 10, "text": "t1.txt", "images": ["p1.png"], "worksheet_images": []},
        {"n": 2, "title": "Site", "minutes": 10, "text": "t2.txt", "images": ["p2.png"], "worksheet_images": []},
        {"n": 3, "title": "Truss", "minutes": 10, "text": "t3.txt", "images": ["p3.png"],
         "worksheet_images": ["w3-1.png", "w3-2.png"]}]}))
    return exams.Exam("test_exam", items, tmp_path / "solutions", answers_root=tmp_path / "answers",
                      grades_root=tmp_path / "grades")


def _graded(exam, model, run, n, score, text, **extra):
    a = exam.answers_dir(model)
    a.mkdir(parents=True, exist_ok=True)
    (a / f"task-{n:02d}_run-{run}.json").write_text(json.dumps({"response": text, "error": None}))
    g = exam.grades_dir
    g.mkdir(parents=True, exist_ok=True)
    f = g / f"{model}_run-{run}.json"
    rec = json.loads(f.read_text()) if f.exists() else {"model": model, "run": run, "tasks": {}}
    rec["tasks"][str(n)] = {"score": score, "garbage": False, "reason": "SECRET", **extra}
    f.write_text(json.dumps(rec))


def test_drawing_task_by_worksheet_or_drawing_words():
    assert tasks.is_drawing_task({"worksheet_images": ["w.png"]}, "Compute the moment.")
    assert tasks.is_drawing_task({"worksheet_images": []}, "Zeichnen Sie den Kräfteplan.")
    assert not tasks.is_drawing_task({"worksheet_images": []}, "Describe the construction site.")


def test_reference_picks_the_best_then_the_shortest_answer(tmp_path):
    exam = _exam(tmp_path)
    _graded(exam, "glm", 1, 1, 8, "eight points")
    _graded(exam, "glm", 2, 1, 9, "nine points, long answer")
    _graded(exam, "qwen", 1, 1, 9, "nine short")
    ref = tasks.reference(exam, 1)
    assert (ref["model"], ref["run"], ref["score"], ref["text"]) == ("qwen", 1, 9, "nine short")


def test_reference_skips_garbage_flags_and_scores_below_8(tmp_path):
    exam = _exam(tmp_path)
    _graded(exam, "a", 1, 1, 10, "junk", garbage=True)
    _graded(exam, "b", 1, 1, 10, "flagged", flag="copied task text")
    _graded(exam, "c", 1, 1, 7, "close")
    assert tasks.reference(exam, 1) is None


def test_select_keeps_drawing_tasks_with_a_reference(tmp_path):
    exam = _exam(tmp_path)
    for n in (1, 2, 3):
        _graded(exam, "glm", 1, n, 9, f"answer {n}")
    rows = tasks.select(["test_exam"], load=lambda name: exam)
    assert [r["task"] for r in rows] == [1, 3] and "SECRET" not in json.dumps(rows)


def test_canvas_pages_are_the_worksheets_else_the_first_task_page(tmp_path):
    exam = _exam(tmp_path)
    manifest = json.loads((exam.items_dir / "exam.json").read_text())["tasks"]
    assert [p.name for p in tasks.canvas_pages(exam, manifest[2])] == ["w3-1.png", "w3-2.png"]
    assert [p.name for p in tasks.canvas_pages(exam, manifest[0])] == ["p1.png"]


def test_held_out_exams_and_reasons_go_to_data():
    assert tasks.out_dir("2012_winter", "d").parts[-3:] == ("data", "drawing-only", "d")
    assert tasks.out_dir("2016_summer", "d").parts[-3:] == ("results", "drawing-only", "d")
    assert tasks.out_dir("2016_summer", "d", private=True).parts[-3] == "data"


def test_exam_groups_are_disjoint_and_never_touch_the_test_set():
    assert not set(tasks.TUNING_EXAMS) & set(tasks.MEASURE_EXAMS)
    assert not (set(tasks.TUNING_EXAMS) | set(tasks.MEASURE_EXAMS)) & TEST_SET
    assert len(tasks.MEASURE_EXAMS) == 8 and len(tasks.TUNING_EXAMS) == 3
