import json
from pathlib import Path

import pytest

from baseline.exams import Exam
from baseline.student import run_student


def make_items(tmp_path: Path, n_tasks: int = 2) -> Path:
    items = tmp_path / "items" / "test_exam"
    items.mkdir(parents=True)
    tasks = []
    for n in range(1, n_tasks + 1):
        (items / f"task-{n:02d}.png").write_bytes(b"PNG")
        (items / f"task-{n:02d}.txt").write_text(f"text of task {n}")
        tasks.append({"n": n, "pages": [n], "title": f"T{n}", "minutes": 5,
                      "images": [f"task-{n:02d}.png"], "text": f"task-{n:02d}.txt"})
    (items / "formula-sheet-1.png").write_bytes(b"PNG")
    (items / "exam.json").write_text(json.dumps(
        {"exam": "test_exam", "tasks": tasks, "formula_images": ["formula-sheet-1.png"]}))
    return items


def exam_of(tmp_path: Path, items: Path) -> Exam:
    return Exam("test_exam", items, answers_root=tmp_path / "results")


def fake_chat_factory(log):
    def fake_chat(model_id, text, image_paths, temperature=0.2, max_tokens=2000, extra=None):
        log.append((model_id, text, [p.name for p in image_paths], temperature, max_tokens))
        return {"text": "my answer", "tokens_in": 5, "tokens_out": 2, "duration_s": 0.1,
                "finish_reason": "stop"}
    return fake_chat


def test_student_writes_one_json_per_task_and_run(tmp_path):
    items = make_items(tmp_path)
    log = []
    written = run_student(exam_of(tmp_path, items), "gemma4", runs=2, temperature=0.2,
                          chat=fake_chat_factory(log))
    assert len(written) == 4
    one = json.loads((tmp_path / "results" / "gemma4" / "test_exam" / "task-01_run-1.json").read_text())
    assert one["response"] == "my answer"
    assert one["error"] is None
    assert one["finish_reason"] == "stop"
    assert one["max_tokens"] == 4000
    assert one["task"] == 1 and one["run"] == 1
    assert one["model_id"] == "CSCS-Inference/google/gemma-4-31B-it"
    assert "Text of the task page" not in one["prompt"]
    assert one["prompt"].strip().endswith("Give every number with its unit.")
    assert log[0][2] == ["task-01.png", "formula-sheet-1.png"]


def test_student_sends_the_worksheet_after_the_task_pages(tmp_path):
    items = make_items(tmp_path, n_tasks=1)
    manifest = json.loads((items / "exam.json").read_text())
    manifest["tasks"][0]["worksheet_images"] = ["task-01-worksheet-1.png"]
    (items / "task-01-worksheet-1.png").write_bytes(b"PNG")
    (items / "exam.json").write_text(json.dumps(manifest))
    log = []
    run_student(exam_of(tmp_path, items), "gemma4", runs=1, temperature=0.2, chat=fake_chat_factory(log))
    assert log[0][2] == ["task-01.png", "task-01-worksheet-1.png", "formula-sheet-1.png"]


def test_student_sends_the_introduction_page_first(tmp_path):
    items = make_items(tmp_path, n_tasks=1)
    manifest = json.loads((items / "exam.json").read_text())
    (items / "context-1.png").write_bytes(b"PNG")
    (items / "exam.json").write_text(json.dumps({**manifest, "context_images": ["context-1.png"]}))
    log = []
    run_student(exam_of(tmp_path, items), "gemma4", runs=1, temperature=0.2, chat=fake_chat_factory(log))
    assert log[0][2] == ["context-1.png", "task-01.png", "formula-sheet-1.png"]


def test_student_skips_existing_results(tmp_path):
    items = make_items(tmp_path)
    run_student(exam_of(tmp_path, items), "gemma4", runs=1, temperature=0.2,
                chat=fake_chat_factory([]))
    log = []
    written = run_student(exam_of(tmp_path, items), "gemma4", runs=1, temperature=0.2,
                          chat=fake_chat_factory(log))
    assert written == [] and log == []


def test_student_records_error_and_continues(tmp_path):
    items = make_items(tmp_path)

    def failing_chat(model_id, text, image_paths, temperature=0.2, max_tokens=2000, extra=None):
        if image_paths[0].name == "task-01.png":
            raise RuntimeError("HTTP 500: boom")
        return {"text": "fine", "tokens_in": 1, "tokens_out": 1, "duration_s": 0.1,
                "finish_reason": "stop"}

    written = run_student(exam_of(tmp_path, items), "gemma4", runs=1, temperature=0.2,
                          chat=failing_chat)
    assert len(written) == 2
    bad = json.loads((tmp_path / "results" / "gemma4" / "test_exam" / "task-01_run-1.json").read_text())
    assert bad["response"] is None and "boom" in bad["error"]
    good = json.loads((tmp_path / "results" / "gemma4" / "test_exam" / "task-02_run-1.json").read_text())
    assert good["response"] == "fine"


def test_student_treats_empty_response_as_error(tmp_path):
    items = make_items(tmp_path, n_tasks=1)
    empty = lambda *a, **k: {"text": "", "tokens_in": 1, "tokens_out": 8000, "duration_s": 0.1,
                             "finish_reason": "length", "reasoning_tokens": 8000}
    run_student(exam_of(tmp_path, items), "gemma4", runs=1, temperature=0.2, chat=empty)
    out = json.loads((tmp_path / "results" / "gemma4" / "test_exam" / "task-01_run-1.json").read_text())
    assert out["response"] is None and "empty" in out["error"] and "length" in out["error"]
    # the clues stay in the record: the thinking used the whole budget
    assert out["finish_reason"] == "length" and out["tokens_out"] == 8000 and out["reasoning_tokens"] == 8000


def test_student_rejects_unknown_model(tmp_path):
    items = make_items(tmp_path, n_tasks=1)
    with pytest.raises(KeyError, match="nope"):
        run_student(exam_of(tmp_path, items), "nope", runs=1, temperature=0.2,
                    chat=fake_chat_factory([]))


def test_student_redoes_error_and_unreadable_files(tmp_path, capsys):
    items = make_items(tmp_path, n_tasks=3)
    out_dir = tmp_path / "results" / "gemma4" / "test_exam"
    out_dir.mkdir(parents=True)
    (out_dir / "task-01_run-1.json").write_text(json.dumps({"error": "HTTP 500", "response": None}))
    (out_dir / "task-02_run-1.json").write_text('{"model": "gem')
    (out_dir / "task-03_run-1.json").write_text(json.dumps({"error": None, "response": "keep"}))
    log = []
    written = run_student(exam_of(tmp_path, items), "gemma4", runs=1, temperature=0.2,
                          chat=fake_chat_factory(log))
    assert len(written) == 2 and len(log) == 2
    for n in (1, 2):
        rec = json.loads((out_dir / f"task-0{n}_run-1.json").read_text())
        assert rec["error"] is None and rec["response"] == "my answer"
    assert json.loads((out_dir / "task-03_run-1.json").read_text())["response"] == "keep"
    out = capsys.readouterr().out
    assert "redo" in out and "exists" in out


def test_student_forwards_temperature_and_max_tokens(tmp_path):
    items = make_items(tmp_path, n_tasks=1)
    log = []
    run_student(exam_of(tmp_path, items), "gemma4", runs=1, temperature=0.7, max_tokens=123,
                chat=fake_chat_factory(log))
    assert log[0][3] == 0.7 and log[0][4] == 123
    one = json.loads((tmp_path / "results" / "gemma4" / "test_exam" / "task-01_run-1.json").read_text())
    assert one["temperature"] == 0.7 and one["max_tokens"] == 123


def test_student_uses_the_prompt_of_the_exam_course(tmp_path):
    items = make_items(tmp_path, n_tasks=1)
    log = []
    exam = Exam("test_exam", items, answers_root=tmp_path / "results", course="sd34")
    run_student(exam, "gemma4", runs=1, temperature=0.2, chat=fake_chat_factory(log))
    assert "Structural Design III and IV" in log[0][1]
    assert "formula sheet" not in log[0][1]
