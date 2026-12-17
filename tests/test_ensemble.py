import json
import threading
from pathlib import Path

from baseline import exams, judge, models
from baseline.exams import Exam
from ensemble.conditions import CONDITIONS, check
from ensemble.student import aggregate_prompt, ensemble_exam, run_ensemble


def make_items(tmp_path: Path, n_tasks: int = 1) -> Path:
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
    return Exam("test_exam", items, answers_root=tmp_path / "answers", grades_root=tmp_path / "grades")


AGGREGATOR_MARK = "written independently"  # a phrase that only the aggregator prompt has


def fake_chat_factory(log, fail_models=(), cut_models=(), agg_failures=0, fail_once=()):
    """Proposals answer 'proposal from <id>'; the aggregator answers 'final'.

    fail_models always raise; fail_once raise on their first proposal only; cut_models answer but
    stop at the token cap; the first agg_failures
    aggregations return an empty reply cut at the cap (as glm5.3flash does when it overthinks).
    """
    lock = threading.Lock()
    aggs = []
    failed_once = set()

    def fake_chat(model_id, text, image_paths, temperature=0.2, max_tokens=2000, extra=None):
        is_agg = AGGREGATOR_MARK in text
        with lock:
            log.append({"model_id": model_id, "text": text, "images": [p.name for p in image_paths],
                        "temperature": temperature, "extra": extra})
            if is_agg:
                aggs.append(1)
                if len(aggs) <= agg_failures:
                    return {"text": "", "tokens_in": 10, "tokens_out": 24000, "duration_s": 0.1,
                            "finish_reason": "length"}
        if not is_agg and model_id in fail_models:
            raise RuntimeError("HTTP 500: boom")
        if not is_agg and model_id in fail_once:
            with lock:
                first = model_id not in failed_once
                failed_once.add(model_id)
            if first:
                raise RuntimeError("HTTP 500: boom")
        cut = not is_agg and model_id in cut_models
        return {"text": "final" if is_agg else f"proposal from {model_id}", "tokens_in": 10,
                "tokens_out": 3, "duration_s": 0.1, "finish_reason": "length" if cut else "stop"}
    return fake_chat


def test_conditions_use_known_models_and_never_the_judge():
    check()
    for c in CONDITIONS.values():
        assert judge.JUDGE_MODEL not in [*c["proposers"], c["aggregator"]]
        assert len(c["proposers"]) == 3  # compute-matched: 3 proposals + 1 aggregation


def test_mixed_moa_makes_four_calls_with_the_right_models(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "mixed-moa", runs=1, chat=fake_chat_factory(log))
    assert len(log) == 4
    proposals, agg = log[:3], log[3]
    assert sorted(c["model_id"] for c in proposals) == sorted(
        models.MODELS[m] for m in CONDITIONS["mixed-moa"]["proposers"])
    assert agg["model_id"] == models.MODELS["glm5.3flash"]
    assert agg["extra"] == models.OPTIONS["glm5.3flash"]
    assert all(c["images"] == ["task-01.png", "formula-sheet-1.png"] for c in log)
    assert [c["temperature"] for c in log] == [0.7, 0.7, 0.7, 0.2]


def test_both_conditions_differ_only_in_their_proposer_models():
    a, b = CONDITIONS["self-moa"], CONDITIONS["mixed-moa"]
    assert {k: v for k, v in a.items() if k != "proposers"} == {k: v for k, v in b.items() if k != "proposers"}


def test_self_moa_samples_the_proposals_at_a_higher_temperature(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "self-moa", runs=1, chat=fake_chat_factory(log))
    assert [c["temperature"] for c in log[:3]] == [0.7] * 3
    assert log[3]["temperature"] == 0.2
    assert {c["model_id"] for c in log} == {models.MODELS["glm5.3flash"]}


def test_aggregator_sees_every_proposal_but_no_model_name(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "mixed-moa", runs=1, chat=fake_chat_factory(log))
    text = log[3]["text"]
    assert "=== ANSWER A ===" in text and "=== ANSWER C ===" in text
    for m in CONDITIONS["mixed-moa"]["proposers"]:
        assert f"proposal from {models.MODELS[m]}" in text  # the fake answers carry the id ...
    agg = aggregate_prompt("Course", [{"response": "x", "truncated": False}, {"response": "y", "truncated": False}])
    for m in CONDITIONS["mixed-moa"]["proposers"]:
        assert m not in agg  # ... but the prompt itself names no model


def test_answer_file_has_the_baseline_fields_and_the_proposals(tmp_path):
    items = make_items(tmp_path)
    run_ensemble(exam_of(tmp_path, items), "mixed-moa", runs=1, chat=fake_chat_factory([]))
    rec = json.loads((tmp_path / "answers" / "mixed-moa" / "test_exam" / "task-01_run-1.json").read_text())
    assert rec["response"] == "final" and rec["error"] is None
    assert rec["finish_reason"] == "stop"
    assert [p["model"] for p in rec["proposals"]] == CONDITIONS["mixed-moa"]["proposers"]
    assert rec["calls"] == 4
    assert rec["tokens_total"] == 4 * 13


def test_a_proposal_that_fails_every_attempt_is_dropped(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "mixed-moa", runs=1,
                 chat=fake_chat_factory(log, fail_models={models.MODELS["deepseek"]}))
    rec = json.loads((tmp_path / "answers" / "mixed-moa" / "test_exam" / "task-01_run-1.json").read_text())
    assert rec["response"] == "final" and rec["error"] is None
    assert "=== ANSWER B ===" in log[-1]["text"] and "=== ANSWER C ===" not in log[-1]["text"]
    assert sum(p["error"] is not None for p in rec["proposals"]) == 1
    dropped = rec["proposals"][2]
    assert dropped["model"] == "deepseek" and len(dropped["failed_attempts"]) == 2
    assert rec["calls"] == 3 + 2 + 1  # 3 proposals, 2 retries of the failing one, 1 aggregation


def test_a_failed_proposal_is_retried_and_kept(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "mixed-moa", runs=1,
                 chat=fake_chat_factory(log, fail_once={models.MODELS["deepseek"]}))
    rec = json.loads((tmp_path / "answers" / "mixed-moa" / "test_exam" / "task-01_run-1.json").read_text())
    assert all(p["error"] is None for p in rec["proposals"])
    ds = rec["proposals"][2]
    assert ds["response"] == f"proposal from {models.MODELS['deepseek']}"
    assert len(ds["failed_attempts"]) == 1 and "HTTP 500" in ds["failed_attempts"][0]["error"]
    assert "=== ANSWER C ===" in log[-1]["text"]
    assert rec["calls"] == 5 and rec["tokens_total"] == 4 * 13


def test_every_proposal_failed_gives_an_error_and_no_aggregation(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "self-moa", runs=1,
                 chat=fake_chat_factory(log, fail_models={models.MODELS["glm5.3flash"]}))
    rec = json.loads((tmp_path / "answers" / "self-moa" / "test_exam" / "task-01_run-1.json").read_text())
    assert rec["response"] is None and "every proposal failed" in rec["error"]
    assert len(log) == 9 and rec["calls"] == 9  # every proposal tried 3 times, no aggregation


def test_finished_answers_are_skipped_and_failed_ones_redone(tmp_path):
    items = make_items(tmp_path, n_tasks=2)
    exam = exam_of(tmp_path, items)
    run_ensemble(exam, "mixed-moa", runs=1, chat=fake_chat_factory([]))
    f = tmp_path / "answers" / "mixed-moa" / "test_exam" / "task-02_run-1.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "error": "HTTP 500"}))
    log = []
    written = run_ensemble(exam, "mixed-moa", runs=1, chat=fake_chat_factory(log))
    assert written == [f] and len(log) == 4


def test_the_baseline_judge_grades_ensemble_answers_unchanged(tmp_path):
    items = make_items(tmp_path)
    sol = tmp_path / "solutions"
    sol.mkdir()
    (sol / "sol-1.png").write_bytes(b"PNG")
    (sol / "solutions.json").write_text(json.dumps({"1": {"images": ["sol-1.png"], "text": "the solution"}}))
    exam = Exam("test_exam", items, sol, answers_root=tmp_path / "answers", grades_root=tmp_path / "grades")
    run_ensemble(exam, "mixed-moa", runs=1, chat=fake_chat_factory([]))
    seen = []

    def judge_chat(model_id, text, image_paths, temperature=0.0, max_tokens=2000, extra=None):
        seen.append(text)
        return {"text": '{"score": 7, "garbage": false, "reason": "ok"}'}
    [out] = judge.grade_student("mixed-moa", exam, chat=judge_chat)
    assert out == tmp_path / "grades" / "test_exam" / "mixed-moa_run-1.json"
    assert json.loads(out.read_text())["tasks"]["1"]["score"] == 7
    assert "=== STUDENT ANSWER ===\nfinal" in seen[0]


def test_ensemble_exam_moves_answers_and_grades_out_of_the_baseline_folders():
    exam = ensemble_exam(exams.load("2016_summer"))
    assert exam.answers_dir("mixed-moa") == exams.DATA / "ensemble" / "answers" / "mixed-moa" / "2016_summer"
    assert exam.grades_dir == exams.DATA / "ensemble" / "grades" / "2016_summer"
    assert exams.DATA / "baseline" not in exam.answers_dir("x").parents


def test_parallel_tasks_give_the_same_files_as_serial_ones(tmp_path):
    items = make_items(tmp_path, n_tasks=4)
    log = []
    written = run_ensemble(exam_of(tmp_path, items), "self-moa", runs=2, chat=fake_chat_factory(log), workers=3)
    assert len(written) == 8 and written == sorted(written)
    assert len(log) == 8 * 4
    for f in written:
        rec = json.loads(f.read_text())
        assert rec["response"] == "final" and f.name == f"task-{rec['task']:02d}_run-{rec['run']}.json"


def test_a_failed_aggregation_is_retried_with_the_same_prompt(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "mixed-moa", runs=1, chat=fake_chat_factory(log, agg_failures=2))
    rec = json.loads((tmp_path / "answers" / "mixed-moa" / "test_exam" / "task-01_run-1.json").read_text())
    assert rec["response"] == "final" and rec["error"] is None
    agg_texts = [c["text"] for c in log if AGGREGATOR_MARK in c["text"]]
    assert len(agg_texts) == 3 and len(set(agg_texts)) == 1
    assert len(rec["aggregate_failed_attempts"]) == 2 and rec["calls"] == 6
    assert all("empty response" in a["error"] for a in rec["aggregate_failed_attempts"])


def test_aggregation_gives_up_after_three_attempts(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "mixed-moa", runs=1, chat=fake_chat_factory(log, agg_failures=5))
    rec = json.loads((tmp_path / "answers" / "mixed-moa" / "test_exam" / "task-01_run-1.json").read_text())
    assert rec["response"] is None and "empty response" in rec["error"]
    assert len(log) == 3 + 3 and rec["calls"] == 6


def test_cut_off_proposals_are_flagged_and_labelled_for_the_aggregator(tmp_path):
    items = make_items(tmp_path)
    log = []
    run_ensemble(exam_of(tmp_path, items), "mixed-moa", runs=1,
                 chat=fake_chat_factory(log, cut_models={models.MODELS["qwen3.8"]}))
    rec = json.loads((tmp_path / "answers" / "mixed-moa" / "test_exam" / "task-01_run-1.json").read_text())
    assert [p["truncated"] for p in rec["proposals"]] == [False, True, False]
    assert rec["truncated"] is False
    text = log[-1]["text"]
    assert "=== ANSWER B (cut off at the length limit; it may be incomplete) ===" in text
    assert "=== ANSWER A ===" in text and "=== ANSWER C ===" in text


def test_run_all_answers_and_grades_everything_and_resumes(tmp_path, monkeypatch):
    from ensemble import run_all as ra
    items = make_items(tmp_path, n_tasks=2)
    sol = tmp_path / "solutions"
    sol.mkdir()
    (sol / "sol.png").write_bytes(b"PNG")
    (sol / "solutions.json").write_text(json.dumps(
        {str(n): {"images": ["sol.png"], "text": "the solution"} for n in (1, 2)}))
    exam = Exam("test_exam", items, sol, answers_root=tmp_path / "answers", grades_root=tmp_path / "grades")
    monkeypatch.setattr(ra.exams, "load", lambda name: exam)
    monkeypatch.setattr(ra, "ensemble_exam", lambda e: e)
    monkeypatch.setattr(ra, "GRADES", tmp_path / "grades")
    monkeypatch.setattr(ra, "write_leaderboard", lambda grades, out: [])
    student_log = []
    student_chat = fake_chat_factory(student_log, fail_models={models.MODELS["deepseek"]})
    judged = []

    def chat(model_id, text, image_paths, temperature=0.2, max_tokens=2000, extra=None):
        if "=== STUDENT ANSWER ===" in text:
            judged.append(text)
            return {"text": '{"score": 5, "garbage": false, "reason": "ok"}'}
        return student_chat(model_id, text, image_paths, temperature, max_tokens, extra)

    stats = ra.run_all(["self-moa", "mixed-moa"], ["test_exam"], runs=2, workers=3, judge_workers=2,
                       chat=chat, out_dir=tmp_path / "out", sleep=lambda s: None)
    assert stats["still_broken"] == 0
    assert len(judged) == 2 * 2 * 2  # conditions x tasks x runs
    for c in ("self-moa", "mixed-moa"):
        for r in (1, 2):
            g = json.loads((tmp_path / "grades" / "test_exam" / f"{c}_run-{r}.json").read_text())
            assert set(g["tasks"]) == {"1", "2"}
    s = stats["conditions"]["mixed-moa"]
    assert s["task_runs"] == 4 and s["answered"] == 4
    assert s["proposals_dropped"] == 4 and s["proposal_retries"] == 8
    assert stats["conditions"]["self-moa"]["proposals_dropped"] == 0
    assert json.loads((tmp_path / "out" / "run_stats.json").read_text())["still_broken"] == 0
    # A second call has nothing left to do.
    n = len(student_log)
    ra.run_all(["self-moa", "mixed-moa"], ["test_exam"], runs=2, chat=chat, out_dir=tmp_path / "out",
               sleep=lambda s: None)
    assert len(student_log) == n and len(judged) == 8


def test_run_all_grades_a_run_while_the_next_run_is_answered(tmp_path, monkeypatch):
    from ensemble import run_all as ra
    items = make_items(tmp_path, n_tasks=2)
    sol = tmp_path / "solutions"
    sol.mkdir()
    (sol / "sol.png").write_bytes(b"PNG")
    (sol / "solutions.json").write_text(json.dumps(
        {str(n): {"images": ["sol.png"], "text": "the solution"} for n in (1, 2)}))
    exam = Exam("test_exam", items, sol, answers_root=tmp_path / "answers", grades_root=tmp_path / "grades")
    monkeypatch.setattr(ra.exams, "load", lambda name: exam)
    monkeypatch.setattr(ra, "ensemble_exam", lambda e: e)
    monkeypatch.setattr(ra, "GRADES", tmp_path / "grades")
    monkeypatch.setattr(ra, "write_leaderboard", lambda grades, out: [])
    student_chat = fake_chat_factory([])
    lock = threading.Lock()
    aggregations = []
    judged = threading.Event()
    waited_for_judge = []
    run_2_started = []

    def chat(model_id, text, image_paths, temperature=0.2, max_tokens=2000, extra=None):
        if "=== STUDENT ANSWER ===" in text:
            judged.set()
            return {"text": '{"score": 5, "garbage": false, "reason": "ok"}'}
        with lock:
            run_1_done = len(aggregations) >= 2  # workers=1: run 1 (2 tasks) is answered first
            if AGGREGATOR_MARK in text:
                aggregations.append(1)
            first_of_run_2 = run_1_done and not run_2_started
            if first_of_run_2:
                run_2_started.append(1)
        if first_of_run_2:
            waited_for_judge.append(judged.wait(timeout=10))  # run 2 waits until run 1 is graded
        return student_chat(model_id, text, image_paths, temperature, max_tokens, extra)

    stats = ra.run_all(["self-moa"], ["test_exam"], runs=2, workers=1, judge_workers=1,
                       chat=chat, out_dir=tmp_path / "out", sleep=lambda s: None)
    assert waited_for_judge == [True]
    assert stats["still_broken"] == 0
    for r in (1, 2):
        g = json.loads((tmp_path / "grades" / "test_exam" / f"self-moa_run-{r}.json").read_text())
        assert set(g["tasks"]) == {"1", "2"} and not g["failed"]
