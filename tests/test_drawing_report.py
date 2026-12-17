"""Points lost: per task and run, then a bootstrap over tasks."""
import json

from drawing import report


def _row(task, run, drawing, text_mean=8.0, drawer="qwen3.8fp8", faithful=True, failures=()):
    return {"exam": "e", "task": task, "run": run, "drawer": drawer, "version": "v1", "drawing": drawing,
            "text_mean": text_mean, "faithful": faithful, "failures": list(failures)}


def test_loss_is_text_mean_minus_drawing_and_a_failed_grade_counts_zero():
    rows = report.loss_table([_row(1, 1, 6), _row(1, 2, None), _row(2, 1, 8, text_mean=9)])
    r = rows[0]
    assert r["drawer"] == "qwen3.8fp8" and r["failed_grades"] == 1
    assert r["mean_loss"] == round(((2 + 8) / 2 + 1) / 2, 2)
    assert r["tasks"] == 2


def test_bootstrap_resamples_tasks_not_runs():
    mean, lo, hi = report.bootstrap_mean({"a": [1, 1, 1], "b": [5, 5, 5]}, n=2000)
    assert mean == 3 and lo <= 1.0 + 1e-9 and hi >= 5.0 - 1e-9


def test_faithful_share_and_failure_counts():
    rows = report.loss_table([_row(1, 1, 5, faithful=False, failures=["wrong_position"]), _row(2, 1, 5)])
    assert rows[0]["faithful_share"] == 0.5 and rows[0]["failures"] == {"wrong_position": 1}


def test_write_report_keeps_no_reasons(tmp_path):
    scores = [_row(1, 1, 6) | {"reason": "quotes the solution"}]
    report.write_report(scores, tmp_path / "results", tmp_path / "data")
    assert (tmp_path / "results" / "REPORT.md").is_file()
    assert "reason" not in (tmp_path / "data" / "scores.json").read_text()
    assert "quotes" not in (tmp_path / "results" / "REPORT.md").read_text()


def test_a_task_whose_text_answer_misses_the_drawing_parts_is_left_out_and_listed(tmp_path):
    scores = [_row(1, 1, 6), _row(2, 1, 9, text_mean=0.0)]
    rows = report.write_report(scores, tmp_path / "results", tmp_path / "data")
    assert rows[0]["tasks"] == 1 and rows[0]["mean_loss"] == 2.0
    md = (tmp_path / "results" / "REPORT.md").read_text()
    assert "e task 2" in md and "text grade 0.0" in md
