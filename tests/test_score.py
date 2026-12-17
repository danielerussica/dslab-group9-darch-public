import csv
import json
from pathlib import Path

from baseline.score import eth_grade, exam_minutes, exam_score, summarize, write_leaderboard


def test_exam_score_weights_by_minutes():
    minutes = {1: 5, 2: 30}
    assert exam_score({1: 10, 2: 0}, minutes) == round(100 * 5 / 35, 1)
    assert exam_score({1: 10, 2: 10}, minutes) == 100.0
    assert exam_score({}, minutes) == 0.0


def test_eth_grade_linear():
    assert eth_grade(100) == 6.0
    assert eth_grade(50) == 3.5
    assert eth_grade(0) == 1.0


def test_summarize_reads_judge_files(tmp_path: Path):
    j = {"model": "m", "run": 1, "tasks": {"1": {"score": 10, "garbage": False, "reason": "ok"},
                                           "2": {"score": 0, "garbage": True, "reason": "loop"}}}
    (tmp_path / "m_run-1.json").write_text(json.dumps(j))
    rows = summarize(tmp_path, {1: 5, 2: 5})
    assert rows == [{"model": "m", "run": 1, "judge": None, "percent": 50.0, "grade": 3.5, "garbage": 1,
                     "missing": 0, "per_task": {1: 10, 2: 0}}]


def write_judge_file(judge_dir: Path, exam: str, model: str, run: int, scores: dict) -> None:
    d = judge_dir / exam
    d.mkdir(parents=True, exist_ok=True)
    tasks = {str(n): {"score": s, "garbage": False, "reason": "quotes the solution"} for n, s in scores.items()}
    (d / f"{model}_run-{run}.json").write_text(json.dumps({"model": model, "run": run, "judge": "qwen3.5", "tasks": tasks}))


def test_leaderboard_averages_runs_and_flags_ungraded_tasks(tmp_path: Path):
    judge_dir = tmp_path / "judge"
    write_judge_file(judge_dir, "e1", "weak", 1, {1: 2, 2: 2})
    write_judge_file(judge_dir, "e1", "strong", 1, {1: 10, 2: 10})
    write_judge_file(judge_dir, "e1", "strong", 2, {1: 10, 2: 0})
    write_judge_file(judge_dir, "e2", "strong", 1, {1: 10})

    files = write_leaderboard(judge_dir, tmp_path / "out", minutes_of=lambda exam: {1: 5, 2: 5})

    rows = list(csv.DictReader(files[0].open()))
    strong_e1 = next(r for r in rows if r["model"] == "strong" and r["exam"] == "e1")
    assert (strong_e1["runs"], strong_e1["percent"], strong_e1["percent_per_run"]) == ("2", "75.0", "100.0;50.0")
    strong_e2 = next(r for r in rows if r["model"] == "strong" and r["exam"] == "e2")
    assert (strong_e2["percent"], strong_e2["missing"]) == ("50.0", "1")
    table = files[1].read_text()
    assert "| strong | 2 | 62.5 | 4.12 | 75.0 | 50.0* |" in table
    assert "| weak | 1 | 20.0 | 2.0 | 20.0 | – |" in table
    assert table.index("| strong") < table.index("| weak")
    assert "quotes the solution" not in table + files[0].read_text()


def test_exam_minutes_come_from_the_exam_list():
    assert exam_minutes("2010_spring") == {1: 30, 2: 30, 3: 40}
