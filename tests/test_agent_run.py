"""The draw-to-solve CLI: folders, resume, no text answers, per-drawer limit, report without reasons."""
import json
import threading
import time
from argparse import Namespace

from baseline import exams
from drawing import agent_run


def args(tmp_path, **kw):
    return Namespace(**({"group": "tuning", "drawers": ["d1"], "runs": 1, "workers": 6, "date": "2026-01-01",
                         "tasks_date": "2026-11-21"} | kw))


class FakeExam:
    name = "2016_summer"


def test_rollout_dir_private_for_held_out_exams(tmp_path, monkeypatch):
    monkeypatch.setattr(exams, "REPO", tmp_path)
    open_dir = agent_run.rollout_dir("2016_summer", 11, "d1", 1, "2026-01-01")
    held = agent_run.rollout_dir("sd34_2014_winter", 1, "d1", 1, "2026-01-01")
    assert open_dir == tmp_path / "results/drawing-only/agent/2026-01-01/d1/2016_summer-task-11/run-1"
    assert held == tmp_path / "data/drawing-only/agent/2026-01-01/d1/sd34_2014_winter-task-01/run-1"


def test_solve_skips_finished_rollouts_and_never_passes_text(tmp_path, monkeypatch):
    monkeypatch.setattr(exams, "REPO", tmp_path)
    seen = []

    def fake_solve(exam, task, drawer, out, **kw):
        seen.append(task)
        out.mkdir(parents=True, exist_ok=True)
        (out / "meta.json").write_text("{}")
        return {}
    rows = [{"exam": "2016_summer", "task": 11, "text": "SECRET ANSWER"}]
    done = agent_run.rollout_dir("2016_summer", 11, "d1", 2, "2026-01-01")
    done.mkdir(parents=True)
    (done / "meta.json").write_text("{}")
    agent_run.cmd_solve(args(tmp_path, runs=2), solve_fn=fake_solve, rows=rows,
                        load_task=lambda e, n: (FakeExam(), {"n": n, "title": "t", "text": "task-11.txt"}))
    assert len(seen) == 1 and "SECRET ANSWER" not in json.dumps(seen[0])


def test_per_drawer_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(exams, "REPO", tmp_path)
    lock, live, peak = threading.Lock(), [0], [0]

    def fake_solve(exam, task, drawer, out, **kw):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        return {}
    rows = [{"exam": "2016_summer", "task": n} for n in range(1, 7)]
    agent_run.cmd_solve(args(tmp_path), solve_fn=fake_solve, rows=rows,
                        load_task=lambda e, n: (FakeExam(), {"n": n, "title": "t"}))
    assert peak[0] == agent_run.PER_DRAWER


def test_report_writes_means_and_index_without_reasons(tmp_path, monkeypatch):
    monkeypatch.setattr(exams, "REPO", tmp_path)
    rows = [{"exam": "2016_summer", "task": n} for n in (1, 2)]
    for n in (1, 2):
        d = agent_run.rollout_dir("2016_summer", n, "d1", 1, "2026-01-01")
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"exam": "2016_summer", "task": n, "drawer": "d1", "turns": 3,
                                                 "stopped": "finish"}))
        (d / "frame-00-0.png").write_bytes(b"")
        f = agent_run.score_file("2016_summer", n, "d1", 1, "2026-01-01")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"geometry": {"score": 2.0 * n}, "answer": {"score": 5, "reason": "QUOTES THE SOLUTION"}}))
    out = agent_run.cmd_report(args(tmp_path), rows=rows)
    report = (out / "REPORT.md").read_text()
    index = (out / "index.html").read_text()
    assert "3.0" in report and "QUOTES" not in report and "QUOTES" not in index and index.count("<a ") == 2
    viewer = agent_run.rollout_dir("2016_summer", 1, "d1", 1, "2026-01-01") / "viewer.html"
    assert viewer.is_file() and "QUOTES" not in viewer.read_text()
