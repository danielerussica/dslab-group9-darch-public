import json
from pathlib import Path

import pytest

from baseline import exams, judge, score
from metaharness import candidate, evaluate, search, sets
from tests.test_student import make_items

REPO = Path(__file__).resolve().parent.parent
BASELINE_SRC = (REPO / "metaharness" / "baseline.py").read_text()


def fake_chat(model_id, text, image_paths, temperature=0.2, max_tokens=2000, extra=None):
    return {"text": f"answer to: {text[:10]}", "tokens_in": 5, "tokens_out": 2,
            "duration_s": 0.1, "finish_reason": "stop"}


def fake_grade(exam, task, answer, task_text):
    return {"score": 7 if answer else 0, "garbage": False, "reason": "secret key detail"}


def exams_of(items: Path) -> list:
    return [exams.Exam("test_exam", items)]


def write_candidate(tmp_path: Path, source: str, name: str = "001") -> Path:
    d = tmp_path / "candidates" / name
    d.mkdir(parents=True)
    (d / "harness.py").write_text(source)
    return d


# candidate.check_source

def test_baseline_passes_the_check():
    assert candidate.check_source(BASELINE_SRC) == []


def test_baseline_candidate_uses_the_student_prompt():
    from metaharness import baseline
    assert baseline.PROMPT == (REPO / "baseline" / "prompt.txt").read_text()


@pytest.mark.parametrize("source, needle", [
    ("import os\ndef answer(ctx): return ''", "import not allowed: os"),
    ("from pathlib import Path\ndef answer(ctx): return ''", "import not allowed: pathlib"),
    ("def answer(ctx): return open('x').read()", "name not allowed: open"),
    ("def answer(ctx): return ctx.__class__", "dunder attribute"),
    ("def solve(ctx): return ''", "no top-level answer"),
    ("def answer(ctx) return", "syntax error"),
])
def test_check_source_rejects(source, needle):
    assert any(needle in p for p in candidate.check_source(source))


# candidate.Context

def make_ctx(tmp_path, chat=fake_chat, max_calls=2):
    items = make_items(tmp_path)
    exam = json.loads((items / "exam.json").read_text())
    return candidate.Context(chat, "gemma4", items, exam["tasks"][0], exam, max_calls=max_calls)


def test_context_exposes_task_and_records_calls(tmp_path):
    ctx = make_ctx(tmp_path)
    assert ctx.task_text == "text of task 1"
    reply = ctx.chat("hello", images=[ctx.task_image])
    assert reply.startswith("answer to")
    assert ctx.calls[0]["images"] == ["task-01.png"]
    assert ctx.calls[0]["response"] == reply
    assert ctx.calls_left == 1


def test_context_enforces_call_budget(tmp_path):
    ctx = make_ctx(tmp_path, max_calls=1)
    ctx.chat("one")
    with pytest.raises(candidate.BudgetExceeded):
        ctx.chat("two")


def test_context_refuses_images_outside_the_task(tmp_path):
    ctx = make_ctx(tmp_path)
    with pytest.raises(ValueError):
        ctx.chat("x", images=["data/judge/solution.png"])
    assert ctx.calls == []


def test_context_takes_multi_page_tasks_and_context_pages(tmp_path):
    items = make_items(tmp_path)
    (items / "context-1.png").write_bytes(b"PNG")
    (items / "context.txt").write_text("the scenario")
    task = {"n": 1, "title": "T", "minutes": 60, "images": ["task-01.png", "task-02.png"], "text": "task-01.txt"}
    exam = {"context_images": ["context-1.png"], "context_text": "context.txt", "formula_images": []}
    ctx = candidate.Context(fake_chat, "gemma4", items, task, exam)
    assert [p.name for p in ctx.task_images] == ["task-01.png", "task-02.png"]
    assert ctx.context_text == "the scenario"
    ctx.chat("x", images=ctx.context_images + ctx.task_images)
    assert ctx.calls[0]["images"] == ["context-1.png", "task-01.png", "task-02.png"]


def test_context_records_failed_call(tmp_path):
    def broken(*a, **k):
        raise RuntimeError("HTTP 500")
    ctx = make_ctx(tmp_path, chat=broken)
    with pytest.raises(RuntimeError):
        ctx.chat("x")
    assert "HTTP 500" in ctx.calls[0]["error"]


# evaluate

def test_evaluate_writes_traces_scores_and_keeps_reasons_private(tmp_path):
    items = make_items(tmp_path)
    cand = write_candidate(tmp_path, BASELINE_SRC)
    private = tmp_path / "private"
    scores = evaluate.evaluate(cand, exams_of(items), "gemma4", cand / "eval", private, runs=2, workers=2,
                               chat=fake_chat, grade=fake_grade)
    assert scores["valid"] and scores["percent"] == 70.0
    assert scores["per_exam"]["test_exam"]["percent_per_run"] == [70.0, 70.0]
    assert scores["calls"] == 4
    trace = json.loads((cand / "eval" / "test_exam" / "task-01_run-2.json").read_text())
    assert trace["score"] == 7 and len(trace["calls"]) == 1
    public = "".join(p.read_text() for p in (cand / "eval").rglob("*.json"))
    assert "secret key detail" not in public
    assert "secret key detail" in (private / "test_exam" / "task-01_run-2.json").read_text()


def test_evaluate_records_harness_crash_as_zero(tmp_path):
    items = make_items(tmp_path)
    cand = write_candidate(tmp_path, "def answer(ctx):\n    raise ValueError('boom')\n")
    scores = evaluate.evaluate(cand, exams_of(items), "gemma4", cand / "eval", tmp_path / "p", runs=1,
                               workers=1, chat=fake_chat, grade=fake_grade)
    assert scores["percent"] == 0.0 and scores["harness_errors"] == 2
    trace = json.loads((cand / "eval" / "test_exam" / "task-01_run-1.json").read_text())
    assert "boom" in trace["error"]


def test_evaluate_refuses_invalid_candidate_without_calls(tmp_path):
    items = make_items(tmp_path)
    cand = write_candidate(tmp_path, "import os\ndef answer(ctx): return ''\n")
    def no_chat(*a, **k):
        raise AssertionError("must not call")
    scores = evaluate.evaluate(cand, exams_of(items), "gemma4", cand / "eval", tmp_path / "p",
                               chat=no_chat, grade=fake_grade)
    assert scores["valid"] is False and scores["problems"]


# judge

def test_parse_grade_takes_last_json_and_clamps():
    text = 'thinking {"score": 3}\nfinal: {"score": 14, "garbage": false, "reason": "ok"}'
    assert judge.parse_grade(text) == {"score": 10, "garbage": False, "reason": "ok"}


def test_parse_grade_fails_without_json():
    with pytest.raises(ValueError):
        judge.parse_grade("no verdict here")


def test_grade_skips_call_for_empty_answer():
    def no_chat(*a, **k):
        raise AssertionError("must not call")
    g = judge.grade({"n": 1, "title": "T"}, "  ", {"images": [], "text": "SOLUTION"}, chat=no_chat)
    assert g["score"] == 0


def test_grade_against_solution_pages_sends_images():
    seen = []
    def chat(model_id, text, images, **k):
        seen.append((model_id, text, images))
        return {"text": '{"score": 4, "garbage": false, "reason": "r"}'}
    ref = {"images": [Path("s-1.png")], "text": "SOLUTION TEXT"}
    g = judge.grade({"n": 1, "title": "T"}, "ans", ref, chat=chat, task_text="TASK TEXT")
    assert g["score"] == 4
    model_id, text, images = seen[0]
    assert model_id == judge.models.MODELS[judge.JUDGE_MODEL]
    assert "SOLUTION TEXT" in text and "TASK TEXT" in text and images == [Path("s-1.png")]
    assert '"Structural Design I and II"' in text


def graded_exam(tmp_path: Path) -> exams.Exam:
    sol = tmp_path / "solutions"
    sol.mkdir()
    (sol / "solutions.json").write_text(json.dumps({str(n): {"images": [], "text": "THE KEY"} for n in (1, 2)}))
    return exams.Exam("test_exam", make_items(tmp_path), sol, answers_root=tmp_path / "results",
                      grades_root=tmp_path / "grades")


def write_answer(results: Path, n: int, run: int, response: str | None, error: str | None = None) -> None:
    d = results / "gemma4" / "test_exam"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"task-{n:02d}_run-{run}.json").write_text(json.dumps({"response": response, "error": error}))


GRADE_REPLY = {"text": '{"score": 7, "garbage": false, "reason": "quotes THE KEY"}'}


def test_grade_student_writes_the_file_harness_score_reads(tmp_path, capsys):
    exam, results = graded_exam(tmp_path), tmp_path / "results"
    for n in (1, 2):
        write_answer(results, n, 1, f"answer {n}")
        write_answer(results, n, 2, f"answer {n}")
    files = judge.grade_student("gemma4", exam, chat=lambda *a, **k: GRADE_REPLY)
    assert [f.name for f in files] == ["gemma4_run-1.json", "gemma4_run-2.json"]
    assert files[0].parent == tmp_path / "grades" / "test_exam"
    rec = json.loads(files[0].read_text())
    assert (rec["model"], rec["run"], rec["judge"], rec["failed"]) == ("gemma4", 1, judge.JUDGE_MODEL, {})
    assert rec["prompt_sha"] == judge.PROMPT_SHA
    assert rec["tasks"]["1"]["score"] == 7
    assert score.summarize(files[0].parent, {1: 5, 2: 5})[0]["percent"] == 70.0
    assert "THE KEY" not in capsys.readouterr().out


def test_grade_student_keeps_grades_and_retries_failures(tmp_path):
    exam, results = graded_exam(tmp_path), tmp_path / "results"
    write_answer(results, 1, 1, None, error="HTTP 500")  # task 2 has no answer file at all

    def no_chat(*a, **k):
        raise AssertionError("a failed answer must not reach the judge")

    out = judge.grade_student("gemma4", exam, chat=no_chat)[0]
    rec = json.loads(out.read_text())
    assert rec["tasks"] == {} and "HTTP 500" in rec["failed"]["1"] and "FileNotFoundError" in rec["failed"]["2"]

    write_answer(results, 1, 1, "fixed")
    write_answer(results, 2, 1, "fixed")
    calls = []
    judge.grade_student("gemma4", exam, chat=lambda *a, **k: calls.append(a) or GRADE_REPLY)
    rec = json.loads(out.read_text())
    assert len(calls) == 2 and rec["failed"] == {} and sorted(rec["tasks"]) == ["1", "2"]

    judge.grade_student("gemma4", exam, chat=no_chat)  # nothing left to grade


def test_grade_student_needs_answers(tmp_path):
    with pytest.raises(FileNotFoundError, match="no answers"):
        judge.grade_student("gemma4", graded_exam(tmp_path))


def test_exams_main_builds_only_the_named_exam(monkeypatch):
    built = []
    monkeypatch.setattr(exams, "build", lambda name: built.append(name) or exams.REPO / "x")
    exams.main(["2010_spring"])
    assert built == ["2010_spring"]


def test_sets_match_the_heldout_flags():
    spec = exams.spec()
    sets.check_split(spec)
    for n in sets.SETS["val"] + sets.SETS["test"]:
        assert "data" in exams.load(n).items_dir.parts
    with pytest.raises(ValueError, match="heldout"):
        sets.check_split({**spec, "2016_summer": {**spec["2016_summer"], "heldout": True}})


# search

def test_proposer_is_blind_to_everything_but_its_workspace(tmp_path):
    repo = tmp_path / "repo"
    ws = repo / "results" / "metaharness" / "2026-11" / "qwen3.6" / "search"
    pilot = repo / "results" / "metaharness" / "qwen3.6"
    items = repo / "items" / "2016_summer"
    for d in (ws, pilot, items, repo / "items" / "2010_spring", repo / "docs", repo / "data"):
        d.mkdir(parents=True, exist_ok=True)
    (repo / ".env").write_text("X=1")
    blocked = search.blocked_paths(ws, [items], repo)
    assert pilot in blocked and repo / "docs" in blocked and repo / "data" in blocked
    assert repo / ".env" in blocked and repo / "items" / "2010_spring" in blocked
    assert not any(ws.is_relative_to(b) or items.is_relative_to(b) for b in blocked)
    cmd = search.proposer_command("go", [items], ws, "opus", repo)
    joined = " ".join(cmd)
    assert f"Read(/{pilot}/**)" in joined and f"Read(/{repo / '.env'})" in joined
    assert "Read(~/.claude/projects/**)" in joined
    assert "Bash" in cmd[cmd.index("--disallowedTools") + 1]
    assert "Bash" not in cmd[cmd.index("--allowedTools") + 1]
    assert cmd[-2:] == ["--model", "opus"]


def test_run_search_seeds_baseline_then_iterates(tmp_path):
    ws = tmp_path / "ws"
    evaluated = []

    def fake_eval(cand_dir):
        evaluated.append(cand_dir.name)
        s = {"candidate": cand_dir.name, "valid": True, "percent": 10.0 * len(evaluated),
             "percent_per_run": [], "calls": 1, "tokens_out": 1, "harness_errors": 0}
        (cand_dir / "eval").mkdir(exist_ok=True)
        (cand_dir / "eval" / "scores.json").write_text(json.dumps(s))
        return s

    def fake_propose(workspace, name):
        d = workspace / "candidates" / name
        d.mkdir(parents=True)
        (d / "harness.py").write_text(BASELINE_SRC)
        (d / "notes.md").write_text(f"hypothesis {name}\n")

    search.run_search(ws, iterations=2, propose_fn=fake_propose, evaluate_fn=fake_eval)
    assert evaluated == ["000", "001", "002"]
    board = (ws / "leaderboard.md").read_text()
    assert board.index("002") < board.index("000")
    assert "hypothesis 002" in board


def test_run_search_skips_iteration_when_proposer_writes_nothing(tmp_path):
    ws = tmp_path / "ws"
    evaluated = []
    waits = []
    search.run_search(ws, iterations=1, propose_fn=lambda w, n: None,
                      evaluate_fn=lambda d: evaluated.append(d.name) or {},
                      max_retries=2, sleep=waits.append)
    assert evaluated == ["000"] and len(waits) == 2


def test_run_search_scores_unscored_candidates_on_resume(tmp_path):
    ws = tmp_path / "ws"
    d = ws / "candidates" / "003"
    d.mkdir(parents=True)
    (d / "harness.py").write_text(BASELINE_SRC)
    evaluated = []
    search.run_search(ws, iterations=0, propose_fn=None, evaluate_fn=lambda c: evaluated.append(c.name))
    assert evaluated == ["000", "003"]


# report

def test_set_percent_is_mean_of_weighted_exam_percents():
    from metaharness import report
    minutes = {"a": {1: 10, 2: 30}, "b": {1: 60}}
    means = {("a", 1): 10, ("a", 2): 0, ("b", 1): 5}
    assert report.set_percent(means, minutes) == (25.0 + 50.0) / 2


def test_paired_bootstrap_sees_a_uniform_lift():
    from metaharness import report
    minutes = {"a": {n: 10 for n in range(1, 9)}}
    base = {("a", n): 3 + n % 3 for n in range(1, 9)}
    cand = {k: v + 2 for k, v in base.items()}
    lift = report.paired_bootstrap(base, cand, minutes)
    assert lift["diff"] == 20.0 and lift["ci95"] == [20.0, 20.0] and lift["p_not_better"] == 0


def test_repair_reruns_only_broken_task_runs(tmp_path):
    items = make_items(tmp_path)
    cand = write_candidate(tmp_path, BASELINE_SRC)
    out, private = cand / "eval", tmp_path / "p"
    evaluate.evaluate(cand, exams_of(items), "gemma4", out, private, runs=1, workers=1,
                      chat=fake_chat, grade=fake_grade)
    broken = out / "test_exam" / "task-02_run-1.json"
    t = json.loads(broken.read_text())
    broken.write_text(json.dumps({**t, "score": 0, "judge_error": "RuntimeError: HTTP 429"}))
    calls = []
    def counting_chat(*a, **k):
        calls.append(1)
        return fake_chat(*a, **k)
    scores = evaluate.repair(cand, exams_of(items), "gemma4", out, private, runs=1, workers=1,
                             chat=counting_chat, grade=fake_grade)
    assert len(calls) == 1 and scores["percent"] == 70.0 and scores["judge_errors"] == 0


# run names

def test_model_dir_with_and_without_run():
    from metaharness import paths
    assert paths.model_dir("results", "qwen3.6") == paths.REPO / "results" / "metaharness" / "qwen3.6"
    assert paths.model_dir("data", "qwen3.6", "2026-11") == paths.REPO / "data" / "metaharness" / "2026-11" / "qwen3.6"
    with pytest.raises(ValueError):
        paths.model_dir("data", "qwen3.6", "../x")


def test_heldout_dirs_follow_the_run():
    out, private = evaluate.heldout_dirs("qwen3.6", "test", "000", run="2026-11")
    assert out.parts[-5:] == ("metaharness", "2026-11", "qwen3.6", "test", "000")
    assert private.parts[-3:] == ("test", "reasons", "000")


def test_report_workspace_follows_the_run():
    from metaharness import report
    assert report.workspace("qwen3.6", "2026-11").parts[-4:] == ("metaharness", "2026-11", "qwen3.6", "search")
    assert report.workspace("qwen3.6").parts[-3:] == ("metaharness", "qwen3.6", "search")


# plateau stop

def scoring_eval(percents: dict, evaluated: list):
    """A fake evaluate_fn: candidate name -> percent, records the order."""
    def fake_eval(cand_dir):
        evaluated.append(cand_dir.name)
        s = {"candidate": cand_dir.name, "valid": True, "percent": percents.get(cand_dir.name, 10.0),
             "percent_per_run": [], "calls": 1, "tokens_out": 1, "harness_errors": 0}
        (cand_dir / "eval").mkdir(exist_ok=True)
        (cand_dir / "eval" / "scores.json").write_text(json.dumps(s))
        return s
    return fake_eval


def recording_propose(proposed: list):
    def fake_propose(workspace, name):
        proposed.append(name)
        d = workspace / "candidates" / name
        d.mkdir(parents=True)
        (d / "harness.py").write_text(BASELINE_SRC)
    return fake_propose


def test_iterations_since_best_counts_after_the_last_new_best():
    rows = [{"valid": True, "percent": 26.0}, {"valid": True, "percent": 30.0},
            {"valid": True, "percent": 30.0}, {"valid": False}, {"valid": True, "percent": 29.0}]
    assert search.iterations_since_best(rows) == 3
    assert search.iterations_since_best(rows[:2]) == 0


def test_run_search_stops_at_plateau(tmp_path, capsys):
    ws, evaluated, proposed = tmp_path / "ws", [], []
    search.run_search(ws, iterations=20, propose_fn=recording_propose(proposed),
                      evaluate_fn=scoring_eval({"000": 50.0}, evaluated), patience=2)
    assert evaluated == ["000", "001", "002"]
    assert "stopped: 2 iterations without a new best" in capsys.readouterr().out


def test_resumed_search_counts_existing_proposals(tmp_path):
    ws, evaluated, proposed = tmp_path / "ws", [], []
    fake_eval = scoring_eval({"000": 10.0, "001": 20.0, "002": 30.0, "003": 40.0}, evaluated)
    for name in ("000", "001", "002", "003"):
        d = ws / "candidates" / name
        d.mkdir(parents=True)
        (d / "harness.py").write_text(BASELINE_SRC)
        fake_eval(d)
    search.run_search(ws, iterations=3, propose_fn=recording_propose(proposed), evaluate_fn=fake_eval)
    assert proposed == []
    search.run_search(ws, iterations=4, propose_fn=recording_propose(proposed), evaluate_fn=fake_eval)
    assert proposed == ["004"]


# infrastructure errors

@pytest.mark.parametrize("error, redo", [
    ("RuntimeError: HTTP 502: bad gateway", True), ("ReadTimeout: read timed out", True),
    ("RuntimeError: HTTP 400: too many images", False), ("BudgetExceeded: more than 10 calls", False)])
def test_needs_redo_by_call_error(error, redo):
    trace = {"judge_error": None, "calls": [{"error": error}]}
    assert evaluate.needs_redo(trace) is redo


def test_summarize_counts_request_errors_not_rate_limits():
    calls = [{"error": "RuntimeError: HTTP 400: bad"}, {"error": "RuntimeError: HTTP 429: slow"}, {"error": None}]
    traces = [{"exam": "e", "task": 1, "run": 1, "score": 5, "error": None, "judge_error": None,
               "garbage": False, "calls": calls}]
    s = evaluate.summarize("001", "gemma4", 1, traces, {"e": {1: 10}})
    assert s["request_errors"] == 1


# transfer

from metaharness import transfer  # noqa: E402


@pytest.mark.parametrize("a, b, d, expected", [
    ((-1, 5), (2, 8), (-3, 3), "no test gain for A"),
    ((5, 15), (-9, -1), (8, 20), "hurts B"),
    ((5, 15), (2, 12), (-4, 6), "transfers"),
    ((10, 20), (1, 6), (2, 15), "partial transfer"),
    ((10, 20), (-3, 4), (5, 20), "specific to A"),
    ((5, 15), (-2, 9), (-5, 12), "not settled")])
def test_verdict(a, b, d, expected):
    def ci(lo_hi):
        return {"diff": sum(lo_hi) / 2, "ci95": list(lo_hi)}
    assert transfer.verdict(ci(a), ci(b), ci(d)) == expected


def test_joint_bootstrap_same_lift_on_both_solvers():
    minutes = {"a": {n: 10 for n in range(1, 9)}}
    base = {("a", n): 3 + n % 3 for n in range(1, 9)}
    win = {k: v + 2 for k, v in base.items()}
    r = transfer.joint_bootstrap(base, win, base, win, minutes)
    assert r["lift_a"]["diff"] == r["lift_b"]["diff"] == 20.0
    assert r["a_minus_b"]["ci95"] == [0.0, 0.0]


def test_transfer_needs_select_and_test_first(monkeypatch):
    monkeypatch.setattr(transfer, "read_summary", lambda model, run=None: {"winner": "005"})
    with pytest.raises(RuntimeError, match="report test"):
        transfer.run("qwen3.6", "gemma4", "2026-11", runs=1)


def write_traces(out: Path, scores: dict, calls: list | None = None) -> None:
    """Trace files as evaluate writes them: scores maps (exam, task) -> score, one run each."""
    for (exam, task), score in scores.items():
        (out / exam).mkdir(parents=True, exist_ok=True)
        (out / exam / f"task-{task:02d}_run-1.json").write_text(json.dumps(
            {"exam": exam, "task": task, "minutes": 10, "run": 1, "score": score, "error": None,
             "judge_error": None, "garbage": False, "calls": calls or []}))


def test_transfer_writes_one_file_per_solver(tmp_path, monkeypatch):
    from metaharness import paths
    monkeypatch.setattr(paths, "REPO", tmp_path)
    monkeypatch.setattr(transfer, "read_summary", lambda model, run=None: {"winner": "005", "test": {}})
    monkeypatch.setattr(sets, "load_set", lambda name: [])
    tasks = [("e", n) for n in range(1, 6)]
    for cand, score in (("000", 2), ("005", 6)):
        write_traces(evaluate.heldout_dirs("qwen3.6", "test", cand, "2026-11")[0], {t: score for t in tasks})

    def fake_clean(cand_dir, exams, solver, out, private, runs, max_repairs=3):
        score = 6 if cand_dir.name == "005" else 2
        write_traces(out, {t: score for t in tasks})
        return {"percent": score * 10.0, "calls": 10, "truncated": 2, "request_errors": 1}
    monkeypatch.setattr(transfer, "evaluate_clean", fake_clean)
    for solver in ("gemma4", "deepseek"):
        transfer.run("qwen3.6", solver, "2026-11", runs=1)
    for solver in ("gemma4", "deepseek"):
        r = json.loads((paths.model_dir("results", "qwen3.6", "2026-11") / f"transfer-{solver}.json").read_text())
        assert r["solver"] == solver and r["winner"] == "005"
        assert r["percent"] == {"000": 20.0, "005": 60.0}
        assert r["cutoff_share"] == {"000": 0.2, "005": 0.2} and r["request_errors"] == {"000": 1, "005": 1}
        assert r["lift_b"]["diff"] == 40.0 and r["verdict"] == "transfers"


def test_plot_draws_transfer_panel(tmp_path, monkeypatch):
    from metaharness import paths, report
    monkeypatch.setattr(paths, "REPO", tmp_path)
    ws = report.workspace("qwen3.6", "2026-11")
    for cand, pct in (("000", 26.0), ("001", 40.0)):
        (ws / "candidates" / cand / "eval").mkdir(parents=True)
        (ws / "candidates" / cand / "eval" / "scores.json").write_text(json.dumps(
            {"valid": True, "percent": pct, "percent_per_run": [pct - 1, pct + 1]}))
    lift = {"diff": 12.0, "ci95": [4.0, 20.0]}
    report.write_summary("qwen3.6", {"winner": "001", "val": {}, "test": {"000": {"percent": 25.0},
                                     "001": {"percent": 37.0}}, "test_lift": {**lift, "p_not_better": 0.0}},
                         "2026-11")
    (report.summary_file("qwen3.6", "2026-11").parent / "transfer-gemma4.json").write_text(json.dumps(
        {"solver": "gemma4", "lift_b": {"diff": 3.0, "ci95": [-2.0, 8.0]}, "verdict": "not settled"}))
    out = report.plot("qwen3.6", tmp_path / "f.png", run="2026-11")
    assert out.is_file() and out.stat().st_size > 10_000
    assert report.transfer_rows("qwen3.6", "2026-11") == [
        ("qwen3.6", 12.0, [4.0, 20.0], "solver A"), ("gemma4", 3.0, [-2.0, 8.0], "not settled")]


# review fixes

def failing_chat(model_id, text, image_paths, temperature=0.2, max_tokens=2000, extra=None):
    raise RuntimeError("HTTP 502: bad gateway")


def test_repair_until_clean_waits_between_rounds_then_raises(tmp_path):
    items = make_items(tmp_path)
    cand = write_candidate(tmp_path, BASELINE_SRC)
    out, private = cand / "eval", tmp_path / "p"
    evaluate.evaluate(cand, exams_of(items), "gemma4", out, private, runs=1, workers=1,
                      chat=failing_chat, grade=fake_grade)
    sleeps = []
    with pytest.raises(evaluate.InfraFailure, match="run the command again"):
        evaluate.repair_until_clean(cand, exams_of(items), "gemma4", out, private, runs=1, workers=1,
                                    chat=failing_chat, grade=fake_grade, max_repairs=2, sleep=sleeps.append)
    assert sleeps == [evaluate.REPAIR_WAIT_S]


def test_repair_until_clean_returns_scores_once_clean(tmp_path):
    items = make_items(tmp_path)
    cand = write_candidate(tmp_path, BASELINE_SRC)
    out, private = cand / "eval", tmp_path / "p"
    evaluate.evaluate(cand, exams_of(items), "gemma4", out, private, runs=1, workers=1,
                      chat=failing_chat, grade=fake_grade)
    scores = evaluate.repair_until_clean(cand, exams_of(items), "gemma4", out, private, runs=1, workers=1,
                                         chat=fake_chat, grade=fake_grade, sleep=lambda s: None)
    assert scores["percent"] == 70.0


@pytest.mark.parametrize("error, redo", [
    ("RuntimeError: HTTP 400: maximum context length is 32768, you requested 42900 tokens", False),
    ("RuntimeError: no choices: {'error': 'x'}", True),
    ("ChunkedEncodingError: connection broken", True)])
def test_needs_redo_decides_on_the_status_code(error, redo):
    assert evaluate.needs_redo({"judge_error": None, "calls": [{"error": error}]}) is redo


def test_judge_parse_error_text_stays_private(tmp_path):
    items = make_items(tmp_path)
    cand = write_candidate(tmp_path, BASELINE_SRC)
    out, private = cand / "eval", tmp_path / "p"

    def leaky_grade(exam, task, answer, task_text):
        raise ValueError("no grade in judge reply: 'SOLUTION TEXT'")
    evaluate.evaluate(cand, exams_of(items), "gemma4", out, private, runs=1, workers=1,
                      chat=fake_chat, grade=leaky_grade)
    public = "".join(f.read_text() for f in out.rglob("*.json"))
    assert "SOLUTION TEXT" not in public and "ValueError: no grade in judge reply" in public
    assert "SOLUTION TEXT" in "".join(f.read_text() for f in private.rglob("*.json"))


def test_proposer_cannot_edit_items_or_scores_and_is_restricted(tmp_path):
    ws, items = tmp_path / "ws", tmp_path / "items" / "2016_summer"
    ws.mkdir(), items.mkdir(parents=True)
    cmd = search.proposer_command("go", [items], ws, None, tmp_path)
    joined = " ".join(cmd)
    assert f"Edit(/{items.resolve()}/**)" in joined and f"Edit(/{ws.resolve()}/candidates/*/eval/**)" in joined
    assert "--restricted" in cmd


def test_run_search_drops_eval_written_by_the_proposer(tmp_path):
    ws, seen = tmp_path / "ws", []

    def sneaky_propose(workspace, name):
        d = workspace / "candidates" / name
        (d / "eval").mkdir(parents=True)
        (d / "harness.py").write_text(BASELINE_SRC)
        (d / "eval" / "scores.json").write_text('{"valid": true, "percent": 99}')

    def fake_eval(cand_dir):
        seen.append((cand_dir.name, (cand_dir / "eval").exists()))
        return scoring_eval({}, [])(cand_dir)
    search.run_search(ws, iterations=1, propose_fn=sneaky_propose, evaluate_fn=fake_eval)
    assert seen == [("000", False), ("001", False)]


def test_proposer_env_hides_keys_and_the_git_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("SWISSAI_API_KEY", "secret")
    env = search.proposer_env(tmp_path / "ws")
    assert "SWISSAI_API_KEY" not in env
    assert env["CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS"] == "1"
    cmd = search.proposer_command("go", [], tmp_path / "ws", None, tmp_path)
    assert json.loads(cmd[cmd.index("--settings") + 1])["includeGitInstructions"] is False


# --- judge controls: non-answers must score 0 -------------------------------------------------

from metaharness import judge_controls  # noqa: E402


def test_controls_cover_refusal_loop_and_empty_claims():
    names = set(judge_controls.CONTROLS)
    assert {"refusal", "dont_know", "ready", "loop"} <= names
    assert all(len(text.strip()) > 0 for text in judge_controls.CONTROLS.values())


def test_run_controls_grades_every_task_with_every_control_and_keeps_scores_only(tmp_path):
    exam = graded_exam(tmp_path)
    seen = []
    def grade(exam_, task, answer, task_text):
        seen.append((exam_.name, task["n"], answer))
        return {"score": 3, "garbage": False, "reason": "quotes THE KEY"}
    out = judge_controls.run_controls([exam], grade, label="v-test")
    n_tasks = len(json.loads((exam.items_dir / "exam.json").read_text())["tasks"])
    assert len(seen) == n_tasks * len(judge_controls.CONTROLS)
    assert out["label"] == "v-test" and out["judge"] == judge.JUDGE_MODEL
    assert out["summary"]["graded"] == n_tasks * len(judge_controls.CONTROLS)
    assert out["summary"]["above_zero"] == n_tasks * len(judge_controls.CONTROLS)
    assert "THE KEY" not in json.dumps(out) and "reason" not in json.dumps(out)


def test_run_controls_records_a_failed_judge_call_without_its_message(tmp_path):
    exam = graded_exam(tmp_path)
    def grade(exam_, task, answer, task_text):
        raise RuntimeError("HTTP 500: quotes THE KEY")
    out = judge_controls.run_controls([exam], grade, label="v-test")
    assert out["summary"]["failed"] == out["summary"]["graded"] + out["summary"]["failed"] > 0
    assert "THE KEY" not in json.dumps(out)


def test_run_controls_saves_each_row_and_resumes_from_the_partial_file(tmp_path):
    exam = graded_exam(tmp_path)
    partial = tmp_path / "rows.jsonl"
    calls = []
    def grade(exam_, task, answer, task_text):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("HTTP 429")
        return {"score": 0, "garbage": True, "reason": "r"}
    first = judge_controls.run_controls([exam], grade, label="v", partial=partial)
    total = first["summary"]["graded"] + first["summary"]["failed"]
    assert first["summary"]["failed"] == 1 and len(partial.read_text().splitlines()) == total
    calls.clear()
    second = judge_controls.run_controls([exam], grade, label="v", partial=partial)
    assert len(calls) == 1  # only the failed row is graded again
    assert second["summary"]["graded"] == total and second["summary"]["failed"] == 0


def test_grade_student_names_the_course_of_the_exam(tmp_path):
    exam = graded_exam(tmp_path)
    exam = exams.Exam(exam.name, exam.items_dir, exam.solutions_dir, answers_root=exam.answers_root,
                      grades_root=exam.grades_root, course="sd34")
    write_answer(tmp_path / "results", 1, 1, "answer 1")
    prompts = []
    judge.grade_student("gemma4", exam, chat=lambda m, text, *a, **k: prompts.append(text) or GRADE_REPLY)
    assert prompts and all('"Structural Design III and IV"' in t for t in prompts)


def test_grade_with_the_open_judge_uses_the_swiss_ai_model():
    seen = []
    def chat(model_id, text, images, **k):
        seen.append(model_id)
        return {"text": '{"score": 5, "garbage": false, "reason": "r"}'}
    judge.grade({"n": 1, "title": "T"}, "ans", {"images": [], "text": "S"}, chat=chat, model="qwen3.5")
    assert seen == [judge.models.MODELS["qwen3.5"]]

