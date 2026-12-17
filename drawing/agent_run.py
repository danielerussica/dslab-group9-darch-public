"""Draw-to-solve agent, step by step. Every step resumes and prints scores only, never judge reasons.

python3 -m drawing.agent_run solve  --group tuning --drawers claude-sonnet glm5.3flash --runs 1 --date D
python3 -m drawing.agent_run score  --group tuning --drawers claude-sonnet glm5.3flash --runs 1 --date D
python3 -m drawing.agent_run report --group tuning --drawers claude-sonnet glm5.3flash --runs 1 --date D

Tasks: the drawing tasks of the drawing-only test (--tasks-date); only exam and task number are used, never
the reference text answer. Rollouts of open exams go to results/drawing-only/agent/<date>/, of held-out
exams to data/drawing-only/agent/<date>/; scores with judge reasons always to data/.
"""
import argparse
import json
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from baseline import exams, models
from drawing import agent, geometry_judge, report, run, tasks, viewer

DRAWERS = ("claude-opus", "claude-sonnet", "glm5.3flash", "qwen3.8fp8", "deepseek")
PER_DRAWER = 3  # at most this many rollouts at a time per drawer


def rollout_dir(exam_name: str, task_n: int, drawer: str, run_n: int, day: str) -> Path:
    return tasks.out_dir(exam_name, f"agent/{day}") / drawer / f"{exam_name}-task-{task_n:02d}" / f"run-{run_n}"


def private_dir(day: str) -> Path:
    return tasks.out_dir("", f"agent/{day}", private=True)


def score_file(exam_name: str, task_n: int, drawer: str, run_n: int, day: str) -> Path:
    return private_dir(day) / "scores" / drawer / f"{exam_name}-task-{task_n:02d}" / f"run-{run_n}.json"


def _jobs(a, rows):
    for row in rows:
        for drawer in a.drawers:
            for r in range(1, a.runs + 1):
                yield row["exam"], row["task"], drawer, r


def cmd_solve(a, solve_fn=agent.solve, rows=None, load_task=run._task) -> None:
    rows = rows if rows is not None else run._rows(a.group, a.tasks_date)
    gates = defaultdict(lambda: threading.Semaphore(PER_DRAWER))

    def one(job):
        exam_name, n, drawer, r = job
        out = rollout_dir(exam_name, n, drawer, r, a.date)
        if (out / "meta.json").is_file():
            return
        with gates[drawer]:
            try:
                exam, task = load_task(exam_name, n)  # the task from the exam's manifest: no answer in it
                m = solve_fn(exam, task, drawer, out)
                print(f"{exam_name} task {n:2} {drawer} run {r}: {m.get('turns')} turns, {m.get('stopped')}, "
                      f"{m.get('elements')} elements, answered {m.get('answered')}", flush=True)
            except Exception as exc:  # keep the other rollouts going; the type is enough to debug
                print(f"{exam_name} task {n:2} {drawer} run {r}: FAILED {type(exc).__name__}: {exc}", flush=True)
    jobs = list(_jobs(a, rows))
    for d in a.drawers:  # create the gates before the threads start
        gates[d]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(one, jobs))


def cmd_score(a, rows=None, geometry=geometry_judge.grade_drawing, text_judge=None) -> None:
    from baseline import judge
    text_judge = text_judge or judge.grade
    rows = rows if rows is not None else run._rows(a.group, a.tasks_date)

    def one(job):
        exam_name, n, drawer, r = job
        out, f = rollout_dir(exam_name, n, drawer, r, a.date), score_file(exam_name, n, drawer, r, a.date)
        if not (out / "meta.json").is_file() or f.is_file():
            return
        exam, task = run._task(exam_name, n)
        try:
            g = geometry(exam, task, json.loads((out / "final.json").read_text()))
        except Exception as exc:
            g = {"score": None, "error": type(exc).__name__}
        answer = (out / "answer.txt").read_text() if (out / "answer.txt").is_file() else ""
        try:
            t = text_judge(task, answer, exam.reference(task), task_text=(exam.items_dir / task["text"]).read_text(),
                           course=exams.courses()[exam.course]["name"])
        except Exception as exc:  # a failed grade counts 0 in the report
            t = {"score": None, "error": type(exc).__name__}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"geometry": g, "answer": t}, indent=1, ensure_ascii=False))
        print(f"{exam_name} task {n:2} {drawer} run {r}: geometry {g.get('score')}, answer {t.get('score')}", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(one, list(_jobs(a, rows))))


def _rows_scored(a, rows) -> list[dict]:
    out = []
    for exam_name, n, drawer, r in _jobs(a, rows):
        d, f = rollout_dir(exam_name, n, drawer, r, a.date), score_file(exam_name, n, drawer, r, a.date)
        if not (d / "meta.json").is_file():
            continue
        s = json.loads(f.read_text()) if f.is_file() else {}
        out.append({"exam": exam_name, "task": n, "drawer": drawer, "run": r, "dir": d,
                    "geometry": (s.get("geometry") or {}).get("score"), "answer": (s.get("answer") or {}).get("score"),
                    "scored": f.is_file()})
    return out


def _mean_line(rows: list[dict], key: str, none_is_zero: bool) -> str:
    by = defaultdict(list)
    for x in rows:
        v = x[key] if x[key] is not None else (0 if none_is_zero else None)
        if v is not None:
            by[f"{x['exam']}/{x['task']}"].append(v)
    if not by:
        return "- | - "
    m, lo, hi = report.bootstrap_mean(by)
    return f"{m:.2f} | [{lo:.2f}, {hi:.2f}] "


def cmd_report(a, rows=None) -> Path:
    rows = rows if rows is not None else run._rows(a.group, a.tasks_date)
    scored = _rows_scored(a, rows)
    lines = ["# Draw-to-solve agent", "", "| Drawer | Rollouts | Geometry (0-10) | 95 % interval | Answer (0-10) | 95 % interval |",
             "|---|---|---|---|---|---|"]
    for drawer in a.drawers:
        rs = [x for x in scored if x["drawer"] == drawer and x["scored"]]
        lines.append(f"| {drawer} | {len(rs)} | {_mean_line(rs, 'geometry', False)}| {_mean_line(rs, 'answer', True)}|")
    lines += ["", "Geometry: the geometry judge on the final drawing (tasks without a comparable solution layout left out). "
              "Answer: baseline/judge.py on the written answer; a failed grade or a missing answer counts 0."]
    out = exams.REPO / "results" / "drawing-only" / "agent" / a.date / a.group
    out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    for x in scored:
        viewer.write_rollout(x["dir"], {"geometry": x["geometry"], "answer": x["answer"]} if x["scored"] else None)
    held = {x["exam"] for x in scored if exams.spec().get(x["exam"], {}).get("heldout", True)}
    for folder, keep in ((out, lambda x: x["exam"] not in held), (private_dir(a.date) / a.group, lambda x: True)):
        folder.mkdir(parents=True, exist_ok=True)
        idx = [x | {"href": os.path.relpath(Path(x["dir"], "viewer.html"), folder)}
               for x in scored if keep(x)]
        (folder / "index.html").write_text(viewer.index_html(idx))
    print("\n".join(lines))
    return out


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["solve", "score", "report"])
    p.add_argument("--group", choices=["tuning", "measure"], default="tuning")
    p.add_argument("--drawers", nargs="+", default=list(DRAWERS), choices=DRAWERS)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--date", default=date.today().isoformat())
    p.add_argument("--tasks-date", default="2026-11-21")
    a = p.parse_args(argv)
    models.load_env()
    {"solve": cmd_solve, "score": cmd_score, "report": cmd_report}[a.step](a)


if __name__ == "__main__":
    main(sys.argv[1:])
