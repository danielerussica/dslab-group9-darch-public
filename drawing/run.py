"""Drawing-only test, step by step. Every step resumes and prints scores only, never judge reasons.

python3 -m drawing.run tasks    --group tuning|measure     # pick the tasks and their reference answers
python3 -m drawing.run controls                            # judge controls on tuning tasks: PASS or STOP
python3 -m drawing.run draw     --group tuning --drawers qwen3.8fp8 glm5.3flash --versions v0 v1 --runs 2
python3 -m drawing.run grade    --group tuning
python3 -m drawing.run report   --group tuning
python3 -m drawing.run grade    --group tuning --judge v2   # the judge pipeline (drawing/judge2.py)

Files of held-out exams, answers, judge reasons and per-task scores stay under data/drawing-only/<date>/;
drawings of open exams and the aggregate REPORT.md go to results/drawing-only/<date>/.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from statistics import mean

from PIL import Image

from baseline import exams, models
from drawing import canvas, harness, judge, judge2, report, tasks

DRAWERS = ("claude-opus", "claude-sonnet", "glm5.3flash", "qwen3.8fp8", "deepseek")
GROUPS = {"tuning": tasks.TUNING_EXAMS, "measure": tasks.MEASURE_EXAMS}
TEXT_GRADES = 3


def _private(day: str) -> Path:
    return tasks.out_dir("", day, private=True)


def _task(exam_name: str, n: int) -> tuple:
    exam = exams.load(exam_name)
    return exam, next(t for t in json.loads((exam.items_dir / "exam.json").read_text())["tasks"] if t["n"] == n)


def _rows(group: str, day: str) -> list[dict]:
    return json.loads((_private(day) / f"tasks-{group}.json").read_text())


def _draw_dir(row: dict, drawer: str, version: str, run: int, day: str) -> Path:
    return (tasks.out_dir(row["exam"], day) / "draw" / version / drawer / f"{row['exam']}-task-{row['task']:02d}"
            / f"run-{run}")


def _grade_file(draw_dir: Path, day: str, judge_version: str = "v1") -> Path:
    rel = draw_dir.relative_to(draw_dir.parents[3])  # <version>/<drawer>/<exam>-task-NN/run-R
    folder = "grades" if judge_version == "v1" else "grades-judge2"
    return _private(day) / folder / rel.parent / f"{rel.name}.json"


def _sheet_dir() -> Path:
    """Solution sheets of judge v2: one per task, shared by all dates, checked by a human."""
    return exams.REPO / "data" / "drawing-only" / "judge2-sheets"


def cmd_tasks(a) -> None:
    rows = tasks.select(GROUPS[a.group])
    out = _private(a.date) / f"tasks-{a.group}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    for r in rows:
        print(f"{r['exam']:18} task {r['task']:2}  {r['title'][:40]:40}  ref {r['model']} run {r['run']}: {r['score']}/10")
    print(f"{len(rows)} tasks -> {out}")


def _jobs(a):
    for row in _rows(a.group, a.date):
        for drawer in a.drawers:
            for version in a.versions:
                for run in range(1, a.runs + 1):
                    yield row, drawer, version, run


def cmd_draw(a) -> None:
    def one(job):
        row, drawer, version, run = job
        out = _draw_dir(row, drawer, version, run, a.date)
        if (out / "meta.json").is_file():
            return
        try:
            exam, task = _task(row["exam"], row["task"])
            m = harness.draw(exam, task, row["text"], drawer, version, out)
            print(f"{row['exam']} task {row['task']:2} {drawer} {version} run {run}: {m['calls']} calls, "
                  f"{m['elements']} elements, {m['stopped']}, failure {m['failure']}", flush=True)
        except Exception as exc:  # keep the other drawings going; the type is enough to debug
            print(f"{row['exam']} task {row['task']:2} {drawer} {version} run {run}: FAILED {type(exc).__name__}",
                  flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(one, list(_jobs(a))))


def _text_grades(row: dict, day: str) -> list[dict]:
    f = _private(day) / "text-grades" / f"{row['exam']}-task-{row['task']:02d}.json"
    if f.is_file():
        return json.loads(f.read_text())
    exam, task = _task(row["exam"], row["task"])
    grades = []
    for _ in range(TEXT_GRADES):
        try:
            grades.append(judge.grade_text(exam, task, row["text"]))
        except Exception as exc:
            grades.append({"score": None, "error": type(exc).__name__})
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(grades, indent=1))
    return grades


def _grade_drawing(row: dict, draw_dir: Path, day: str, judge_version: str = "v1") -> dict:
    f = _grade_file(draw_dir, day, judge_version)
    if f.is_file():
        return json.loads(f.read_text())
    exam, task = _task(row["exam"], row["task"])
    pngs = sorted(draw_dir.glob("final-*.png"))
    try:
        if judge_version == "v1":
            g = judge.grade_drawing(exam, task, pngs)
        else:
            g = judge2.grade_drawing(exam, task, json.loads((draw_dir / "final.json").read_text()), pngs,
                                     judge2.page_px_per_cm(exam, task), _sheet_dir())
    except Exception as exc:
        g = {"score": None, "error": type(exc).__name__}
    v1 = _grade_file(draw_dir, day)
    if judge_version != "v1" and v1.is_file() and "faithful" in json.loads(v1.read_text()):
        g |= {k: json.loads(v1.read_text()).get(k) for k in ("faithful", "failures")}  # same check, not repeated
    else:
        try:
            g |= judge.check_faithful((exam.items_dir / task["text"]).read_text(), row["text"], pngs)
        except Exception as exc:
            g |= {"faithful": None, "failures": [], "faithful_error": type(exc).__name__}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(g, indent=1))
    return g


def _sheets(exam_tasks) -> None:
    """Judge v2 sheets first, one task at a time, so parallel grades of a task share one sheet."""
    for exam_name, n in exam_tasks:
        exam, task = _task(exam_name, n)
        try:
            judge2.sheet(exam, task, _sheet_dir(), judge.default_chat)
        except Exception as exc:
            print(f"{exam_name} task {n}: no solution sheet ({type(exc).__name__})", flush=True)


def _scores(a) -> list[dict]:
    """One score row per finished drawing (grading what is missing)."""
    scores, no_text = [], []
    jobs = [j for j in _jobs(a) if (_draw_dir(j[0], j[1], j[2], j[3], a.date) / "meta.json").is_file()]
    if a.judge == "v2":
        _sheets(sorted({(j[0]["exam"], j[0]["task"]) for j in jobs}))

    def one(job):
        row, drawer, version, run = job
        texts = [g["score"] for g in _text_grades(row, a.date) if g.get("score") is not None]
        g = _grade_drawing(row, _draw_dir(row, drawer, version, run, a.date), a.date, a.judge)
        return {"exam": row["exam"], "task": row["task"], "run": run, "drawer": drawer, "version": version,
                "drawing": g.get("score"), "text_mean": mean(texts) if texts else None,
                "faithful": g.get("faithful"), "failures": g.get("failures", [])}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for s in pool.map(one, jobs):
            if s["text_mean"] is None:
                no_text.append(f"{s['exam']} task {s['task']}")
                continue
            scores.append(s)
            print(f"{s['exam']} task {s['task']:2} {s['drawer']} {s['version']} run {s['run']}: "
                  f"drawing {s['drawing']}, text {s['text_mean']:.1f}, faithful {s['faithful']}", flush=True)
    for t in sorted(set(no_text)):
        print(f"{t}: no text grade, left out")
    return scores


def cmd_grade(a) -> None:
    _scores(a)


def cmd_report(a) -> None:
    sub = a.group if a.judge == "v1" else f"{a.group}-judge2"
    rows = report.write_report(_scores(a), exams.REPO / "results" / "drawing-only" / a.date / sub,
                               _private(a.date) / sub)
    for r in rows:
        print(f"{r['drawer']:14} {r['version']}: loss {r['mean_loss']} {r['ci95']}, {r['tasks']} tasks, "
              f"faithful {r['faithful_share']:.0%}, failed grades {r['failed_grades']}")


def cmd_controls(a) -> None:
    """Claude Sonnet v0 draws the tuning tasks; each drawing and its three controls (blank, random, shifted)
    are graded 3 times; judge.control_means and judge.controls_pass decide PASS or STOP."""
    out = _private(a.date) / "controls"
    a.group, a.drawers, a.versions, a.runs = "tuning", ["claude-sonnet"], ["v0"], 1
    cmd_draw(a)
    graded = []
    for i, row in enumerate(_rows("tuning", a.date)):
        d = _draw_dir(row, "claude-sonnet", "v0", 1, a.date)
        exam, task = _task(row["exam"], row["task"])
        pngs = sorted(d.glob("final-*.png"))
        pages = [canvas.fit(Image.open(p)) for p in tasks.canvas_pages(exam, task)]
        kinds = {"faithful": pngs}
        for kind, cspec in judge.controls(pages[0], json.loads((d / "final.json").read_text()), seed=i).items():
            kd = out / f"{row['exam']}-task-{row['task']:02d}" / kind
            kd.mkdir(parents=True, exist_ok=True)
            kinds[kind] = [kd / f"final-{p}.png" for p in range(len(pages))]
            for p, page in enumerate(pages):
                canvas.render(page, cspec, page_index=p).save(kinds[kind][p])
        g = {}
        for kind, kpngs in kinds.items():
            g[kind] = []
            for _ in range(3):
                try:
                    g[kind].append(judge.grade_drawing(exam, task, kpngs)["score"])
                except Exception:
                    g[kind].append(0)
        graded.append(g)
        print(f"{row['exam']} task {row['task']:2}: " + ", ".join(f"{k} {v}" for k, v in g.items()), flush=True)
    means = judge.control_means(graded)
    (out / "controls.json").write_text(json.dumps({"means": means, "graded": graded}, indent=1))
    print("means", means, "->", "PASS" if means["drawings"] and judge.controls_pass(means) else "STOP")


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["tasks", "controls", "draw", "grade", "report"])
    p.add_argument("--group", choices=sorted(GROUPS), default="tuning")
    p.add_argument("--drawers", nargs="+", default=list(DRAWERS), choices=DRAWERS)
    p.add_argument("--versions", nargs="+", default=["v0"], choices=harness.VERSIONS)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--date", default=date.today().isoformat())
    p.add_argument("--judge", choices=["v1", "v2"], default="v1", help="v2: the judge pipeline in drawing/judge2.py")
    a = p.parse_args(argv)
    models.load_env()
    {"tasks": cmd_tasks, "controls": cmd_controls, "draw": cmd_draw, "grade": cmd_grade,
     "report": cmd_report}[a.step](a)


if __name__ == "__main__":
    main(sys.argv[1:])
