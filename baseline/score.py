"""Aggregate judge grades into per-model exam scores.

One exam:  python3 -m baseline.score --exam 2010_spring
           prints a table and writes data/baseline/grades/<exam>/summary.json.
All exams: python3 -m baseline.score --all
           writes the leaderboard to results/baseline/ (scores only, no judge reasons).
Reads data/baseline/grades/<exam>/<model>_run-R.json (written by the judge, one file per model and run)
and the minutes per task from baseline/exams.json.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

from baseline import exams

LEADERBOARD_DIR = exams.REPO / "results" / "baseline"


def exam_minutes(exam: str) -> dict:
    """Task -> minutes of one exam, from exams.json."""
    return {t["n"]: t["minutes"] for t in exams.spec()[exam]["tasks"]}


MAX_TASK_SCORE = 10  # the judge grades every task from 0 to MAX_TASK_SCORE


def exam_percent(grades: dict, minutes: dict) -> float:
    """Percent of weighted points, not rounded. grades: task -> 0..10. minutes: task -> weight w_t.

    S = 100 * sum_t(p_t * w_t) / P_max, with P_max = MAX_TASK_SCORE * sum_t(w_t): each weight is applied
    once, in the numerator and in the denominator. A task with no grade counts as 0; a grade for a task
    that minutes does not list is ignored."""
    p_max = MAX_TASK_SCORE * sum(minutes.values())
    got = sum(grades.get(t, 0) * w for t, w in minutes.items())
    return 100 * got / p_max


def exam_score(grades: dict, minutes: dict) -> float:
    """exam_percent rounded to 0.1, as the leaderboard shows it."""
    return round(exam_percent(grades, minutes), 1)


def eth_grade(percent: float) -> float:
    """Linear 1..6 scale, 6 at 100 %, 4 at 60 %. Our own convention, not the chair's."""
    return round(max(1.0, min(6.0, 1 + 5 * percent / 100)), 2)


def summarize(judge_dir: Path, minutes: dict) -> list[dict]:
    """One row per judge file: model, run, exam percent, ETH grade, garbage count, ungraded tasks, per-task scores.

    An ungraded task counts as 0 in the percent, and "missing" says how many there are.
    """
    rows = []
    for f in sorted(judge_dir.glob("*_run-*.json")):
        j = json.loads(f.read_text())
        grades = {int(k): v["score"] for k, v in j["tasks"].items()}
        pct = exam_score(grades, minutes)
        rows.append({"model": j["model"], "run": j["run"], "judge": j.get("judge"), "percent": pct,
                     "grade": eth_grade(pct),
                     "garbage": sum(1 for v in j["tasks"].values() if v.get("garbage")),
                     "missing": sum(1 for t in minutes if t not in grades),
                     "per_task": grades})
    return rows


def leaderboard(grades_root: Path, minutes_of=exam_minutes) -> list[dict]:
    """One row per model and exam, as the mean over runs. Reads every exam folder in grades_root."""
    rows = []
    for exam_dir in sorted(d for d in grades_root.iterdir() if d.is_dir()):
        runs = summarize(exam_dir, minutes_of(exam_dir.name))
        for model in sorted({r["model"] for r in runs}):
            mine = [r for r in runs if r["model"] == model]
            pct = round(mean(r["percent"] for r in mine), 1)
            rows.append({"model": model, "exam": exam_dir.name, "runs": len(mine), "percent": pct,
                         "percent_per_run": ";".join(str(r["percent"]) for r in mine),
                         "grade": eth_grade(pct),
                         "garbage": sum(r["garbage"] for r in mine),
                         "missing": sum(r["missing"] for r in mine),
                         "judge": ";".join(sorted({str(r["judge"]) for r in mine}))})
    return rows


def leaderboard_table(rows: list[dict]) -> str:
    """Markdown: one row per model, best first, one column per exam. A star marks ungraded tasks."""
    exams = sorted({r["exam"] for r in rows})
    by_model = {m: {r["exam"]: r for r in rows if r["model"] == m} for m in {r["model"] for r in rows}}
    overall = {m: round(mean(r["percent"] for r in e.values()), 1) for m, e in by_model.items()}
    lines = ["| Model | Exams | Mean % | ETH grade | " + " | ".join(exams) + " |",
             "|---|---|---|---|" + "---|" * len(exams)]
    for m in sorted(by_model, key=lambda m: (-overall[m], m)):
        cells = [f"{e[x]['percent']}{'*' if e[x]['missing'] else ''}" if x in (e := by_model[m]) else "–"
                 for x in exams]
        lines.append(f"| {m} | {len(by_model[m])} | {overall[m]} | {eth_grade(overall[m])} | "
                     + " | ".join(cells) + " |")
    judges = sorted({j for r in rows for j in r["judge"].split(";")})
    lines += ["", f"Mean over the exams each model has, each exam as the mean over runs. Judge: {', '.join(judges)}.",
              "`*`: at least one task has no grade and counts as 0. `–`: not run. "
              "Compare means only between models with the same number of exams."]
    return "\n".join(lines) + "\n"


def write_leaderboard(grades_root: Path, out_dir: Path, minutes_of=exam_minutes) -> list[Path]:
    """Write leaderboard.csv (one row per model and exam) and leaderboard.md to out_dir."""
    rows = leaderboard(grades_root, minutes_of)
    if not rows:
        raise FileNotFoundError(f"no grade files in {grades_root}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "leaderboard.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "leaderboard.md").write_text(leaderboard_table(rows))
    return [out_dir / "leaderboard.csv", out_dir / "leaderboard.md"]


def main(argv: list[str]) -> None:
    """Command line entry point: score one exam, or write the leaderboard over all exams."""
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exam")
    mode.add_argument("--all", action="store_true", help="write the leaderboard over all exams")
    p.add_argument("--grades", type=Path, default=exams.GRADES, help="folder with one subfolder per exam")
    p.add_argument("--out", type=Path, default=LEADERBOARD_DIR, help="--all writes the leaderboard here")
    a = p.parse_args(argv)
    if a.all:
        for f in write_leaderboard(a.grades, a.out):
            print(f"wrote {f}")
        return
    minutes = exam_minutes(a.exam)
    judge_dir = a.grades / a.exam
    rows = summarize(judge_dir, minutes)
    print(f"{'model':12} {'run':>3} {'%':>6} {'grade':>5} {'garbage':>7}  per task 1..12")
    for r in rows:
        tasks = " ".join(f"{r['per_task'].get(n, 0):>2}" for n in sorted(minutes))
        print(f"{r['model']:12} {r['run']:>3} {r['percent']:>6} {r['grade']:>5} {r['garbage']:>7}  {tasks}")
    (judge_dir / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
