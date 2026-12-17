"""Points lost by answering on the page: per drawer and version, a mean over tasks with a bootstrap interval.

A score row: exam, task, run, drawer, version, drawing (0-10, or None when the judge failed: counts 0),
text_mean (the same judge's mean grade of the text answer), faithful, failures.
The test assumes a correct text answer: a task whose text answer scores below tasks.MIN_SCORE on the drawing
parts is left out of the loss table and listed under the table.
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from drawing.tasks import MIN_SCORE

KEEP = ("exam", "task", "run", "drawer", "version", "drawing", "text_mean", "faithful", "failures")


def bootstrap_mean(values_by_task: dict, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Mean over tasks of the per-task mean, and a 95 % interval from resampling tasks."""
    task_means = [mean(v) for v in values_by_task.values()]
    rng = random.Random(seed)
    boots = sorted(mean(rng.choice(task_means) for _ in task_means) for _ in range(n))
    return mean(task_means), boots[int(0.025 * n)], boots[int(0.975 * n) - 1]


def loss_table(scores: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for s in scores:
        groups[(s["drawer"], s["version"])].append(s)
    rows = []
    for (drawer, version), rs in sorted(groups.items()):
        by_task = defaultdict(list)
        for s in rs:
            by_task[f"{s['exam']}/{s['task']}"].append(s["text_mean"] - (s["drawing"] or 0))
        m, lo, hi = bootstrap_mean(by_task)
        rows.append({"drawer": drawer, "version": version, "tasks": len(by_task), "drawings": len(rs),
                     "mean_loss": round(m, 2), "ci95": [round(lo, 2), round(hi, 2)],
                     "failed_grades": sum(s["drawing"] is None for s in rs),
                     "faithful_share": round(mean(bool(s["faithful"]) for s in rs), 2),
                     "failures": dict(Counter(f for s in rs for f in s["failures"]))})
    return rows


def _chart(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{r['drawer']} {r['version']}" for r in rows]
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(rows) + 1.5))
    ax.barh(labels, [r["mean_loss"] for r in rows], color="#2A78D6",
            xerr=[[r["mean_loss"] - r["ci95"][0] for r in rows], [r["ci95"][1] - r["mean_loss"] for r in rows]])
    ax.axvline(0, color="#52514E", lw=0.8)
    ax.set_xlabel("points lost by answering on the page (0-10 per task, 95 % interval)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(scores: list[dict], results_dir: Path, data_dir: Path) -> list[dict]:
    """REPORT.md and the chart (aggregates only) to results_dir; per-task scores, without reasons, to data_dir."""
    results_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "scores.json").write_text(json.dumps([{k: s[k] for k in KEEP} for s in scores], indent=1))
    kept = [s for s in scores if s["text_mean"] >= MIN_SCORE]
    left_out = sorted({(s["exam"], s["task"], s["text_mean"]) for s in scores if s["text_mean"] < MIN_SCORE})
    rows = loss_table(kept)
    lines = ["# Drawing-only test: points lost by answering on the page", "",
             "| Drawer | Version | Tasks | Drawings | Mean loss | 95 % interval | Faithful | Failed grades | Failures |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fails = ", ".join(f"{k} {v}" for k, v in sorted(r["failures"].items())) or "-"
        lines.append(f"| {r['drawer']} | {r['version']} | {r['tasks']} | {r['drawings']} | {r['mean_loss']} | "
                     f"[{r['ci95'][0]}, {r['ci95'][1]}] | {r['faithful_share']:.0%} | {r['failed_grades']} | {fails} |")
    if left_out:
        lines += ["", f"Left out: the text answer scores below {MIN_SCORE} on the drawing parts, so the premise "
                  "(a correct text answer) does not hold:"]
        lines += [f"- {e} task {t}: text grade {m:.1f}" for e, t, m in left_out]
    (results_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    if rows:
        _chart(rows, results_dir / "points-lost.png")
    return rows
