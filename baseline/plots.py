"""Plots of the baseline scores, for the report.

Run from the repo root, with .venv active:
    python3 -m baseline.plots
    python3 -m baseline.plots --show     # also open the plots in a window

Writes PNG files to results/baseline/plots/ and PDF files (for LaTeX) to docs/report/figures/:
1. overall: mean exam score per model, with its 95 % Student t interval over the 16 exam means.
2. categories: score per model in each task category (drawing, calculation, conceptual), all tasks,
   each task split over the categories by its weights in task_categories.json.
3. pure_categories: the same, but only with the tasks where one category weight is >= 0.8.

Scores follow score.py and the leaderboard: an exam score is the minute-weighted mean of its tasks, and a model's
score is the mean over the 16 exams, so every exam counts equally. Each task score is the mean of the three runs.
A task with no grade counts as 0. Grades are the judge's, also the flagged ones.
Overall plot: bars and whiskers come from stats.analyse (the same numbers as the report tables): the mean of the
16 exam means and mean +- t(0.975, 15) * SD(exam means) / sqrt(16). Not clipped.
Category plots: a category score is a weighted mean over tasks (task weight = minutes / exam minutes, times the
task's category weight), so the exam-level t interval does not apply. Their intervals stay +-1.96 analytic
standard errors with the tasks taken as independent:
SE = sqrt(n / (n - 1) * sum(w_i^2 * (s_i - mean)^2)) / sum(w_i), over the n tasks with weight > 0. Clipped to 0..100.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from baseline import exams, score, stats

CATEGORIES_FILE = exams.HERE / "task_categories.json"
CATEGORIES = ["drawing", "calculation", "conceptual"]
PNG_DIR = score.LEADERBOARD_DIR / "plots"
PDF_DIR = exams.REPO / "docs" / "report" / "figures"
PURE_THRESHOLD = 0.8
Z = 1.96  # 95 % interval

NAMES = stats.NAMES  # short model name -> name in the report

# Colors: the first slots of a colour-blind-safe categorical palette (the same as the report's TikZ figures).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CATEGORY_COLORS = {"drawing": BLUE, "calculation": ORANGE, "conceptual": AQUA}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7, "pdf.fonttype": 42})


# ---------------------------------------------------------------- data

def tasks() -> tuple[list, np.ndarray]:
    """All tasks as (exam, n), in exams.json order, and their weights: minutes / minutes of the exam.

    The weights of one exam sum to 1, so a weighted mean over tasks is the mean over exams of the exam scores."""
    spec = exams.spec()
    keys = [(e, t["n"]) for e, x in spec.items() for t in x["tasks"]]
    weights = np.array([t["minutes"] / sum(u["minutes"] for u in x["tasks"])
                        for x in spec.values() for t in x["tasks"]])
    return keys, weights


def task_scores(grades_root: Path, keys: list) -> tuple[dict, dict]:
    """model -> array of task scores 0..1 (mean over runs), and model -> array of the flagged part of them."""
    runs = defaultdict(lambda: defaultdict(list))  # model -> (exam, n) -> [(score, flagged)] per run
    for f in sorted(grades_root.glob("*/*_run-*.json")):
        j = json.loads(f.read_text())
        exam = f.parent.name
        for (e, n) in keys:
            if e == exam:
                g = j["tasks"].get(str(n))
                runs[j["model"]][(e, n)].append((g["score"] / 10, "flag" in g) if g else (0.0, False))
    scores, flagged = {}, {}
    for model, by_task in runs.items():
        scores[model] = np.array([np.mean([s for s, _ in by_task[k]]) for k in keys])
        flagged[model] = np.array([np.mean([s if fl else 0 for s, fl in by_task[k]]) for k in keys])
    return scores, flagged


def category_weights(keys: list, pure: bool) -> dict:
    """category -> array with the weight of each task in it.

    pure=False: the weights of task_categories.json. pure=True: 1 for the tasks with one weight >= PURE_THRESHOLD
    in that category, else 0, so the other tasks drop out."""
    data = json.loads(CATEGORIES_FILE.read_text())["exams"]
    w = {(e, t["n"]): t["weights"] for e, x in data.items() for t in x["tasks"]}
    out = {}
    for c in CATEGORIES:
        if pure:
            out[c] = np.array([1.0 if w[k][c] >= PURE_THRESHOLD else 0.0 for k in keys])
        else:
            out[c] = np.array([w[k][c] for k in keys])
    return out


def weighted(scores: np.ndarray, weights: np.ndarray) -> float:
    """Weighted mean in %."""
    return float(100 * (scores * weights).sum() / weights.sum())


def standard_error(scores: np.ndarray, weights: np.ndarray) -> float:
    """Analytic standard error of the weighted mean in %, with the tasks (weight > 0) taken as independent."""
    use = weights > 0
    s, w = scores[use], weights[use]
    n = len(s)
    m = (w * s).sum() / w.sum()
    return float(100 * np.sqrt(n / (n - 1) * (w ** 2 * (s - m) ** 2).sum()) / w.sum())


def interval(scores: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """95 % interval: weighted mean +- Z standard errors, clipped to 0..100."""
    m, se = weighted(scores, weights), standard_error(scores, weights)
    return max(0.0, m - Z * se), min(100.0, m + Z * se)


# ---------------------------------------------------------------- plots

def style(ax, ymax: float = 100) -> None:
    """Recessive axes for vertical bars: a light y grid behind the bars, no top or right frame."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK, length=2, width=0.6)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, ymax)


TASK_SE_LABEL = "95 % interval (±1.96 standard errors over tasks)"
EXAM_T_LABEL = "95 % Student t interval over the 16 exam means"


def whiskers(ax, values: list, cis: list, xs, label: str = TASK_SE_LABEL) -> None:
    """95 % interval as a thin vertical line with caps."""
    lo = [v - c[0] for v, c in zip(values, cis)]
    hi = [c[1] - v for v, c in zip(values, cis)]
    ax.errorbar(xs, values, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8,
                label=label)


def save(fig, name: str, png_dir: Path, pdf_dir: Path) -> None:
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(pdf_dir / f"{name}.pdf", bbox_inches="tight")


def plot_overall(overall: dict, ci: dict, order: list[str]):
    """One column wide. A bar per model, best on the left: the mean exam score, whiskers its 95 % t interval.
    No value labels: the report's results table gives the numbers."""
    fig, ax = plt.subplots(figsize=(3.35, 2.7))
    xs = np.arange(len(order))
    values = [overall[m] for m in order]
    ax.bar(xs, values, width=0.62, color=BLUE)
    whiskers(ax, values, [ci[m] for m in order], xs, label=EXAM_T_LABEL)
    style(ax, ymax=75)
    ax.set_xticks(xs, [NAMES.get(m, m) for m in order], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Mean exam score (% of points)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.25, -0.42), ncol=2, frameon=False, handlelength=1.4,
              columnspacing=1.0)
    return fig


def plot_categories(cats: dict, order: list[str], counts: dict | None = None, note: str | None = None):
    """Page wide. One panel per category, a bar per model (same order as the overall plot), best on the left.
    No whiskers: the category scores are shown without uncertainty.

    Color shows the category, the panel title names it; the score axis sits on the left of the first panel."""
    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(7.0, 2.5), sharey=True)
    xs = np.arange(len(order))
    for ax, c in zip(axes, CATEGORIES):
        values = [cats[m][c] for m in order]
        ax.bar(xs, values, width=0.62, color=CATEGORY_COLORS[c])
        style(ax)
        title = c.capitalize() + (f" ({counts[c]} tasks)" if counts else "")
        ax.set_title(title, loc="left", color=INK, fontweight="bold")
        ax.set_xticks(xs, [NAMES.get(m, m) for m in order], rotation=45, ha="right", rotation_mode="anchor")
    axes[0].set_ylabel("Score (% of points)")
    fig.tight_layout(w_pad=1.0)
    if note:
        fig.text(0.0, -0.02, note, fontsize=7, color=INK_MUTED, ha="left", va="top")
    return fig


# ---------------------------------------------------------------- main

def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grades", type=Path, default=exams.GRADES, help="folder with one subfolder per exam")
    p.add_argument("--png", type=Path, default=PNG_DIR, help="folder for the PNG files")
    p.add_argument("--pdf", type=Path, default=PDF_DIR, help="folder for the PDF files of the report")
    p.add_argument("--show", action="store_true", help="also open the plots in a window")
    a = p.parse_args(argv)
    if not a.show:
        plt.switch_backend("Agg")  # write files only, no window

    keys, weights = tasks()
    scores, flagged = task_scores(a.grades, keys)
    result = stats.analyse(stats.run_scores(a.grades))
    t_int = {m: r["t_interval"] for m, r in result["models"].items()}
    overall = {m: t["mean"] for m, t in t_int.items()}
    ci = {m: (t["lo"], t["hi"]) for m, t in t_int.items()}
    flag = {m: weighted(f, weights) for m, f in flagged.items()}
    for m, s in scores.items():  # the task-level path must give the same means as the exam-level one
        assert abs(weighted(s, weights) - overall[m]) < 1e-9, m
    order = sorted(overall, key=lambda m: (-overall[m], m))

    results = {}
    for pure in (False, True):
        cw = category_weights(keys, pure)
        results[pure] = (
            {m: {c: weighted(s, weights * cw[c]) for c in CATEGORIES} for m, s in scores.items()},
            {m: {c: interval(s, weights * cw[c]) for c in CATEGORIES} for m, s in scores.items()},
            {c: int((cw[c] == 1.0).sum()) for c in CATEGORIES},
        )

    print(f"{'model':12} {'score':>6} {'95% t interval':>15} {'flagged':>7}")
    for m in order:
        print(f"{m:12} {overall[m]:6.1f} {ci[m][0]:6.1f}-{ci[m][1]:<6.1f} {flag[m]:7.1f}")
    for pure, label in ((False, "all tasks, split by weight"),
                        (True, f"pure tasks (one weight >= {PURE_THRESHOLD})")):
        cats, cis, counts = results[pure]
        print(f"\n{label}" + (": " + ", ".join(f"{c} {counts[c]}" for c in CATEGORIES) if pure else ""))
        for m in order:
            print(f"{m:12} " + " ".join(f"{c[:5]} {cats[m][c]:5.1f} [{cis[m][c][0]:4.1f}, {cis[m][c][1]:4.1f}]"
                                        for c in CATEGORIES))

    save(plot_overall(overall, ci, order), "overall", a.png, a.pdf)
    cats, _, _ = results[False]
    save(plot_categories(cats, order), "categories", a.png, a.pdf)
    cats, _, counts = results[True]
    save(plot_categories(cats, order, counts), "pure_categories", a.png, a.pdf)
    print(f"\nwrote overall, categories and pure_categories to {a.png} (PNG) and {a.pdf} (PDF)")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
