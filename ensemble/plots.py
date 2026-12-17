"""Plot of the ensemble scores against the best single model, for the report.

Run from the repo root, with .venv active:
    python3 -m ensemble.plots
    python3 -m ensemble.plots --show     # also open the plot in a window

Writes ensemble.png to results/ensemble/plots/ and ensemble.pdf (for LaTeX) to docs/report/figures/.

One column wide: grouped bars, one group per score (overall, then drawing, calculation and conceptual on the
pure tasks), one bar per setup (the single model, mixed MoA, Self-MoA). Overall is the main result and has
the full colours; the kinds of task are a side result and have a lighter shade of the same colours. The numbers follow baseline.plots:
overall is the mean of the 16 exam means; a kind of task is the weighted mean over the tasks with one category
weight >= 0.8. Each task score is the mean of the three runs, and a task with no grade counts as 0.
No whiskers: the overall intervals (over exams) and the category intervals (over tasks) differ in kind, and the
report's table gives the overall intervals.
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import numpy as np

from baseline import exams, plots, score, stats
from ensemble.conditions import CONDITIONS

ENSEMBLE_GRADES = exams.DATA / "ensemble" / "grades"
PNG_DIR = score.LEADERBOARD_DIR.parent / "ensemble" / "plots"
SINGLE = "glm5.3flash"  # the aggregator alone: the reference of both ensembles
SETUPS = [SINGLE, "mixed-moa", "self-moa"]
LABELS = {SINGLE: "GLM 5.3 Flash alone", "self-moa": "Self-MoA", "mixed-moa": "Mixed MoA"}
# The reference is grey; the two ensembles take the first two slots of the report's palette.
COLORS = {SINGLE: "#b3b2ad", "self-moa": plots.BLUE, "mixed-moa": plots.ORANGE}
LIGHT = 0.5  # share of white mixed into the colours of the kinds of task
GROUP_NAMES = {"overall": "Overall", "drawing": "Drawing", "calculation": "Calculation",
               "conceptual": "Concept"}


def scores(baseline_grades: Path, ensemble_grades: Path) -> tuple[dict, dict]:
    """setup -> group -> score in %, and group -> number of tasks."""
    keys, weights = plots.tasks()
    task = {**plots.task_scores(baseline_grades, keys)[0], **plots.task_scores(ensemble_grades, keys)[0]}
    runs = {**stats.run_scores(baseline_grades), **stats.run_scores(ensemble_grades)}
    result = stats.analyse(runs, SETUPS)
    cw = plots.category_weights(keys, pure=True)
    out = {}
    for m in SETUPS:
        overall = result["models"][m]["t_interval"]["mean"]
        assert abs(plots.weighted(task[m], weights) - overall) < 1e-9, m  # both paths give the same mean
        out[m] = {"overall": overall, **{c: plots.weighted(task[m], weights * cw[c]) for c in plots.CATEGORIES}}
    counts = {"overall": len(keys), **{c: int(cw[c].sum()) for c in plots.CATEGORIES}}
    return out, counts


def lighter(color: str, share: float = LIGHT) -> tuple:
    """The colour mixed with white: share 0 keeps it, share 1 gives white."""
    return tuple(c + (1 - c) * share for c in to_rgb(color))


def plot(values: dict, counts: dict):
    """Grouped vertical bars with the value above each bar, the legend on top."""
    groups = list(GROUP_NAMES)
    fig, ax = plt.subplots(figsize=(3.35, 2.4))
    xs = np.arange(len(groups))
    width = 0.26
    for i, m in enumerate(SETUPS):
        pos = xs + (i - 1) * width
        ys = [values[m][g] for g in groups]
        colors = [COLORS[m] if g == "overall" else lighter(COLORS[m]) for g in groups]
        ax.bar(pos, ys, width=width - 0.03, color=colors, label=LABELS[m])
        for x, y in zip(pos, ys):
            ax.text(x, y + 1.2, f"{y:.0f}", ha="center", va="bottom", fontsize=6, color=plots.INK_MUTED)
    plots.style(ax, ymax=100)
    ax.set_xticks(xs, [f"{GROUP_NAMES[g]}\n{counts[g]} tasks" for g in groups])
    ax.set_ylabel("Score (% of points)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, handlelength=1.6,
              columnspacing=1.0, borderaxespad=0.2)
    return fig


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline-grades", type=Path, default=exams.GRADES, help="grades of the single model")
    p.add_argument("--grades", type=Path, default=ENSEMBLE_GRADES, help="grades of the ensembles")
    p.add_argument("--png", type=Path, default=PNG_DIR, help="folder for the PNG file")
    p.add_argument("--pdf", type=Path, default=plots.PDF_DIR, help="folder for the PDF file of the report")
    p.add_argument("--show", action="store_true", help="also open the plot in a window")
    a = p.parse_args(argv)
    if not a.show:
        plt.switch_backend("Agg")  # write files only, no window
    assert set(SETUPS[1:]) <= set(CONDITIONS), "unknown ensemble condition"

    values, counts = scores(a.baseline_grades, a.grades)
    print(f"{'setup':12} " + " ".join(f"{GROUP_NAMES[g]:>11}" for g in GROUP_NAMES))
    for m in SETUPS:
        print(f"{m:12} " + " ".join(f"{values[m][g]:11.1f}" for g in GROUP_NAMES))
    plots.save(plot(values, counts), "ensemble", a.png, a.pdf)
    print(f"\nwrote ensemble to {a.png} (PNG) and {a.pdf} (PDF)")
    if a.show:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
