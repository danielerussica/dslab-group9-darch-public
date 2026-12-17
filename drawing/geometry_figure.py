"""Explainer figure of the geometry judge for the deck, on one open search-exam task.

Top row: solution page minus blank exam page = the solution's lines. Bottom row: two drawings over those
lines (green: within TOL_PX of a solution line, red: not; grey: solution line). The figure shows the
official solution, so it is made only for a task whose solution may be shown.

python3 -m drawing.geometry_figure --exam 2016_summer --task 11 --drawers claude-opus glm5.3flash --out fig.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from drawing import geometry_judge as gj, run

CROP = (800, 150, 1600, 1131)  # right half of the 1600 px page, below the header


def _aligned_solution(blank: Image.Image, solution: Image.Image) -> Image.Image:
    sol = solution.convert("RGB").resize(blank.size, Image.LANCZOS)
    ink, printed = gj._ink(sol), gj._ink(blank)
    dx, dy = max(((dx, dy) for dx in range(-gj.SHIFT, gj.SHIFT + 1, 2) for dy in range(-gj.SHIFT, gj.SHIFT + 1, 2)),
                 key=lambda s: int((gj._shift(ink, *s) & printed).sum()))
    out = Image.new("RGB", sol.size, "white")
    out.paste(sol, (dx, dy))
    return out


def overlay(sol: np.ndarray, stu: np.ndarray) -> np.ndarray:
    img = np.full(sol.shape + (3,), 255, np.uint8)
    img[ndimage.binary_dilation(sol, iterations=1)] = (150, 150, 150)
    near = ndimage.distance_transform_edt(~sol) <= gj.TOL_PX
    img[stu & near] = (27, 150, 80)
    img[stu & ~near] = (215, 40, 40)
    return img


def main(argv=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exam", default="2016_summer")
    p.add_argument("--task", type=int, default=11)
    p.add_argument("--drawers", nargs=2, default=["claude-opus", "glm5.3flash"])
    p.add_argument("--dates", nargs="+", default=["2026-11-22-example", "2026-11-21"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    exam, task = run._task(a.exam, a.task)
    pages, sol = gj.task_solution(exam, task)
    blank = pages[0]
    solution = _aligned_solution(blank, Image.open(exam.reference(task)["images"][0]))
    x0, y0, x1, y1 = CROP
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.22, wspace=0.05)
    top = [(np.asarray(solution), "official solution page"), (np.asarray(blank), "blank exam page"),
           (np.where(ndimage.binary_dilation(sol, iterations=1)[..., None], 0, 255).astype(np.uint8).repeat(3, 2),
            "the solution's lines\n(labels and words dropped)")]
    for i, (img, title) in enumerate(top):
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        ax.imshow(img[y0:y1, x0:x1])
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.text(0.355, 0.73, "−", fontsize=34, ha="center", va="center")
    fig.text(0.65, 0.73, "=", fontsize=34, ha="center", va="center")
    for i, drawer in enumerate(a.drawers):
        dd = next(run._draw_dir({"exam": a.exam, "task": a.task}, drawer, "v3", 1, d) for d in a.dates
                  if (run._draw_dir({"exam": a.exam, "task": a.task}, drawer, "v3", 1, d) / "final.json").is_file())
        spec = json.loads((dd / "final.json").read_text())
        stu = gj.student_strokes(spec, blank.size, 0)
        s = gj.score(sol, stu)
        ax = fig.add_subplot(gs[1, 3 * i:3 * i + 3])
        ax.imshow(overlay(sol, stu)[y0:y1, x0:x1])
        ax.set_title(f"{drawer}: recall {s['recall']:.2f}, precision {s['precision']:.2f} → score {s['score']}", fontsize=12)
        ax.axis("off")
    fig.text(0.5, 0.035, "grey: solution line    green: student line within 12 px (0.3 cm) of a solution line    "
             "red: student line elsewhere", ha="center", fontsize=11)
    fig.savefig(a.out, dpi=130, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    main()
