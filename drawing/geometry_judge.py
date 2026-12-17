"""Geometry judge: compares the student's lines with the official solution's lines, in code, with no model.

The solution pages show the same exam page with the solution drawn on it. Aligned to the blank exam page,
the solution page minus the printed page leaves the strokes the solution adds; components smaller than
MIN_EXTENT (labels, numbers, written words) and the header, margin and footer bands are dropped. The
student's lines are rendered without any words. Recall = share of solution stroke pixels within TOL_PX of a
student line; precision = share of student line pixels within TOL_PX of a solution stroke; score = 10 x F1.

How a task is compared follows what its question fixes (mode_of_text):
- fixed: the page states a force scale (1 cm = N kN): lines must match in place and size.
- colour: a qualitative task: lines must match in place and colour (red tension, blue compression, green
  reactions; black or other ink matches any colour); size is not fixed by the question, but these lines are
  drawn on the given structure, so their place is.
- free: no force scale: the student chooses the size of the force drawing, so each page is compared after
  the best uniform scale (1/3 to 3) and shift of the student's lines; a wrong shape still scores low.
Words, labels and the written method earn nothing here. A task whose solution pages do not match the canvas
pages (count or shape) gets no score. Only this module and the judges read official solutions; a closed
model never runs it.
"""
import re

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import fftconvolve

from drawing import canvas, tasks

TOL_PX = 12          # about 0.3 cm on the 1600 px page
MIN_EXTENT = 40      # a solution component smaller than this in both directions is a label or a letter
DARK = 170           # grey level below which a pixel is ink
SHIFT = 12           # alignment search, +- pixels
BANDS = (0.12, 0.10, 0.08)  # left, top, bottom shares of the page ignored (margin notes, header, footer)
ASPECT_TOL = 0.02
COLOURS = ("red", "blue", "green")
EDGE_PX = 3          # colour mode: uncoloured solution pixels this close to a coloured line belong to it
SCALES = np.geomspace(1 / 3, 3, 25)  # free mode: zoom factors applied to the student's lines
FINE = np.linspace(0.92, 1.08, 9)    # then around the best one
SMALL = 4                            # free mode: shift search on a 1/4 size grid
FORCE_SCALE = re.compile(r"1\s*cm\s*[=≙:]\s*[\d.,]+\s*kN", re.IGNORECASE)


def mode_of_text(task_text: str) -> str:
    if FORCE_SCALE.search(task_text or ""):
        return "fixed"
    if re.search(r"qualitativ", task_text or "", re.IGNORECASE):
        return "colour"
    return "free"


def _ink(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("L")) < DARK


def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape[:2]
    if abs(dx) >= w or abs(dy) >= h:
        return out
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = mask[max(-dy, 0):h - max(dy, 0),
                                                                      max(-dx, 0):w - max(dx, 0)]
    return out


def _colour_of_pixels(rgb: np.ndarray) -> dict:
    """Disjoint colour classes of the pixels (red first, then blue, then green)."""
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    red = (r > 150) & (g < 120) & (b < 120)
    blue = (b > 140) & (r < 120) & ~red
    green = (g > r + 40) & (g > b + 20) & ~red & ~blue
    return {"red": red, "blue": blue, "green": green}


def solution_layers(blank: Image.Image, solution: Image.Image) -> dict:
    """The strokes the solution draws on the page (aligned to `blank`), by colour: red, blue, green, other."""
    printed = _ink(blank)
    sol_rgb = np.asarray(solution.convert("RGB").resize(blank.size, Image.LANCZOS))
    sol = np.asarray(Image.fromarray(sol_rgb).convert("L")) < DARK
    dx, dy = max(((dx, dy) for dx in range(-SHIFT, SHIFT + 1, 2) for dy in range(-SHIFT, SHIFT + 1, 2)),
                 key=lambda s: int((_shift(sol, *s) & printed).sum()))
    sol, sol_rgb = _shift(sol, dx, dy), _shift(sol_rgb, dx, dy)
    added = sol & ~ndimage.binary_dilation(printed, iterations=3)
    labels, n = ndimage.label(added, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        keep[i] = max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) >= MIN_EXTENT
    strokes = keep[labels]
    h, w = strokes.shape
    left, top, bottom = BANDS
    strokes[:, :int(left * w)] = False
    strokes[:int(top * h), :] = False
    strokes[h - int(bottom * h):, :] = False
    layers = {c: strokes & m for c, m in _colour_of_pixels(sol_rgb).items()}
    coloured = np.logical_or.reduce(list(layers.values()))
    other = strokes & ~coloured
    if coloured.any() and other.any():  # the mixed-shade edge of a coloured line takes that line's colour
        code = np.zeros(strokes.shape, np.int8)
        for i, c in enumerate(COLOURS, 1):
            code[layers[c]] = i
        dist, (iy, ix) = ndimage.distance_transform_edt(~coloured, return_indices=True)
        edge = other & (dist <= EDGE_PX)
        for i, c in enumerate(COLOURS, 1):
            layers[c] = layers[c] | (edge & (code[iy, ix] == i))
        other = other & ~edge
    layers["other"] = other
    return layers


def solution_strokes(blank: Image.Image, solution: Image.Image) -> np.ndarray:
    """All solution strokes, any colour."""
    return np.logical_or.reduce(list(solution_layers(blank, solution).values()))


def _colour_name(c: str) -> str:
    return c if c in COLOURS else "other"


def student_layers(spec: dict, size: tuple, page_index: int) -> dict:
    """The student's lines on one page by colour, rendered without text elements or labels."""
    out = {}
    for c in COLOURS + ("other",):
        els = [el | {"label": ""} for el in spec["elements"]
               if el["type"] != "text" and _colour_name(str(el.get("color", ""))) == c]
        if els:
            out[c] = _ink(canvas.render(Image.new("RGB", size, "white"), {**spec, "elements": els}, page_index=page_index))
    return out


def student_strokes(spec: dict, size: tuple, page_index: int) -> np.ndarray:
    lines = {**spec, "elements": [el | {"label": ""} for el in spec["elements"] if el["type"] != "text"]}
    return _ink(canvas.render(Image.new("RGB", size, "white"), lines, page_index=page_index))


def _union(layers: dict, shape) -> np.ndarray:
    return np.logical_or.reduce(list(layers.values())) if layers else np.zeros(shape, bool)


def _near(mask: np.ndarray, tol: float) -> np.ndarray:
    return ndimage.distance_transform_edt(~mask) <= tol if mask.any() else np.zeros_like(mask)


def _counts(sol: dict, stu: dict, tol: float, by_colour: bool) -> tuple[int, int, int, int]:
    """Covered solution pixels, solution pixels, student pixels near the solution, student pixels."""
    shape = next(iter(sol.values())).shape
    sol_all, stu_all = _union(sol, shape), _union(stu, shape)
    if not by_colour:
        return (int(_near(stu_all, tol)[sol_all].sum()), int(sol_all.sum()),
                int(_near(sol_all, tol)[stu_all].sum()), int(stu_all.sum()))
    empty = np.zeros(shape, bool)
    covered, precise = np.zeros(shape, bool), np.zeros(shape, bool)  # each pixel counts once
    for c, m in sol.items():
        target = stu_all if c == "other" else stu.get(c, empty) | stu.get("other", empty)
        covered |= m & _near(target, tol)
    for c, m in stu.items():
        target = sol_all if c == "other" else sol.get(c, empty) | sol.get("other", empty)
        precise |= m & _near(target, tol)
    return int(covered.sum()), int(sol_all.sum()), int(precise.sum()), int(stu_all.sum())


def _f1(covered: int, n_sol: int, precise: int, n_stu: int) -> dict:
    if n_sol == 0:
        return {"score": None, "recall": None, "precision": None}
    recall, precision = covered / n_sol, (precise / n_stu if n_stu else 0.0)
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    return {"score": round(10 * f1, 1), "recall": round(recall, 3), "precision": round(precision, 3)}


def _zoom(mask: np.ndarray, s: float) -> np.ndarray:
    """The mask's content zoomed by s about its own top-left corner, placed at the top left of the page."""
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(float)
    z = ndimage.zoom(crop, s, order=1) > 0.1
    out = np.zeros_like(mask)
    h, w = min(z.shape[0], out.shape[0]), min(z.shape[1], out.shape[1])
    out[:h, :w] = z[:h, :w]
    return out


def _pool(mask: np.ndarray, k: int) -> np.ndarray:
    """Max-pool by k: a coarse copy that keeps thin lines."""
    h, w = mask.shape[0] // k * k, mask.shape[1] // k * k
    return mask[:h, :w].reshape(h // k, k, w // k, k).any(axis=(1, 3))


def _fit_page(sol: np.ndarray, stu: np.ndarray, tol: float) -> tuple[tuple, float]:
    """Counts of the best uniform zoom and shift of `stu` onto `sol`, and the size of stu relative to sol.
    Candidates are compared on a half-size grid; the best one is counted at full size."""
    near_small = _near(sol, tol)[::SMALL, ::SMALL].astype(float)
    sol2 = _pool(sol, 2)

    def at(s):
        z = _zoom(stu, s)
        zs = ndimage.binary_dilation(z, iterations=2)[::SMALL, ::SMALL].astype(float)
        corr = fftconvolve(near_small, zs[::-1, ::-1], mode="full")
        iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
        dx, dy = (ix - zs.shape[1] + 1) * SMALL, (iy - zs.shape[0] + 1) * SMALL
        c = _counts({"other": sol2}, {"other": _pool(_shift(z, dx, dy), 2)}, tol / 2, by_colour=False)
        return (_f1(*c)["score"] or 0.0), s, dx, dy

    best = max((at(s) for s in SCALES), key=lambda t: t[0])
    best = max([best] + [at(best[1] * k) for k in FINE], key=lambda t: t[0])
    _, s, dx, dy = best
    moved = _shift(_zoom(stu, s), dx, dy)
    return _counts({"other": sol}, {"other": moved}, tol, by_colour=False), 1 / s


def score(solution: np.ndarray, student: np.ndarray, tol: float = TOL_PX) -> dict:
    """10 x F1 of two stroke sets compared in place (fixed mode), with recall and precision."""
    if not solution.any():
        return {"score": None, "recall": None, "precision": None}
    return _f1(*_counts({"other": solution}, {"other": student}, tol, by_colour=False))


def score_layers(sol_pages: list[dict], stu_pages: list[dict], mode: str, tol: float = TOL_PX) -> dict:
    """Score over all pages; sol_pages / stu_pages: per page, colour -> mask."""
    total, scales = np.zeros(4, int), []
    for sol, stu in zip(sol_pages, stu_pages):
        shape = next(iter(sol.values())).shape
        if mode == "free":
            s_all, t_all = _union(sol, shape), _union(stu, shape)
            if s_all.any() and t_all.any():
                absolute = _counts({"other": s_all}, {"other": t_all}, tol, by_colour=False)
                fitted, size = _fit_page(s_all, t_all, tol)
                use_fit = (_f1(*fitted)["score"] or 0) > (_f1(*absolute)["score"] or 0)
                total += np.array(fitted if use_fit else absolute)
                scales.append(round(size, 2) if use_fit else 1.0)
            else:
                total += np.array(_counts(sol, stu or {"other": np.zeros(shape, bool)}, tol, by_colour=False))
        else:
            total += np.array(_counts(sol, stu or {"other": np.zeros(shape, bool)}, tol, by_colour=mode == "colour"))
    out = _f1(*total.tolist()) | {"mode": mode}
    if mode == "free":
        out["scale"] = scales[0] if len(scales) == 1 else scales
    return out


def task_pages(exam, task) -> tuple[list[Image.Image], list[dict] | None]:
    """The fitted canvas pages and the solution layers per page (None if the layouts do not match)."""
    pages = [canvas.fit(Image.open(p)) for p in tasks.canvas_pages(exam, task)]
    sols = [Image.open(p) for p in exam.reference(task)["images"]]
    shape_ok = len(sols) == len(pages) and all(
        abs(s.size[0] / s.size[1] - p.size[0] / p.size[1]) <= ASPECT_TOL * p.size[0] / p.size[1]
        for s, p in zip(sols, pages))
    return pages, ([solution_layers(p, s) for p, s in zip(pages, sols)] if shape_ok else None)


def task_solution(exam, task) -> tuple[list[Image.Image], np.ndarray | None]:
    """The fitted canvas pages and all solution strokes, pages side by side (None if not comparable)."""
    pages, layers = task_pages(exam, task)
    if layers is None:
        return pages, None
    return pages, np.hstack([_union(l, p.size[::-1]) for l, p in zip(layers, pages)])


def task_mode(exam, task) -> str:
    return mode_of_text((exam.items_dir / task["text"]).read_text() if task.get("text") else task.get("title", ""))


def grade_drawing(exam, task, spec: dict, mode: str | None = None) -> dict:
    pages, sol = task_pages(exam, task)
    if sol is None:
        return {"score": None, "reason": "the solution pages do not match the canvas pages"}
    stu = [student_layers(spec, p.size, i) for i, p in enumerate(pages)]
    return score_layers(sol, stu, mode or task_mode(exam, task))
