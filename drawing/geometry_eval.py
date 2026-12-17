"""Checks of the geometry judge with no human grades, and its scores of the model drawings.

1. Self-test per task (tuning and measurement), in the task's mode: the solution's own lines, graded as a
   student drawing, must score 10; damage must score lower: half of the lines removed, mirrored, shifted
   200 px, random lines, nothing. A half-size copy must score high only in free mode; swapping red and blue
   must score low in colour mode.
2. The v3 drawings of the tuning tasks and the examples: judge v1 next to the geometry score.
3. Mean geometry score per drawer: tuning per harness version, measurement with a 95 % interval.
Prints scores only; nothing here shows solution content.

python3 -m drawing.geometry_eval
"""
import argparse
import json
from collections import defaultdict
from statistics import mean

import numpy as np
from scipy import ndimage

from drawing import geometry_judge as gj, judge2_eval, report, run

KINDS = ("solution", "half_removed", "mirrored", "half_size", "shifted", "colour_swap", "random", "blank")


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def _apply(layers: dict, f) -> dict:
    return {c: f(m) for c, m in layers.items()}


def damaged(pages: list[dict], seed: int) -> dict:
    """Damaged copies of the solution layers (all pages)."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in KINDS}
    for layers in pages:
        union = np.logical_or.reduce(list(layers.values()))
        out["solution"].append(layers)
        out["blank"].append({})
        h, w = union.shape
        rand = np.zeros_like(union)
        for _ in range(8):
            a, b = rng.integers(0, [w, h]), rng.integers(0, [w, h])
            t = np.linspace(0, 1, 2000)
            rand[(a[1] + t * (b[1] - a[1])).astype(int), (a[0] + t * (b[0] - a[0])).astype(int)] = True
        out["random"].append({"other": rand})
        if not union.any():
            for k in ("half_removed", "mirrored", "half_size", "shifted", "colour_swap"):
                out[k].append(layers)
            continue
        y0, y1, x0, x1 = _bbox(union)

        def mirror(m):
            m2 = m.copy()
            m2[y0:y1, x0:x1] = m[y0:y1, x0:x1][:, ::-1]
            return m2

        def half(m):
            crop = ndimage.zoom(m[y0:y1, x0:x1].astype(float), 0.5, order=1) > 0.1
            m2 = np.zeros_like(m)
            cy, cx = (y0 + y1) // 2 - crop.shape[0] // 2, (x0 + x1) // 2 - crop.shape[1] // 2
            m2[cy:cy + crop.shape[0], cx:cx + crop.shape[1]] = crop
            return m2

        lab, n = ndimage.label(ndimage.binary_dilation(union, iterations=4), structure=np.ones((3, 3)))
        drop = np.isin(lab, rng.permutation(np.arange(1, n + 1))[: n // 2])
        out["half_removed"].append(_apply(layers, lambda m: m & ~drop))
        out["mirrored"].append(_apply(layers, mirror))
        out["half_size"].append(_apply(layers, half))
        out["shifted"].append(_apply(layers, lambda m: gj._shift(m, 200, 0)))
        out["colour_swap"].append({{"red": "blue", "blue": "red"}.get(c, c): m for c, m in layers.items()})
    return out


def self_test(day: str) -> list[dict]:
    rows = []
    seen = set()
    for group in ("tuning", "measure"):
        for row in run._rows(group, day):
            exam, task = run._task(row["exam"], row["task"])
            if (row["exam"], row["task"]) in seen:
                continue
            seen.add((row["exam"], row["task"]))
            _, sol = gj.task_pages(exam, task)
            if sol is None or not any(l.any() for p in sol for l in p.values()):
                print(f"  {row['exam']} t{row['task']}: no comparable solution")
                continue
            mode = gj.task_mode(exam, task)
            px = {c: sum(int(p.get(c, np.zeros(1)).sum()) for p in sol) for c in gj.COLOURS + ("other",)}
            tot = sum(px.values())
            s = {k: gj.score_layers(sol, d, mode)["score"] for k, d in damaged(sol, row["task"]).items()}
            rows.append({"exam": row["exam"], "task": row["task"], "group": group, "mode": mode, **s})
            colours = " ".join(f"{c} {px[c] / tot:.0%}" for c in px)
            print(f"  {row['exam']:17} t{row['task']:2} {group:7} {mode:6} [{colours}]: "
                  + ", ".join(f"{k} {s[k]}" for k in KINDS), flush=True)
    for mode in ("fixed", "colour", "free"):
        rs = [r for r in rows if r["mode"] == mode]
        if rs:
            print(f"  mean {mode} ({len(rs)} tasks): " + ", ".join(f"{k} {round(mean(r[k] for r in rs), 1)}" for k in KINDS))
    return rows


def _geo(row, drawer, version, r, day, cache):
    dd = run._draw_dir(row, drawer, version, r, day)
    if not (dd / "final.json").is_file():
        return None
    key = (row["exam"], row["task"])
    if key not in cache:
        exam, task = run._task(*key)
        cache[key] = (exam, task, gj.task_pages(exam, task), gj.task_mode(exam, task))
    exam, task, (pages, sol), mode = cache[key]
    if sol is None:
        return {"score": None}
    spec = json.loads((dd / "final.json").read_text())
    return gj.score_layers(sol, [gj.student_layers(spec, p.size, i) for i, p in enumerate(pages)], mode)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default="2026-11-21")
    p.add_argument("--example-date", default="2026-11-22-example")
    a = p.parse_args(argv)
    cache = {}
    print("1. Self-test (solution's own lines, damaged):")
    self_rows = self_test(a.date)
    print("2. v3 drawings of the tuning tasks and examples: judge v1 vs geometry")
    drawings = []
    for d, row, drawer, r, dd in judge2_eval.drawings(a.date, a.example_date):
        g = _geo(row, drawer, "v3", r, d, cache) or {}
        f = run._grade_file(dd, d)
        v1 = json.loads(f.read_text()).get("score") if f.is_file() else None
        drawings.append({"exam": row["exam"], "task": row["task"], "drawer": drawer, "run": r, "v1": v1, **g})
        print(f"  {row['exam']} t{row['task']:2} {drawer:13} run {r}: v1 {v1}, geometry {g.get('score')} "
              f"({g.get('mode')}, recall {g.get('recall')}, precision {g.get('precision')}"
              + (f", size {g['scale']}" if 'scale' in g else "") + ")", flush=True)
    both = [x for x in drawings if x["v1"] is not None and x.get("score") is not None]
    print(f"  mean over {len(both)}: v1 {mean(x['v1'] for x in both):.2f}, geometry {mean(x['score'] for x in both):.2f}; "
          f"correlation {np.corrcoef([x['v1'] for x in both], [x['score'] for x in both])[0, 1]:.2f}")
    print("3. Tuning (6 tasks, 2 runs): mean geometry score per harness version")
    for drawer in ("claude-sonnet", "glm5.3flash", "qwen3.8fp8"):
        line = []
        for v in ("v0", "v1", "v2", "v3"):
            xs = [(_geo(row, drawer, v, r, a.date, cache) or {}).get("score") for row in run._rows("tuning", a.date) for r in (1, 2)]
            line.append(f"{v} {mean(x for x in xs if x is not None):.2f}")
        print(f"  {drawer:14}", ", ".join(line))
    print("   Measurement (v3, 3 runs; text grade >= 8, comparable layout): mean [95 % interval]")
    rows = run._rows("measure", a.date)
    measure = {}
    for drawer in ("claude-opus", "claude-sonnet", "glm5.3flash", "qwen3.8fp8", "deepseek"):
        by = defaultdict(list)
        for row in rows:
            texts = [g["score"] for g in run._text_grades(row, a.date) if g.get("score") is not None]
            if not texts or mean(texts) < 8:
                continue
            for r in (1, 2, 3):
                g = _geo(row, drawer, "v3", r, a.date, cache)
                if g and g.get("score") is not None:
                    by[f"{row['exam']}/{row['task']}"].append(g["score"])
        m, lo, hi = report.bootstrap_mean(by)
        measure[drawer] = {"mean": round(m, 2), "ci95": [round(lo, 2), round(hi, 2)], "tasks": len(by)}
        print(f"  {drawer:14} {m:.2f} [{lo:.2f}, {hi:.2f}] over {len(by)} tasks")
    (run._private(a.date) / "geometry-eval.json").write_text(
        json.dumps({"self_test": self_rows, "drawings": drawings, "measure": measure}, indent=1))


if __name__ == "__main__":
    main()
