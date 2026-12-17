"""Judge v1 against judge v2 on the open search-exam drawings (v3 harness), with five controls.

Drawings: the tuning drawings of --date (3 drawers, 2 runs) and the example drawings of --example-date.
Controls on each run-1 drawing: blank, random lines, shifted 200 px, mirrored and half size (both about the
drawing's own centre, so it stays in place but its geometry is wrong). A good judge keeps the original's
grade and gives every control a low one. Grades with reasons stay under data/; this prints scores only.

python3 -m drawing.judge2_eval --workers 6
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from PIL import Image

from baseline import models
from drawing import canvas, judge, judge2, run, tasks

DRAWERS = ("claude-opus", "claude-sonnet", "glm5.3flash", "qwen3.8fp8", "deepseek")
KINDS = ("blank", "random", "shifted", "mirrored", "half")


def _map(spec: dict, f) -> dict:
    """The spec with every coordinate pair p replaced by f(p)."""
    els = []
    for el in spec["elements"]:
        el = dict(el)
        for key in ("from", "to", "at"):
            if key in el:
                el[key] = f(el[key])
        if "points" in el:
            el["points"] = [f(p) for p in el["points"]]
        els.append(el)
    return spec | {"elements": els}


def _centre(spec: dict) -> tuple[float, float]:
    pts = [p for el in spec["elements"] for p in ([el[k] for k in ("from", "to", "at") if k in el] + el.get("points", []))]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def mirrored(spec: dict) -> dict:
    cx, _ = _centre(spec)
    return _map(spec, lambda p: [2 * cx - p[0], p[1]])


def half(spec: dict) -> dict:
    cx, cy = _centre(spec)
    return _map(spec, lambda p: [cx + (p[0] - cx) / 2, cy + (p[1] - cy) / 2])


def drawings(day: str, example_day: str):
    for d in (day, example_day):
        rows = run._rows("tuning", d) if (run._private(d) / "tasks-tuning.json").is_file() else []
        for row in rows:
            for drawer in DRAWERS:
                for r in (1, 2):
                    dd = run._draw_dir(row, drawer, "v3", r, d)
                    if (dd / "final.json").is_file():
                        yield d, row, drawer, r, dd


def _cached(path: Path, fn) -> float | None:
    if path.is_file():
        return json.loads(path.read_text()).get("score")
    try:
        g = fn()
    except Exception as exc:
        print(f"  {path.name}: {type(exc).__name__}", flush=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(g, indent=1, ensure_ascii=False))
    return g.get("score")


def evaluate(job, root: Path) -> dict:
    d, row, drawer, r, dd = job
    exam, task = run._task(row["exam"], row["task"])
    spec = json.loads((dd / "final.json").read_text())
    px_cm = judge2.page_px_per_cm(exam, task)
    out = {"exam": row["exam"], "task": row["task"], "drawer": drawer, "run": r,
           "v1": json.loads(run._grade_file(dd, d).read_text()).get("score") if run._grade_file(dd, d).is_file() else None,
           "v2": run._grade_drawing(row, dd, d, "v2").get("score")}
    if r != 1:
        return out
    pages = [canvas.fit(Image.open(p)) for p in tasks.canvas_pages(exam, task)]
    base = judge.controls(pages[0], spec, seed=row["task"])
    specs = {"blank": base["blank"], "random": base["random"], "shifted": base["shifted"],
             "mirrored": mirrored(spec), "half": half(spec)}
    key = Path(drawer) / f"{row['exam']}-task-{row['task']:02d}"
    for kind, cspec in specs.items():
        kd = root / "pages" / kind / key
        kd.mkdir(parents=True, exist_ok=True)
        pngs = [kd / f"final-{i}.png" for i in range(len(pages))]
        for i, page in enumerate(pages):
            canvas.render(page, cspec, page_index=i).save(pngs[i])
        out[f"v1_{kind}"] = _cached(root / "v1" / kind / f"{key}.json", lambda: judge.grade_drawing(exam, task, pngs))
        out[f"v2_{kind}"] = _cached(root / "v2" / kind / f"{key}.json",
                                    lambda: judge2.grade_drawing(exam, task, cspec, pngs, px_cm, run._sheet_dir()))
    return out


def _m(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 2) if xs else None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default="2026-11-21")
    p.add_argument("--example-date", default="2026-11-22-example")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    models.load_env()
    root = run._private(a.date) / "judge2-eval"
    jobs = list(drawings(a.date, a.example_date))
    run._sheets(sorted({(j[1]["exam"], j[1]["task"]) for j in jobs}))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(lambda j: evaluate(j, root), jobs))
    for x in rows:
        ctl = "  ".join(f"{k} {x.get('v1_' + k)}/{x.get('v2_' + k)}" for k in KINDS if f"v1_{k}" in x)
        print(f"{x['exam']} t{x['task']:2} {x['drawer']:13} run {x['run']}: v1 {x['v1']}  v2 {x['v2']}"
              + (f"   controls v1/v2: {ctl}" if ctl else ""), flush=True)
    firsts = [x for x in rows if x["run"] == 1]
    summary = {"drawings": len(rows),
               "original": {"v1": _m([x["v1"] for x in rows]), "v2": _m([x["v2"] for x in rows])},
               **{k: {"v1": _m([x.get(f"v1_{k}") for x in firsts]), "v2": _m([x.get(f"v2_{k}") for x in firsts])}
                  for k in KINDS},
               "original_run1": {"v1": _m([x["v1"] for x in firsts]), "v2": _m([x["v2"] for x in firsts])}}
    (root / "summary.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
