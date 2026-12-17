"""Why does the drawing judge give high grades to wrong drawings? A small study on the v3 tuning drawings.

Each drawing is graded again: the same input twice (repeatability), lines only (text and labels removed),
text only (lines removed), and with the judge's thinking switched on. Each text answer is graded again
with thinking on, and in a "conclusion only" form (one sentence an open model writes from the answer).
Grades with reasons stay under data/drawing-only/<date>/judge-study/; this prints scores only.

python3 -m drawing.judge_study --date 2026-11-21 --workers 6
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, pstdev

from PIL import Image

from baseline import exams, models
from drawing import canvas, judge, run, tasks

DRAWERS = ("claude-sonnet", "glm5.3flash", "qwen3.8fp8")
REPEATS = 2
THINK_TOKENS = 12000
CONCLUDER = "deepseek"
CONCLUDE_PROMPT = """Below is an answer to an exam task. Write its final conclusion as ONE short sentence, in the
language of the answer. No numbers, no construction steps, no values. Reply with the sentence only.
---
{answer}"""


def lines_only(spec: dict) -> dict:
    """The drawing without its words: text elements dropped, labels emptied."""
    return spec | {"elements": [el | {"label": ""} for el in spec["elements"] if el["type"] != "text"]}


def text_only(spec: dict) -> dict:
    """Only the words: the text elements, without any line, arrow, point or force."""
    return spec | {"elements": [el for el in spec["elements"] if el["type"] == "text"]}


def thinking_chat(text: str, images: list, max_tokens: int) -> dict:
    """The drawing judge (qwen3.5) with thinking on; the token cap leaves room for the thinking."""
    return models.chat(models.MODELS[judge.JUDGE], text, images, temperature=0.0, max_tokens=THINK_TOKENS,
                       extra={"chat_template_kwargs": {"enable_thinking": True}})


def _safe(fn) -> dict:
    try:
        return fn()
    except Exception as exc:
        return {"score": None, "error": type(exc).__name__}


def _cached(path: Path, fn) -> dict:
    if path.is_file():
        return json.loads(path.read_text())
    g = _safe(fn)
    if g.get("score") is not None:  # a failed grade is not kept, so a rerun tries it again
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(g, indent=1, ensure_ascii=False))
    return g


def _render(exam, task, spec: dict, out: Path) -> list[Path]:
    pages = [canvas.fit(Image.open(p)) for p in tasks.canvas_pages(exam, task)]
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"final-{i}.png" for i in range(len(pages))]
    for i, page in enumerate(pages):
        canvas.render(page, spec, page_index=i).save(paths[i])
    return paths


def drawing_jobs(day: str):
    for row in json.loads((run._private(day) / "tasks-tuning.json").read_text()):
        for drawer in DRAWERS:
            for r in (1, 2):
                d = run._draw_dir(row, drawer, "v3", r, day)
                if (d / "final.json").is_file():
                    yield row, drawer, r, d


def study_drawing(job, root: Path, thinking: bool = False) -> dict:
    row, drawer, r, d = job
    exam, task = run._task(row["exam"], row["task"])
    key = Path(drawer) / f"{row['exam']}-task-{row['task']:02d}" / f"run-{r}"
    spec = json.loads((d / "final.json").read_text())
    pngs = sorted(d.glob("final-*.png"))
    out = {"exam": row["exam"], "task": row["task"], "drawer": drawer, "run": r, "text_mean": None,
           "original": json.loads(run._grade_file(d, root.parent.name).read_text()).get("score"),
           "elements": len(spec["elements"]), "text_elements": sum(e["type"] == "text" for e in spec["elements"])}
    out["repeat"] = [_cached(root / "repeat" / key.parent / f"{key.name}-{k}.json",
                             lambda: judge.grade_drawing(exam, task, pngs)).get("score") for k in range(REPEATS)]
    for name, fn in (("lines_only", lines_only), ("text_only", text_only)):
        vpngs = _render(exam, task, fn(spec), root / "pages" / name / key)
        out[name] = _cached(root / name / key.parent / f"{key.name}.json",
                            lambda: judge.grade_drawing(exam, task, vpngs)).get("score")
    out["thinking"] = _cached(root / "thinking" / key.parent / f"{key.name}.json",
                              lambda: judge.grade_drawing(exam, task, pngs, chat=thinking_chat)).get("score") \
        if thinking else None
    return out


def study_text(row: dict, root: Path, thinking: bool = False) -> dict:
    exam, task = run._task(row["exam"], row["task"])
    name = f"{row['exam']}-task-{row['task']:02d}"
    concl_file = root / "conclusions" / f"{name}.txt"
    if not concl_file.is_file():
        reply = models.chat(models.MODELS[CONCLUDER], CONCLUDE_PROMPT.format(answer=row["text"]), [],
                            temperature=0.0, max_tokens=300, extra=models.OPTIONS.get(CONCLUDER, {}))
        concl_file.parent.mkdir(parents=True, exist_ok=True)
        concl_file.write_text((reply["text"] or "").strip())
    conclusion = concl_file.read_text()
    out = {"exam": row["exam"], "task": row["task"],
           "original": [g.get("score") for g in run._text_grades(row, root.parent.name)]}
    out["conclusion_only"] = [_cached(root / "text-conclusion" / f"{name}-{k}.json",
                                      lambda: judge.grade_text(exam, task, conclusion)).get("score") for k in range(3)]
    out["thinking"] = [_cached(root / "text-thinking" / f"{name}-{k}.json",
                               lambda: judge.grade_text(exam, task, row["text"], chat=thinking_chat)).get("score")
                       for k in range(3)] if thinking else []
    return out


def _m(xs):
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 2) if xs else None


def summary(drawings: list[dict], texts: list[dict]) -> dict:
    reps = [[d["original"]] + d["repeat"] for d in drawings]
    reps = [[x for x in r if x is not None] for r in reps]
    return {
        "drawings": len(drawings),
        "drawing_mean": {k: _m([d[k] for d in drawings]) for k in ("original", "lines_only", "text_only", "thinking")},
        "drawing_repeat_sd": _m([pstdev(r) for r in reps if len(r) > 1]),
        "drawing_repeat_identical_share": round(mean(len(set(r)) == 1 for r in reps if r), 2),
        "drawing_mean_by_drawer": {dr: {k: _m([d[k] for d in drawings if d["drawer"] == dr])
                                        for k in ("original", "lines_only", "text_only", "thinking")}
                                   for dr in DRAWERS},
        "text_mean": {k: _m([x for t in texts for x in t[k]]) for k in ("original", "conclusion_only", "thinking")},
        "text_repeat_sd": _m([pstdev([x for x in t["original"] if x is not None]) for t in texts]),
        "failed": sum(d[k] is None for d in drawings for k in ("lines_only", "text_only")),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default="2026-11-21")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--thinking", action="store_true", help="also grade with the judge's thinking on (slow: ~10 min a call)")
    a = p.parse_args(argv)
    models.load_env()
    root = run._private(a.date) / "judge-study"
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        rows = json.loads((run._private(a.date) / "tasks-tuning.json").read_text())
        tfut = [pool.submit(study_text, r, root, a.thinking) for r in rows]
        dfut = [pool.submit(study_drawing, j, root, a.thinking) for j in drawing_jobs(a.date)]
        texts, drawings = [f.result() for f in tfut], [f.result() for f in dfut]
    for d in drawings:
        print(f"{d['exam']} t{d['task']:2} {d['drawer']:13} run {d['run']}: original {d['original']}, "
              f"repeat {d['repeat']}, lines only {d['lines_only']}, text only {d['text_only']}, "
              f"thinking {d['thinking']}  ({d['text_elements']}/{d['elements']} text elements)", flush=True)
    for t in texts:
        print(f"{t['exam']} t{t['task']:2} text: original {t['original']}, conclusion only {t['conclusion_only']}, "
              f"thinking {t['thinking']}")
    s = summary(drawings, texts)
    (root / "summary.json").write_text(json.dumps({"summary": s, "drawings": drawings, "texts": texts}, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
