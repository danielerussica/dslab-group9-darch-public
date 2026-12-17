"""A local HTML page for a human to read the drawing judge's traces: per tuning task the solution, each v3
drawing, and the judge's score and reason for every graded variant (judge study included).

The page holds official solutions and judge reasons, so it stays under data/ and is never published or read
by a closed model. This module writes the page and prints only its path.

python3 -m drawing.trace_page --date 2026-11-21
"""
import argparse
import base64
import html
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from drawing import judge_study, run

VARIANTS = (("original", None), ("repeat 1", "repeat/{k}-0"), ("repeat 2", "repeat/{k}-1"),
            ("lines only", "lines_only/{k}"), ("text only", "text_only/{k}"), ("thinking on", "thinking/{k}"))


def _img(path: Path, width: int = 900) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((width, width))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=85)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _grade(path: Path) -> tuple[str, str]:
    if not path.is_file():
        return "-", ""
    g = json.loads(path.read_text())
    return str(g.get("score")), g.get("reason") or g.get("error") or ""


def build(day: str) -> Path:
    root = run._private(day)
    study = root / "judge-study"
    parts = ["<!doctype html><meta charset=utf-8><title>Drawing judge traces</title><style>"
             "body{font:14px system-ui;margin:20px;max-width:1900px}img{max-width:100%;border:1px solid #ccc}"
             ".row{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:12px 0 28px}"
             "table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:4px 8px;vertical-align:top;text-align:left}"
             "h2{margin-top:40px;border-top:3px solid #333;padding-top:10px}</style>",
             "<h1>Drawing judge traces (v3 tuning drawings)</h1><p>Contains official solutions and judge reasons: "
             "local only, do not share with closed models.</p>"]
    for row in json.loads((root / "tasks-tuning.json").read_text()):
        exam, task = run._task(row["exam"], row["task"])
        name = f"{row['exam']}-task-{row['task']:02d}"
        ref = exam.reference(task)
        parts.append(f"<h2>{html.escape(row['exam'])} task {row['task']}: {html.escape(row['title'])}</h2>")
        texts = run._text_grades(row, day)
        parts.append("<details><summary>Text answer and its grades</summary><pre style='white-space:pre-wrap'>"
                     + html.escape(row["text"]) + "</pre><table><tr><th>variant</th><th>score</th><th>reason</th></tr>")
        for label, files in (("original", None), ("conclusion only", "text-conclusion"), ("thinking on", "text-thinking")):
            for k in range(3):
                if files is None:
                    g = texts[k] if k < len(texts) else {}
                    s, r = str(g.get("score")), g.get("reason") or g.get("error") or ""
                else:
                    s, r = _grade(study / files / f"{name}-{k}.json")
                parts.append(f"<tr><td>{label} {k + 1}</td><td>{s}</td><td>{html.escape(r)}</td></tr>")
        concl = study / "conclusions" / f"{name}.txt"
        if concl.is_file():
            parts.append(f"<tr><td colspan=3>conclusion-only answer: {html.escape(concl.read_text())}</td></tr>")
        parts.append("</table></details><h3>Official solution</h3>" + "".join(_img(p, 1400) for p in ref["images"]))
        for drawer in judge_study.DRAWERS:
            for r in (1, 2):
                d = run._draw_dir(row, drawer, "v3", r, day)
                if not (d / "final.json").is_file():
                    continue
                key = f"{drawer}/{name}/run-{r}"
                parts.append(f"<h3>{drawer}, run {r}</h3><div class=row><div>"
                             + "".join(_img(p) for p in sorted(d.glob("final-*.png")))
                             + "</div><div><table><tr><th>variant</th><th>score</th><th>reason</th></tr>")
                for label, pattern in VARIANTS:
                    f = run._grade_file(d, day) if pattern is None else study / (pattern.format(k=key) + ".json")
                    s, reason = _grade(f)
                    parts.append(f"<tr><td>{label}</td><td>{s}</td><td>{html.escape(reason)}</td></tr>")
                parts.append("</table></div></div>")
    out = root / "judge-traces.html"
    out.write_text("".join(parts))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--date", default="2026-11-21")
    print(build(p.parse_args().date))
