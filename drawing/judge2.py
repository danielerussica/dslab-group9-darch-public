"""Drawing judge v2: a small pipeline instead of one call, built on the lessons of the Meta-Harness runs
(split into parts, transcribe the figure first, let code do the exact work, no self-check), with the
evidence written before every verdict.

1. Solution sheet, once per task and saved: the open judge lists the elements the official solution draws,
   grouped by drawing sub-question, without grading. A human can check and correct the saved file.
2. Facts from code: direction, length and value of every drawn element, from the drawing's JSON.
3. One check call per sub-question (at most MAX_PARTS): for each solution element, evidence, then a verdict.
4. Code adds up the score: yes 1, partly 0.5, no or not checked 0; parts weighted by their points.

Only this module and drawing/judge.py read official solutions; a closed model never runs them. Sheets and
check replies hold solution content and stay under data/.
"""
import json
import math
from pathlib import Path

from PIL import Image

from drawing import canvas, judge, tasks
from drawing.harness import _json

MAX_PARTS = 4
MAX_FACTS = 120
VERDICT = {"yes": 1.0, "partly": 0.5, "no": 0.0}
TOKENS = 6000

SHEET_PROMPT = """You prepare the grading of one task from the ETH exam "Structural Design I and II". Do NOT grade anything.
The task as the students saw it:
---
{task_text}
---
The official solution, as text:
---
{solution_text}
---
The images are the official solution page(s).

List every element that the official solution DRAWS for the sub-questions that ask for a drawing (force
diagram, funicular, thrust line, forces or reactions drawn in the form diagram), grouped by sub-question.
Leave out sub-questions that ask only for numbers or words. For each element give what a grader needs to
recognise it on a student's page:
- "what": the force or line it stands for, e.g. "member 3 of flow 1-5", "support reaction A", "resultant R"
- "where": where it starts and ends, named by printed points, supports, nodes or other elements, e.g. "from
  the top corner of the given triangle A-F-B"
- "direction": parallel to which member or line, or an angle in degrees from the horizontal
- "size": its value in kN, or its length relative to a given printed force, e.g. "about 1.8 x F"
- "style": colour, or tension / compression, if the solution marks it
"points": the points of the sub-question if the solution shows them, else null.
Reply with ONLY one JSON object:
{{"subquestions": [{{"id": "a", "asks": "<one line>", "points": null, "elements": [
  {{"id": "a1", "what": "", "where": "", "direction": "", "size": "", "style": ""}}]}}]}}"""

CHECK_PROMPT = """You grade one part of a student's answer to the ETH exam "Structural Design I and II".
The student answered by drawing on the exam page. The task as the students saw it:
---
{task_text}
---
This part asks: {asks}
The elements the official solution draws for this part:
{elements}
The images are, in this order: the student's page(s) (coloured lines, arrows, points and labels are the
student's; everything else was printed on the exam), then the official solution page(s).

Facts measured by code from the student's drawing (pixel coordinates on the student's page, x to the right,
y downward; angle in degrees counter-clockwise from the +x axis; kN at the force scale the student stated.
The printed figure may not match its stated scale, so compare sizes relative to the given printed forces
and to each other):
{facts}

For EACH solution element, in the order above: first find the student's matching element, if any, and write
the evidence (where it sits on the printed figure, its direction, its size relative to the given force),
then give the verdict. "yes": present, in the right place, direction and size (about 10 % tolerance:
graphic methods are imprecise). "partly": present but one of these is clearly off. "no": missing, or wrong
in two or more. Labels and written text count only when the drawn element they name is there.
Reply with ONLY one JSON object, the evidence before the verdict:
{{"checks": [{{"element": "<id>", "evidence": "<what you see on the student's page>", "verdict": "yes|partly|no"}}]}}"""


def page_px_per_cm(exam, task) -> float:
    """Pixels per cm of the drawer's canvas, as the harness computes it."""
    original = Image.open(tasks.canvas_pages(exam, task)[0])
    return canvas.px_per_cm(original.size[0], canvas.fit(original).size[0])


def _seg(a: list, b: list, px_per_kn: float | None) -> str:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(-dy, dx)) % 360
    value = f", {length / px_per_kn:.0f} kN" if px_per_kn else ""
    return f"from ({a[0]:.0f},{a[1]:.0f}) to ({b[0]:.0f},{b[1]:.0f}), angle {angle:.0f} deg, length {length:.0f} px{value}"


def facts(spec: dict, px_per_cm: float) -> list[str]:
    """One line per drawn element: type, colour, style, label and its measured geometry."""
    kn_cm = canvas.kn_per_cm(spec.get("force_scale") or "")
    px_per_kn = px_per_cm / kn_cm if kn_cm else None
    lines = []
    for i, el in enumerate(spec["elements"], 1):
        head = f"{i}. {el['type']} {el.get('color', '')} {el.get('style', 'solid')}".rstrip()
        head += f" page {el['page']}" if el.get("page") else ""
        head += f' label "{el["label"]}"' if el.get("label") else ""
        if el["type"] in ("line", "arrow"):
            lines.append(f"{head}, {_seg(el['from'], el['to'], px_per_kn)}")
        elif el["type"] == "polyline":
            segs = "; ".join(_seg(a, b, px_per_kn) for a, b in zip(el["points"], el["points"][1:]))
            lines.append(f"{head}: {segs}")
        else:
            lines.append(f"{head} at ({el['at'][0]:.0f},{el['at'][1]:.0f})")
    return lines[:MAX_FACTS]


def _ask(prompt: str, images: list, chat, key: str) -> dict:
    """One call with one retry when the reply has no JSON object with `key`."""
    for attempt in (1, 2):
        obj = _json(chat(prompt, images, TOKENS * attempt)["text"] or "")
        if isinstance(obj.get(key), list):
            return obj
    raise ValueError(f"no {key} in the judge reply")


def sheet(exam, task: dict, sheet_dir: Path, chat) -> tuple[dict, int]:
    """The task's solution sheet (saved; a human may correct the file) and the number of calls it took."""
    path = Path(sheet_dir) / f"{exam.name}-task-{task['n']:02d}.json"
    if path.is_file():
        return json.loads(path.read_text()), 0
    ref = exam.reference(task)
    prompt = SHEET_PROMPT.format(task_text=judge._task_text(exam, task), solution_text=ref["text"])
    obj = _ask(prompt, list(ref["images"]), chat, "subquestions")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    return obj, 1


def parts(sheet_obj: dict) -> list[dict]:
    """The sheet's sub-questions with elements; beyond MAX_PARTS the rest is merged into the last part."""
    sq = [q for q in sheet_obj.get("subquestions", []) if q.get("elements")]
    if len(sq) <= MAX_PARTS:
        return sq
    head, tail = sq[:MAX_PARTS - 1], sq[MAX_PARTS - 1:]
    pts = [q.get("points") for q in tail]
    return head + [{"id": "+".join(str(q.get("id")) for q in tail), "asks": "; ".join(q.get("asks", "") for q in tail),
                    "points": sum(pts) if all(isinstance(p, (int, float)) for p in pts) else None,
                    "elements": [e for q in tail for e in q["elements"]]}]


def _elements_text(part: dict) -> str:
    keys = ("what", "where", "direction", "size", "style")
    return "\n".join(f"- {e.get('id')}: " + " | ".join(f"{k}: {e[k]}" for k in keys if e.get(k)) for e in part["elements"])


def grade_drawing(exam, task: dict, spec: dict, drawing_pngs: list, px_per_cm: float, sheet_dir: Path,
                  chat=None) -> dict:
    """Score 0-10 of a drawing, with the per-part element verdicts (they hold solution content)."""
    chat = chat or judge.default_chat
    if not any(el["type"] != "text" for el in spec["elements"]):
        return {"score": 0, "garbage": True, "parts": [], "calls": 0}
    sheet_obj, calls = sheet(exam, task, sheet_dir, chat)
    ref = exam.reference(task)
    images = list(drawing_pngs) + list(ref["images"])
    fact_text = "\n".join(facts(spec, px_per_cm))
    graded = []
    for part in parts(sheet_obj):
        prompt = CHECK_PROMPT.format(task_text=judge._task_text(exam, task), asks=part.get("asks", ""),
                                     elements=_elements_text(part), facts=fact_text)
        reply = _ask(prompt, images, chat, "checks")
        calls += 1
        verdicts = {str(c.get("element")): VERDICT.get(str(c.get("verdict")).lower(), 0.0)
                    for c in reply["checks"] if isinstance(c, dict)}
        credit = sum(verdicts.get(str(e.get("id")), 0.0) for e in part["elements"]) / len(part["elements"])
        graded.append({"id": part.get("id"), "points": part.get("points"), "credit": round(credit, 3),
                       "checks": reply["checks"]})
    if not graded:
        raise ValueError("the solution sheet lists no drawn element")
    use_points = all(isinstance(p["points"], (int, float)) and p["points"] > 0 for p in graded)
    weights = [p["points"] if use_points else 1 for p in graded]
    score = 10 * sum(w * p["credit"] for w, p in zip(weights, graded)) / sum(weights)
    return {"score": round(score, 1), "garbage": False, "parts": graded, "calls": calls}
