"""The open drawing judge (qwen3.5 on CSCS), the faithfulness check, and the judge controls.

Only this module reads the official solutions (exam.reference). A closed model never runs it. Both
judge prompts grade only the sub-questions the task asks to draw; the drawing prompt never sees the
text answer. Replies use the format of baseline/judge.py; reasons go to the caller, which keeps them
under data/.
"""
import random

from baseline import models
from baseline.judge import parse_grade
from drawing.harness import _json

JUDGE = "qwen3.5"
FAILURES = ("nothing_drawn", "missing_element", "wrong_position", "wrong_direction", "wrong_scale", "other")
CONTROL_STOP = {"blank_max": 2, "random_max": 2, "shift_min_gap": 2}
SHIFT_PX = 200

SCOPE = """Grade ONLY the sub-questions of this task that ask for a drawing (force diagram, funicular, thrust
line, forces drawn in the form diagram). Ignore sub-questions that ask for numbers or explanations in
words. The score 0 to 10 is the share of those drawing sub-questions that the student solves correctly,
weighted by their points if the solution shows points, else equally."""

REPLY = """Reply with one JSON object and nothing after it:
{{"score": <0-10>, "garbage": <true|false>, "reason": "<one sentence: what was right, what was wrong>"}}"""

DRAWING_PROMPT = """You grade one answer from the ETH exam "Structural Design I and II".
The student answered by DRAWING on the exam page. The task as the students saw it:
---
{task_text}
---
The official solution, as text:
---
{solution_text}
---
The images are, in this order: the student's page(s) with the drawing in colour (red, blue, black, green,
orange lines, arrows, points and short labels; everything else was printed on the exam and earns nothing),
then the official solution page(s).

{scope}
Rules, geometry first:
- First find where each drawn element sits on the printed figure: its supports, hinges, nodes and load lines,
  and the scales printed on the page. An element earns credit only where it sits where the solution's element
  sits on this figure: a funicular, cable or thrust line must pass through the given supports and hinges,
  forces in the form diagram must act at the correct points, and force-diagram vectors must be parallel to
  what they stand for, with lengths that match the stated scale (about 10 % tolerance: graphic methods are
  imprecise).
- An element moved away from the printed figure, or drawn to the wrong scale, earns nothing, even when its
  shape is right.
- Labels earn nothing on their own: a value written next to a drawing counts only when the drawn element it
  names is correct.
- garbage is true when nothing relevant is drawn (an empty page or random marks); score 0 then.
{reply}"""

TEXT_PROMPT = """You grade one answer from the ETH exam "Structural Design I and II".
The task as the students saw it:
---
{task_text}
---
The official solution, as text:
---
{solution_text}
---
The images are the official solution page(s). The student's answer, in words:
---
{answer}
---
{scope}
Rules:
- The student answered in words. A text description of a drawing counts when it would let a draughtsman
  reproduce the correct figure.
- A number counts as correct within 10 % of the official value.
- garbage is true for repetition loops, random text or an answer with no task content; score 0 then.
{reply}"""

FAITHFUL_PROMPT = """The images show a drawing on an exam page (coloured lines, arrows, points and labels).
It was meant to show this answer, written in words:
---
{answer}
---
The task was:
---
{task_text}
---
Check only whether the drawing shows what the answer says: every force, direction, value, shape and label
it states, at the places on the printed figure the answer refers to. Do not judge whether the answer is right.
Reply with one JSON object:
{{"faithful": <true|false>, "failures": [<any of "nothing_drawn", "missing_element", "wrong_position",
"wrong_direction", "wrong_scale", "other">]}}"""


def default_chat(text: str, images: list, max_tokens: int) -> dict:
    return models.chat(models.MODELS[JUDGE], text, images, temperature=0.0, max_tokens=max_tokens,
                       extra=models.OPTIONS.get(JUDGE, {}))


def _task_text(exam, task: dict) -> str:
    return (exam.items_dir / task["text"]).read_text() if task.get("text") else task["title"]


def _grade(prompt: str, images: list, chat) -> dict:
    for attempt in (1, 2):  # the retry runs only when the first reply had no grade (as baseline/judge.py)
        reply = chat(prompt, images, 2000 * attempt)
        try:
            return parse_grade(reply["text"])
        except ValueError:
            if attempt == 2:
                raise


def grade_drawing(exam, task: dict, drawing_pngs: list, chat=None) -> dict:
    ref = exam.reference(task)
    prompt = DRAWING_PROMPT.format(task_text=_task_text(exam, task), solution_text=ref["text"], scope=SCOPE,
                                   reply=REPLY.format())
    return _grade(prompt, list(drawing_pngs) + list(ref["images"]), chat or default_chat)


def grade_text(exam, task: dict, text: str, chat=None) -> dict:
    ref = exam.reference(task)
    prompt = TEXT_PROMPT.format(task_text=_task_text(exam, task), solution_text=ref["text"], answer=text,
                                scope=SCOPE, reply=REPLY.format())
    return _grade(prompt, list(ref["images"]), chat or default_chat)


def check_faithful(task_text: str, ref_text: str, drawing_pngs: list, chat=None) -> dict:
    reply = (chat or default_chat)(FAITHFUL_PROMPT.format(answer=ref_text, task_text=task_text),
                                   list(drawing_pngs), 1500)
    obj = _json(reply["text"])
    failures = [f if f in FAILURES else "other" for f in obj.get("failures") or [] if isinstance(f, str)]
    return {"faithful": obj.get("faithful") is True, "failures": failures}


def _shift(p: list, w: int) -> list:
    return [min(p[0] + SHIFT_PX, w), p[1]]


def controls(page, faithful_spec: dict, seed: int) -> dict:
    """Three control drawings (specs) for the page: blank, random shapes, and the faithful one shifted."""
    w, h = page.size
    rng = random.Random(seed)
    base = {k: faithful_spec.get(k, "") for k in ("scale", "force_scale")} | {"dropped": 0}
    shifted = []
    for el in faithful_spec["elements"]:
        el = dict(el)
        for key in ("from", "to", "at"):
            if key in el:
                el[key] = _shift(el[key], w)
        if "points" in el:
            el["points"] = [_shift(p, w) for p in el["points"]]
        shifted.append(el)
    rand = [{"type": "line", "from": [rng.uniform(0, w), rng.uniform(0, h)], "to": [rng.uniform(0, w),
             rng.uniform(0, h)], "color": rng.choice(["red", "blue", "black", "green"]), "label": "",
             "page": el.get("page", 0), "style": "solid"} for el in faithful_spec["elements"]]
    return {"blank": base | {"elements": []}, "random": base | {"elements": rand},
            "shifted": base | {"elements": shifted}}


MIN_ORIGINAL = 4  # a drawing must score at least this on its own before its shifted copy can show a gap


def control_means(graded: list[dict]) -> dict:
    """Means of the control grades. graded: per drawing, kind -> its grades. blank and random over all
    drawings; faithful and shifted over the drawings whose own mean is at least MIN_ORIGINAL."""
    def avg(xs):
        return round(sum(xs) / len(xs), 2) if xs else 0.0
    scoring = [g for g in graded if avg(g["faithful"]) >= MIN_ORIGINAL]
    return {"blank": avg([x for g in graded for x in g["blank"]]),
            "random": avg([x for g in graded for x in g["random"]]),
            "faithful": avg([x for g in scoring for x in g["faithful"]]),
            "shifted": avg([x for g in scoring for x in g["shifted"]]), "drawings": len(scoring)}


def controls_pass(means: dict) -> bool:
    """The stop rule of the design: blank and random at most 2, shifted at least 2 below faithful."""
    return (means["blank"] <= CONTROL_STOP["blank_max"] and means["random"] <= CONTROL_STOP["random_max"]
            and means["faithful"] - means["shifted"] >= CONTROL_STOP["shift_min_gap"])
