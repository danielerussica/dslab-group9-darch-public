"""Prompts of the draw-to-solve agent. The agent gets the task only: no answer, no solution."""

AGENT_PROMPT = """You are sitting the ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
Solve the task below by constructing on the exam page, step by step, as a student does with ruler and
pencil. You call tools; code draws and measures exactly.

{pages_note} Each page is {w} x {h} pixels with a light blue grid every 100 pixels (numbers on the edges);
origin top-left, x to the right, y downward. One centimetre on the printed page is {px_cm:.1f} pixels.
Angles are degrees counter-clockwise from the +x axis, with y up (90 = straight up on the page).

The task:
---
{task_text}
---

Conventions: tension red, compression blue, external forces and support reactions green, construction lines
grey and dashed, short labels (names and values). Everything you leave on the page is graded as your
drawing, so keep only what belongs to the answer; construction tools compute without drawing unless you
pass "draw": true.

Tools:
{tools}

Each turn, reply with ONLY one JSON object:
{{"thought": "<short reasoning: what you know, what you do next>", "calls": [{{"tool": "<name>", "args": {{...}}}}]}}
At most 6 calls per turn; calls run in order, finish last. You have {max_turns} turns in total; this is turn
{turn}. End with "finish": its answer is your full written answer to every sub-question (results with values
taken from your measurements, short reasons, and what your drawing shows). Without finish your written
answer is empty.

Earlier turns (your thoughts, calls and their results):
{history}"""

TOOLS = """- draw {"elements": [...], "page": 0}: add elements (page optional, default each element's own or 0); returns their ids. Element types:
  {"type": "line" | "arrow", "from": [x, y], "to": [x, y], "color": "...", "style": "solid" | "dashed", "label": "..."}
  {"type": "polyline", "points": [[x, y], ...], ...}   {"type": "point", "at": [x, y], "label": "A"}
  {"type": "text", "at": [x, y], "text": "S1 = 35 kN"}
  {"type": "force", "from": [x, y], "value_kn": 300, "angle_deg": 30 | "parallel_to": [[x1, y1], [x2, y2]], "sense": 1 | -1}
  (a force is drawn to the force scale; set it first). Every element may carry "page": n.
- erase {"ids": ["e3", ...]}: remove elements.
- set_force_scale {"force_ref": {"from": [x, y], "to": [x, y], "value_kn": 400}} or {"force_scale": "1 cm = 200 kN"}:
  calibrate on a force printed on the page (its two ends and printed value; it wins: printed figures do not
  always match their stated scale), or use a written scale. Returns pixels per kN.
- measure {"a": [x, y], "b": [x, y]}: distance (px, cm, kN at the force scale) and angle from a to b.
- parallel {"through": [x, y], "to": [[x1, y1], [x2, y2]] | "angle_deg": 30, "length": 200, "draw": false}:
  a line through a point, parallel to a line or at an angle; without length it runs across the page.
- intersect {"line1": [[x, y], [x, y]], "line2": [[x, y], [x, y]]}: where two (infinite) lines cross.
- polygon_close {"points": [[x, y], ...], "draw": false}: the vector closing a force polygon (last point back
  to the first): length, kN and angle.
- zoom {"box": [x0, y0, x1, y1], "page": 0}: an enlarged crop, shown to you next turn.
- view_page {"index": 0}: shows a reference page of the task again (they were shown in turn 1).
- finish {"answer": "..."}: ends the task with your full written answer."""
