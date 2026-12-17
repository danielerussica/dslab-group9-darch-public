"""Prompts of the drawing harness. The drawer gets the task, a correct text answer and the page(s), and
puts that answer on the page. The prompts never contain official solution material."""

DRAW_PROMPT = """You are sitting the ETH exam "Structural Design I and II" (Tragwerksentwurf I und II).
{pages_note} Each page is {w} x {h} pixels with a light blue grid every 100 pixels (numbers on the edges);
origin top-left, x to the right, y downward. One centimetre on the printed page is {px_cm:.1f} pixels.

The task:
---
{task_text}
---
A correct answer to this task, written in words:
---
{answer}
---
Put this answer on the page as a student would: draw every drawing the task asks for (force diagram /
Kraefteplan, funicular / Seillinie, thrust line, forces in the form diagram / Lageplan) to the scales
printed on the page. Drawings on the given figure start and end exactly on its points; a force diagram goes
at the proposed starting point if the page shows one, else in an empty area. Tension red, compression blue,
loads and reactions black, construction lines green and dashed. Labels are short: names and values only
(at most 80 characters each); longer text is dropped.
{tools}
Reply with ONLY one JSON block:
```json
{{"scale": "<the length scale printed on the page>", "force_scale": "1 cm = <N> kN (as printed; your own choice if none)", "elements": [
  {{"type": "arrow", "from": [x, y], "to": [x, y], "color": "black", "label": "F = 20 kN"}},
  {{"type": "line", "from": [x, y], "to": [x, y], "color": "green", "style": "dashed", "label": "closing line"}},
  {{"type": "polyline", "points": [[x, y], [x, y], [x, y]], "color": "red", "label": "funicular"}},
  {{"type": "point", "at": [x, y], "color": "black", "label": "O"}},
  {{"type": "text", "at": [x, y], "color": "black", "text": "S1 = 35 kN"}}
]}}
```
Every element may carry "page": n (0 = first page) when there are several pages.
"""

FORCE_TOOL = """
Force tool: instead of computing arrow ends yourself, give a force by its value and direction and the code
draws it to scale. If the force diagram shows a printed force with its value, calibrate on it: add
  "force_ref": {{"from": [x, y], "to": [x, y], "value_kn": 400}}
(the two ends of that printed arrow and its printed value) next to "force_scale". The printed figure may not
match its stated scale; the reference wins. Without a reference the code uses "force_scale".
  {{"type": "force", "from": [x, y], "value_kn": 300, "angle_deg": 30, "color": "black", "label": "R"}}
  (angle counter-clockwise from the +x axis), or parallel to two points, optionally reversed:
  {{"type": "force", "from": [x, y], "value_kn": 300, "parallel_to": [[x1, y1], [x2, y2]], "sense": -1}}
"""

ZOOM_TOOL = """
Zoom tool: if you need a closer look at the figure first, reply ONLY with
  {{"zoom": [x0, y0, x1, y1], "page": 0}}
and you get that region enlarged twice, with its original coordinates on the edges (at most {zooms} times).
"""

REVIEW_PROMPT = """The image(s) show your drawing rendered on the page ({w} x {h} pixels, same grid).
Your drawing spec was:
```json
{spec}
```
Check every element against the figure and the answer: do lines start and end on the intended points,
are force-diagram vectors parallel to the members or loads they stand for and to scale, does each force
polygon close, does each label sit next to its element? Reply with ONLY the COMPLETE corrected JSON block
in the same format (all elements, not only the changed ones).{done_note}
"""

DONE_NOTE = ' If the drawing is already right, reply ONLY {"done": true}.'
