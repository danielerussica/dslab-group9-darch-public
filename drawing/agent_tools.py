"""Tools of the draw-to-solve agent. A Board holds the canvas pages and the drawn elements; every tool is a
plain function on the board that returns a JSON-able result. Coordinates are page pixels of the 1600 px page
(x right, y down); angles are degrees counter-clockwise from +x with y up, as in the force tool.
"""
import json
import math
from dataclasses import dataclass, field

from PIL import Image

from drawing import canvas


@dataclass
class Board:
    pages: list
    px_per_cm: float
    elements: dict = field(default_factory=dict)
    force_ref: dict | None = None
    force_scale: str = ""
    next_id: int = 1

    @property
    def size(self) -> tuple[int, int]:
        return self.pages[0].size

    @property
    def px_per_kn(self) -> float | None:
        if self.force_ref:
            return canvas._force_ref({"force_ref": self.force_ref}, self.size)[1]
        kn = canvas.kn_per_cm(self.force_scale)
        return self.px_per_cm / kn if kn else None

    def spec(self) -> dict:
        return {"scale": "", "force_scale": self.force_scale, "force_ref": self.force_ref,
                "elements": list(self.elements.values()), "dropped": 0}

    def render(self, page: int, grid: bool) -> Image.Image:
        base = canvas.add_grid(self.pages[page]) if grid else self.pages[page]
        return canvas.render(base, self.spec(), page_index=page)

    def add(self, element: dict) -> str:
        eid = f"e{self.next_id}"
        self.next_id += 1
        self.elements[eid] = element
        return eid


def draw(board: Board, elements: list, page: int | None = None) -> dict:
    """Add elements (line, arrow, polyline, point, text, force); returns their ids. `page` applies to the
    elements that do not give their own."""
    ids, notes, dropped = [], [], 0
    for el in elements if isinstance(elements, list) else []:
        if page is not None and isinstance(el, dict) and "page" not in el:
            el = el | {"page": page}
        if isinstance(el, dict) and el.get("type") == "force" and board.px_per_kn is None:
            dropped += 1
            if "force needs set_force_scale first" not in notes:
                notes.append("force needs set_force_scale first")
            continue
        clean = canvas._clean(el, board.size, board.px_per_kn, len(board.pages))
        if clean is None:
            dropped += 1
        else:
            ids.append(board.add(clean))
    return {"ids": ids, "dropped": dropped, "notes": notes}


def erase(board: Board, ids: list) -> dict:
    erased = [i for i in ids if board.elements.pop(i, None) is not None]
    return {"erased": erased, "unknown": [i for i in ids if i not in erased]}


def set_force_scale(board: Board, force_ref: dict | None = None, force_scale: str | None = None) -> dict:
    """Calibrate on a printed force (wins) or on a written scale."""
    if force_ref is not None:
        ref, px = canvas._force_ref({"force_ref": force_ref}, board.size)
        board.force_ref = ref
    if force_scale is not None:
        board.force_scale = str(force_scale)
    source = "force_ref" if board.force_ref else ("force_scale" if canvas.kn_per_cm(board.force_scale) else None)
    return {"px_per_kn": board.px_per_kn, "source": source}


def _pt(p) -> list[float]:
    if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(isinstance(v, (int, float)) for v in p):
        raise ValueError(f"a point must be [x, y], got {p!r}")
    return [float(p[0]), float(p[1])]


def _angle(dx: float, dy: float) -> float | None:
    """Degrees counter-clockwise from +x with y up, for a page vector (dx, dy) with y down."""
    return None if dx == 0 and dy == 0 else round(math.degrees(math.atan2(-dy, dx)) % 360, 1)


def _r(p) -> list[float]:
    return [round(p[0], 1), round(p[1], 1)]


def _drawn_line(board: Board, a, b, color: str, style: str, page: int, label: str) -> str | None:
    el = canvas._clean({"type": "line", "from": a, "to": b, "color": color, "style": style, "page": page,
                        "label": label}, board.size, None, len(board.pages))
    return board.add(el) if el else None


def measure(board: Board, a: list, b: list) -> dict:
    """Distance and direction from a to b: pixels, cm on the page, kN at the force scale."""
    a, b = _pt(a), _pt(b)
    px = math.hypot(b[0] - a[0], b[1] - a[1])
    k = board.px_per_kn
    return {"px": round(px, 1), "cm": round(px / board.px_per_cm, 2), "kn": round(px / k, 1) if k else None,
            "angle_deg": _angle(b[0] - a[0], b[1] - a[1])}


def _page_clip(p: list, d: tuple, size: tuple) -> tuple[list, list]:
    """The two points where the infinite line p + t*d leaves the page box."""
    w, h = size
    ts = []
    for lim, i in ((0, 0), (w, 0), (0, 1), (h, 1)):
        if d[i]:
            t = (lim - p[i]) / d[i]
            q = (p[0] + t * d[0], p[1] + t * d[1])
            if -1e-6 <= q[0] <= w + 1e-6 and -1e-6 <= q[1] <= h + 1e-6:
                ts.append(t)
    t0, t1 = min(ts), max(ts)
    return [p[0] + t0 * d[0], p[1] + t0 * d[1]], [p[0] + t1 * d[0], p[1] + t1 * d[1]]


def parallel(board: Board, through: list, to: list | None = None, angle_deg: float | None = None,
             length: float | None = None, draw: bool = False, color: str = "grey", style: str = "dashed",
             page: int = 0, label: str = "") -> dict:
    """A line through a point, parallel to a line (two points) or at an angle; across the page or of a length."""
    p = _pt(through)
    if to is not None:
        a, b = _pt(to[0]), _pt(to[1])
        d = (b[0] - a[0], b[1] - a[1])
    elif angle_deg is not None:
        d = (math.cos(math.radians(angle_deg)), -math.sin(math.radians(angle_deg)))
    else:
        raise ValueError("give 'to' (a line as two points) or 'angle_deg'")
    n = math.hypot(*d)
    if n == 0:
        raise ValueError("the line 'to' has zero length")
    d = (d[0] / n, d[1] / n)
    if length is not None:
        half = float(length) / 2
        ends = [p[0] - half * d[0], p[1] - half * d[1]], [p[0] + half * d[0], p[1] + half * d[1]]
    else:
        ends = _page_clip(p, d, board.size)
    out = {"from": _r(ends[0]), "to": _r(ends[1])}
    if draw:
        out["id"] = _drawn_line(board, out["from"], out["to"], color, style, page, label)
    return out


def intersect(board: Board, line1: list, line2: list) -> dict:
    """Intersection of two infinite lines, each given by two points."""
    (x1, y1), (x2, y2) = _pt(line1[0]), _pt(line1[1])
    (x3, y3), (x4, y4) = _pt(line2[0]), _pt(line2[1])
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return {"parallel": True}
    a, b = x1 * y2 - y1 * x2, x3 * y4 - y3 * x4
    return {"point": _r(((a * (x3 - x4) - (x1 - x2) * b) / den, (a * (y3 - y4) - (y1 - y2) * b) / den))}


def polygon_close(board: Board, points: list, draw: bool = False, color: str = "grey", style: str = "dashed",
                  page: int = 0, label: str = "") -> dict:
    """The vector that closes a chain of points (a force polygon): from the last point back to the first."""
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("need at least 2 points")
    pts = [_pt(p) for p in points]
    out = {"from": _r(pts[-1]), "to": _r(pts[0])} | {k: v for k, v in measure(board, pts[-1], pts[0]).items()
                                                      if k in ("px", "kn", "angle_deg")}
    if draw:
        out["id"] = _drawn_line(board, out["from"], out["to"], color, style, page, label)
    return out


MAX_CALLS_PER_TURN = 6


def zoom(board: Board, box: list, page: int = 0) -> dict:
    if not isinstance(box, list) or len(box) != 4 or not all(isinstance(v, (int, float)) for v in box):
        raise ValueError("box must be [x0, y0, x1, y1]")
    return {"kind": "zoom", "page": int(page), "box": box}


def view_page(board: Board, index: int) -> dict:
    return {"kind": "page", "index": int(index)}


def finish(board: Board, answer: str = "") -> dict:
    return {"answer": str(answer)}


TOOLS = {"draw": draw, "erase": erase, "set_force_scale": set_force_scale, "measure": measure,
         "parallel": parallel, "intersect": intersect, "polygon_close": polygon_close, "zoom": zoom,
         "view_page": view_page, "finish": finish}
IMAGE_TOOLS = ("zoom", "view_page")


def parse_turn(reply: str) -> tuple[str, list, str | None]:
    """(thought, calls, error) from the last JSON object in the reply that has a "calls" list."""
    for cand in reversed(canvas._json_candidates(reply or "")):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("calls"), list):
            return str(obj.get("thought") or ""), [c for c in obj["calls"] if isinstance(c, dict)], None
    return "", [], "no JSON turn found"


def run_tool(board: Board, call: dict) -> dict:
    """Run one call; errors are returned, never raised."""
    name = call.get("tool")
    out = {"tool": name, "ok": False, "result": None, "error": None, "image": None}
    fn = TOOLS.get(name)
    if fn is None:
        out["error"] = f"unknown tool {name!r}; tools: {', '.join(TOOLS)}"
        return out
    args = call.get("args") or {}
    if not isinstance(args, dict):
        out["error"] = "args must be an object"
        return out
    try:
        result = fn(board, **args)
    except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["ok"] = True
    if name in IMAGE_TOOLS:
        out["image"] = result
    else:
        out["result"] = result
    return out


def run_turn(board: Board, calls: list) -> list[dict]:
    """Run a turn's calls in order, finish last; calls beyond the limit are refused."""
    allowed, over = calls[:MAX_CALLS_PER_TURN], calls[MAX_CALLS_PER_TURN:]
    ordered = [c for c in allowed if c.get("tool") != "finish"] + [c for c in allowed if c.get("tool") == "finish"]
    results = [run_tool(board, c) for c in ordered]
    return results + [{"tool": c.get("tool"), "ok": False, "result": None, "error": "over the 6-call limit",
                       "image": None} for c in over]
