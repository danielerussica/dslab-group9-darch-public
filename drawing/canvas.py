"""Draw a model's answer onto the task page.

The model sees the page with a coordinate grid and returns its drawing as JSON:
{"scale": "1 cm = 10 kN", "elements": [{"type": "arrow", "from": [x, y], "to": [x, y],
"color": "red", "label": "S1 = 40 kN"}, ...]} in pixels of that page, origin top-left.
parse_spec reads and checks it; render draws it on a copy of the page.
Lines, arrows and polylines may be "dashed". Every element may name its "page" (multi-page worksheets).
A "force" element (from, value_kn, angle_deg or parallel_to + sense) becomes an arrow drawn to the
reply's "force_scale" (for example "1 cm = 200 kN") at the page's px_per_cm.
"""
import json
import math
import re

from PIL import Image, ImageDraw, ImageFont

COLORS = {"red": (214, 40, 40), "blue": (31, 90, 200), "black": (20, 20, 20),
          "green": (40, 150, 70), "orange": (230, 110, 20), "grey": (120, 120, 120)}
GRID_COLOR = (150, 185, 230)
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TWO_POINTS = ("line", "arrow")
ONE_POINT = ("point", "text")
STYLES = ("solid", "dashed")
DASH_ON, DASH_OFF = 12, 8
SCALE_RE = re.compile(r"1\s*cm\s*[=≙:]\s*([\d.]+)\s*kN", re.IGNORECASE)


def px_per_cm(original_px_width: int, fitted_px_width: int, dpi: int = 150) -> float:
    """Pixels per centimetre of the page as the model sees it (pages are rendered at dpi)."""
    return fitted_px_width / (original_px_width / dpi * 2.54)


def kn_per_cm(scale_text: str) -> float | None:
    """The force scale in "1 cm = N kN", or None."""
    m = SCALE_RE.search(scale_text or "")
    return float(m.group(1)) if m else None


def _font(size: int):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def fit(page: Image.Image, long_side: int = 1600) -> Image.Image:
    """Scale the page so its longer side is long_side pixels (a copy)."""
    w, h = page.size
    k = long_side / max(w, h)
    return page.convert("RGB").resize((round(w * k), round(h * k)), Image.LANCZOS)


def add_grid(page: Image.Image, step: int = 100) -> Image.Image:
    """A copy of the page with a light grid every step pixels and the coordinates on its edges."""
    out = page.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    w, h = out.size
    font = _font(14)
    for x in range(step, w, step):
        d.line([(x, 0), (x, h)], fill=GRID_COLOR, width=1)
        d.text((x + 2, 2), str(x), fill=GRID_COLOR, font=font)
        d.text((x + 2, h - 18), str(x), fill=GRID_COLOR, font=font)
    for y in range(step, h, step):
        d.line([(0, y), (w, y)], fill=GRID_COLOR, width=1)
        d.text((2, y + 2), str(y), fill=GRID_COLOR, font=font)
        d.text((w - 40, y + 2), str(y), fill=GRID_COLOR, font=font)
    return out


def _json_candidates(text: str) -> list[str]:
    blocks = re.findall(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, flags=re.S)
    if blocks:
        return list(reversed(blocks))
    cands = []
    for a, b in (("{", "}"), ("[", "]")):
        start, end = text.find(a), text.rfind(b)
        if 0 <= start < end:
            cands.append(text[start:end + 1])
    return cands


def _point(p, size) -> list[float] | None:
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p):
        return None
    w, h = size
    return [min(max(p[0], 0), w), min(max(p[1], 0), h)]


def _force_end(el: dict, start: list, px_per_kn: float | None) -> list | None:
    """End point of a force arrow of value_kn drawn at px_per_kn, or None."""
    value = el.get("value_kn")
    if not px_per_kn or not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if isinstance(el.get("angle_deg"), (int, float)):
        a = math.radians(el["angle_deg"])
        dx, dy = math.cos(a), -math.sin(a)  # counter-clockwise on the page, y downward
    else:
        ends = el.get("parallel_to")
        if not (isinstance(ends, list) and len(ends) == 2 and all(_point(p, (1e9, 1e9)) for p in ends)):
            return None
        dx, dy = ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]
        norm = math.hypot(dx, dy)
        if not norm:
            return None
        sense = -1 if el.get("sense") == -1 else 1
        dx, dy = sense * dx / norm, sense * dy / norm
    n = abs(value) * px_per_kn
    return [start[0] + dx * n, start[1] + dy * n]


def _clean(el: dict, size, px_per_kn: float | None = None, pages: int = 1) -> dict | None:
    """A checked copy of one element, or None if it cannot be drawn."""
    if not isinstance(el, dict):
        return None
    kind = el.get("type")
    page = el.get("page", 0)
    if not isinstance(page, int) or isinstance(page, bool) or not 0 <= page < pages:
        return None
    color = el.get("color") if el.get("color") in COLORS else "black"
    label = str(el.get("label") or el.get("text") or "")[:80]
    base = {"color": color, "label": label, "page": page}
    style = el.get("style") if el.get("style") in STYLES else "solid"
    if kind == "force":
        a = _point(el.get("from"), size)
        end = _force_end(el, a, px_per_kn) if a else None
        b = _point(end, size) if end else None
        return {"type": "arrow", "from": a, "to": [round(v, 1) for v in b], "style": style, **base} if b else None
    if kind in TWO_POINTS:
        a, b = _point(el.get("from"), size), _point(el.get("to"), size)
        return {"type": kind, "from": a, "to": b, "style": style, **base} if a and b else None
    if kind == "polyline":
        pts = [_point(p, size) for p in el.get("points") or []]
        if len(pts) < 2 or None in pts:
            return None
        return {"type": kind, "points": pts, "style": style, **base}
    if kind in ONE_POINT:
        at = _point(el.get("at"), size)
        if not at or (kind == "text" and not label):
            return None
        return {"type": kind, "at": at, **base}
    return None


MIN_REF_PX = 10  # a reference force shorter than this cannot set a scale


def _force_ref(raw: dict, size) -> tuple[dict | None, float | None]:
    """The printed force the drawer calibrates on ({"from", "to", "value_kn"}) and its pixels per kN, or None."""
    ref = raw.get("force_ref")
    if not isinstance(ref, dict):
        return None, None
    a, b, value = _point(ref.get("from"), size), _point(ref.get("to"), size), ref.get("value_kn")
    if a is None or b is None or not isinstance(value, (int, float)) or isinstance(value, bool) or value == 0:
        return None, None
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    if length < MIN_REF_PX:
        return None, None
    return {"from": a, "to": b, "value_kn": value}, length / abs(value)


def parse_spec(reply: str, size: tuple[int, int], px_per_cm: float | None = None, pages: int = 1) -> dict:
    """The drawing in the reply: the last JSON block, its elements checked and clamped to the page.

    px_per_cm: the page scale, needed for "force" elements; pages: how many pages the drawer may use."""
    for cand in _json_candidates(reply or ""):
        try:
            raw = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, list):  # a bare list of elements
            raw = {"elements": raw}
        if isinstance(raw, dict) and isinstance(raw.get("elements"), list):
            force_scale = str(raw.get("force_scale") or "")
            kn = kn_per_cm(force_scale)
            ref, px_per_kn = _force_ref(raw, size)  # a printed force beats the written scale (they can disagree)
            if px_per_kn is None:
                px_per_kn = px_per_cm / kn if px_per_cm and kn else None
            cleaned = [_clean(e, size, px_per_kn, pages) for e in raw["elements"]]
            kept = [e for e in cleaned if e]
            return {"scale": str(raw.get("scale") or ""), "force_scale": force_scale, "force_ref": ref,
                    "elements": kept, "dropped": len(cleaned) - len(kept)}
    # No block parses (a typo such as a missing quote): keep every element object that parses alone.
    pieces = re.findall(r"\{[^{}]*\}", reply or "")
    raw = []
    for piece in pieces:
        try:
            obj = json.loads(piece)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "type" in obj:
            raw.append(obj)
    cleaned = [_clean(e, size, None, pages) for e in raw]
    kept = [e for e in cleaned if e]
    bad = sum(1 for piece in pieces if '"type"' in piece) - len(kept)
    return {"scale": "", "force_scale": "", "force_ref": None, "elements": kept, "dropped": bad if kept else 0}


def _segments(points: list, style: str) -> list:
    """The pieces of a path to draw: the whole path, or dashes of DASH_ON px with DASH_OFF px gaps."""
    if style != "dashed":
        return [points]
    pieces = []
    for a, b in zip(points, points[1:]):
        n = math.hypot(b[0] - a[0], b[1] - a[1])
        t = 0.0
        while t < n:
            e = min(t + DASH_ON, n)
            pieces.append([(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n),
                           (a[0] + (b[0] - a[0]) * e / n, a[1] + (b[1] - a[1]) * e / n)])
            t = e + DASH_OFF
    return pieces


def _arrow_head(d: ImageDraw.ImageDraw, a, b, color, size: int = 16) -> None:
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    left = (b[0] - size * math.cos(ang - 0.4), b[1] - size * math.sin(ang - 0.4))
    right = (b[0] - size * math.cos(ang + 0.4), b[1] - size * math.sin(ang + 0.4))
    d.polygon([tuple(b), left, right], fill=color)


def render(page: Image.Image, spec: dict, width: int = 4, page_index: int = 0) -> Image.Image:
    """A copy of the page with the spec's elements of page page_index drawn on it."""
    out = page.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    font = _font(18)
    for el in spec.get("elements", []):
        if el.get("page", 0) != page_index:
            continue
        color = COLORS.get(el.get("color"), COLORS["black"])
        kind, label = el["type"], el.get("label", "")
        if kind in TWO_POINTS:
            a, b = el["from"], el["to"]
            for piece in _segments([tuple(a), tuple(b)], el.get("style", "solid")):
                d.line(piece, fill=color, width=width)
            if kind == "arrow":
                _arrow_head(d, a, b, color)
            anchor = ((a[0] + b[0]) / 2 + 6, (a[1] + b[1]) / 2 + 4)
        elif kind == "polyline":
            for piece in _segments([tuple(p) for p in el["points"]], el.get("style", "solid")):
                d.line(piece, fill=color, width=width, joint="curve")
            anchor = (el["points"][0][0] + 6, el["points"][0][1] + 4)
        elif kind == "point":
            x, y = el["at"]
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=color)
            anchor = (x + 8, y - 22)
        else:  # text
            anchor = tuple(el["at"])
        if label:
            d.text(anchor, label, fill=color, font=font)
    return out
