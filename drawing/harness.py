"""The drawing harness: a drawer puts a correct text answer on the exam page.

Versions: v0 draw, then one look back; v1 = v0 + the force tool (arrows drawn to scale by code);
v2 = v1 + zoom (up to 2 enlarged crops before drawing); v3 = v2 + look-backs until the drawer says done.
Budget per drawing: MAX_CALLS model calls and MAX_SECONDS of wall clock; the last valid drawing counts.
Files in `out`: grid-<p>.png, zoom-<k>.png, reply-NN.txt, step-NN.json, final.json, final-<p>.png, meta.json.
"""
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

from baseline import models
from drawing import canvas, claude_student, prompts, tasks

VERSIONS = ("v0", "v1", "v2", "v3")
MAX_CALLS = 8
MAX_SECONDS = 900
MAX_ZOOMS = 2
ZOOM_FACTOR = 2


def default_chat(drawer: str):
    """(text, images) -> reply dict, for a Claude drawer or a Swiss AI model."""
    if drawer in claude_student.CLAUDE_DRAWERS:
        return lambda text, images: claude_student.claude_chat(claude_student.CLAUDE_DRAWERS[drawer], text, images)
    opts = models.OPTIONS.get(drawer, {})
    extra = {k: v for k, v in opts.items() if k != "max_tokens"}
    return lambda text, images: models.chat(models.MODELS[drawer], text, images, temperature=0.2,
                                            max_tokens=opts.get("max_tokens", 8000), extra=extra)


def zoom(grid_page: Image.Image, box: list, factor: int = ZOOM_FACTOR) -> Image.Image | None:
    """The box of the grid page enlarged, with its original x and y on the top and left edges."""
    w, h = grid_page.size
    x0, y0, x1, y1 = (max(0, min(int(v), lim)) for v, lim in zip(box, (w, h, w, h)))
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    out = grid_page.crop((x0, y0, x1, y1)).resize(((x1 - x0) * factor, (y1 - y0) * factor), Image.LANCZOS)
    d = ImageDraw.Draw(out)
    for x in range((x0 // 50 + 1) * 50, x1, 50):
        d.text(((x - x0) * factor + 2, 2), str(x), fill=(200, 0, 0))
    for y in range((y0 // 50 + 1) * 50, y1, 50):
        d.text((2, (y - y0) * factor + 2), str(y), fill=(200, 0, 0))
    return out


def _json(reply: str) -> dict:
    for cand in reversed(canvas._json_candidates(reply or "")):
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def draw(exam, task: dict, ref_text: str, drawer: str, version: str, out: Path, chat=None,
         clock=time.monotonic) -> dict:
    """Draw ref_text for task on its canvas pages. Returns the meta record (also written to meta.json)."""
    if version not in VERSIONS:
        raise ValueError(f"version must be one of {VERSIONS}")
    out.mkdir(parents=True, exist_ok=True)
    chat = chat or default_chat(drawer)
    originals = [Image.open(p) for p in tasks.canvas_pages(exam, task)]
    pages = [canvas.fit(im) for im in originals]
    size = pages[0].size
    px_cm = canvas.px_per_cm(originals[0].size[0], size[0])
    grids = []
    for i, page in enumerate(pages):
        grids.append(out / f"grid-{i}.png")
        canvas.add_grid(page).save(grids[-1])
    task_text = (exam.items_dir / task["text"]).read_text() if task.get("text") else task["title"]
    tools = (prompts.FORCE_TOOL.format() if version != "v0" else "") + \
            (prompts.ZOOM_TOOL.format(zooms=MAX_ZOOMS) if version in ("v2", "v3") else "")
    pages_note = "The images are the page(s) you draw on." if len(pages) == 1 else \
        f"The images are the {len(pages)} pages you draw on, in order (page 0, 1, ...)."
    draw_text = prompts.DRAW_PROMPT.format(pages_note=pages_note, w=size[0], h=size[1], px_cm=px_cm,
                                           task_text=task_text, answer=ref_text, tools=tools)
    meta = {"exam": exam.name, "task": task["n"], "drawer": drawer, "version": version, "calls": 0,
            "seconds": 0.0, "stopped": "done", "elements": 0, "dropped": 0, "failure": None}
    start = clock()
    best = {"scale": "", "force_scale": "", "force_ref": None, "elements": [], "dropped": 0}

    def ask(text, images):
        if meta["calls"] >= MAX_CALLS:
            meta["stopped"] = "calls"
            return None
        if clock() - start > MAX_SECONDS:
            meta["stopped"] = "time"
            return None
        meta["calls"] += 1
        reply = chat(text, images)
        (out / f"reply-{meta['calls']:02d}.txt").write_text(reply["text"] or "")
        return reply["text"] or ""

    # Draw: a reply with no elements is retried once; v2/v3 may ask for zooms first.
    images, zooms, bad = list(grids), 0, 0
    while not best["elements"]:
        reply = ask(draw_text, images)
        if reply is None:
            break
        obj = _json(reply)
        if version in ("v2", "v3") and obj.get("zoom") and not obj.get("elements") and zooms < MAX_ZOOMS:
            page = obj.get("page", 0) if obj.get("page") in range(len(grids)) else 0
            crop = zoom(Image.open(grids[page]), obj["zoom"]) if isinstance(obj["zoom"], list) and \
                len(obj["zoom"]) == 4 else None
            if crop is not None:
                zooms += 1
                images.append(out / f"zoom-{zooms}.png")
                crop.save(images[-1])
                continue
        spec = canvas.parse_spec(reply, size, px_per_cm=px_cm, pages=len(pages))
        (out / f"step-{meta['calls']:02d}.json").write_text(json.dumps(spec, indent=1))
        if spec["elements"]:
            best = spec
        else:
            bad += 1
            if bad >= 2:
                meta["failure"] = "no_json"
                break

    # Look back: once for v0-v2; for v3 until the drawer says done.
    looks = 0
    while best["elements"] and (looks < 1 or version == "v3"):
        drafts = []
        for i, page in enumerate(pages):
            drafts.append(out / f"draft-{meta['calls']:02d}-{i}.png")
            canvas.render(canvas.add_grid(page), best, page_index=i).save(drafts[-1])
        spec_text = json.dumps({k: best.get(k) for k in ("scale", "force_scale", "force_ref", "elements")})
        reply = ask(prompts.REVIEW_PROMPT.format(w=size[0], h=size[1], spec=spec_text,
                                                 done_note=prompts.DONE_NOTE if version == "v3" else ""), drafts)
        if reply is None:
            break
        looks += 1
        if _json(reply).get("done") is True:
            meta["stopped"] = "done"
            break
        spec = canvas.parse_spec(reply, size, px_per_cm=px_cm, pages=len(pages))
        (out / f"step-{meta['calls']:02d}.json").write_text(json.dumps(spec, indent=1))
        if spec["elements"]:
            best = spec

    (out / "final.json").write_text(json.dumps(best, indent=1))
    for i, page in enumerate(pages):
        canvas.render(page, best, page_index=i).save(out / f"final-{i}.png")
    meta.update(seconds=round(clock() - start, 1), elements=len(best["elements"]), dropped=best["dropped"])
    if not best["elements"] and meta["failure"] is None:
        meta["failure"] = "empty"
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta
