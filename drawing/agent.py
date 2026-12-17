"""The draw-to-solve agent loop: the drawer sees the task and the current page, calls tools turn by turn, and
ends with a written answer. Every turn is logged so that a rollout can be replayed.

Files in `out`: ref-k.png (reference pages), frame-NN-p.png (canvas pages with grid after turn NN; NN = 00 is
the blank start), zoom-NN-k.png, turn-NN.json (reply, thought, calls, results, error, images_sent),
final.json (the drawing), final-p.png, answer.txt, meta.json.
"""
import json
import time
from pathlib import Path

from PIL import Image

from drawing import agent_prompts, agent_tools, canvas, harness, tasks

MAX_TURNS = 20
SAFETY_S = 7200
HISTORY_CHARS = 1500


def _history_line(n: int, thought: str, calls: list, results: list, error: str | None) -> str:
    slim = [{k: r[k] for k in ("tool", "ok", "result", "error") if r.get(k) is not None} for r in results]
    line = f"Turn {n}: thought: {thought}\n  calls: {json.dumps(calls)}\n  results: {json.dumps(slim)}"
    if error:
        line += f"\n  error: {error}"
    return line[:HISTORY_CHARS]


def solve(exam, task: dict, drawer: str, out: Path, chat=None, clock=time.monotonic,
          max_turns: int = MAX_TURNS) -> dict:
    """One rollout of `drawer` on `task`; returns the meta record (also in meta.json)."""
    out.mkdir(parents=True, exist_ok=True)
    chat = chat or harness.default_chat(drawer)
    canvas_paths = tasks.canvas_pages(exam, task)
    originals = [Image.open(p) for p in canvas_paths]
    board = agent_tools.Board(pages=[canvas.fit(im) for im in originals],
                              px_per_cm=canvas.px_per_cm(originals[0].size[0], canvas.fit(originals[0]).size[0]))
    refs = []
    for k, name in enumerate(n for n in task.get("images", []) if exam.items_dir / n not in canvas_paths):
        refs.append(out / f"ref-{k}.png")
        canvas.fit(Image.open(exam.items_dir / name)).save(refs[-1])
    task_text = (exam.items_dir / task["text"]).read_text() if task.get("text") else task["title"]
    w, h = board.size
    pages_note = ("The first image is the page you draw on." if len(board.pages) == 1 else
                  f"The first {len(board.pages)} images are the pages you draw on (page 0, 1, ...).")
    if refs:
        pages_note += f" In turn 1 the next {len(refs)} image(s) are the task's other pages (reference 0, 1, ...)."

    def frames(n: int) -> list[Path]:
        paths = [out / f"frame-{n:02d}-{p}.png" for p in range(len(board.pages))]
        for p, path in enumerate(paths):
            board.render(p, grid=True).save(path)
        return paths

    start = clock()
    history, pending, answer, stopped, turns = [], list(refs), None, "turns", 0
    current = frames(0)
    for n in range(1, max_turns + 1):
        if clock() - start > SAFETY_S:
            stopped = "safety"
            break
        turns = n
        images = current + pending
        prompt = agent_prompts.AGENT_PROMPT.format(
            task_text=task_text, w=w, h=h, px_cm=board.px_per_cm, pages_note=pages_note,
            tools=agent_prompts.TOOLS, history="\n".join(history) or "(none yet)", turn=n, max_turns=max_turns)
        reply = chat(prompt, images)["text"] or ""
        thought, calls, error = agent_tools.parse_turn(reply)
        results = agent_tools.run_turn(board, calls) if not error else []
        pending = []
        for k, r in enumerate(results):
            img = r.get("image")
            if img and img["kind"] == "zoom" and 0 <= img["page"] < len(board.pages):
                crop = harness.zoom(board.render(img["page"], grid=True), img["box"])
                if crop is None:
                    r.update(ok=False, error="zoom box too small or off the page")
                else:
                    pending.append(out / f"zoom-{n:02d}-{k}.png")
                    crop.save(pending[-1])
            elif img and img["kind"] == "page" and 0 <= img["index"] < len(refs):
                pending.append(refs[img["index"]])
            elif img:
                r.update(ok=False, error="no such page")
            if r["tool"] == "finish" and r["ok"]:
                answer = r["result"]["answer"]
        current = frames(n)
        (out / f"turn-{n:02d}.json").write_text(json.dumps(
            {"turn": n, "reply": reply, "thought": thought, "calls": calls, "results": results, "error": error,
             "images_sent": [Path(p).name for p in images]}, indent=1, ensure_ascii=False))
        history.append(_history_line(n, thought, calls, results, error))
        if answer is not None:
            stopped = "finish"
            break
    (out / "final.json").write_text(json.dumps(board.spec(), indent=1))
    for p in range(len(board.pages)):
        board.render(p, grid=False).save(out / f"final-{p}.png")
    (out / "answer.txt").write_text(answer or "")
    meta = {"exam": exam.name, "task": task["n"], "drawer": drawer, "turns": turns,
            "seconds": round(clock() - start, 1), "stopped": stopped, "answered": answer is not None,
            "elements": len(board.elements), "pages": len(board.pages), "references": len(refs),
            "px_per_cm": round(board.px_per_cm, 3)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta
