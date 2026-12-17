"""The draw-to-solve loop: turns, logs, frames, images per turn, stop rules."""
import json
from pathlib import Path

from PIL import Image

from drawing import agent


class Exam:
    name = "e"

    def __init__(self, folder: Path):
        self.items_dir = folder
        Image.new("RGB", (2481, 1754), "white").save(folder / "p1.png")
        Image.new("RGB", (2481, 1754), "white").save(folder / "p2.png")
        (folder / "t.txt").write_text("Draw the force diagram.")


def task():
    return {"n": 3, "title": "T", "text": "t.txt", "images": ["p1.png", "p2.png"], "worksheet_images": ["p1.png"]}


def turn(thought, *calls):
    return json.dumps({"thought": thought, "calls": [{"tool": t, "args": a} for t, a in calls]})


LINE = ("draw", {"elements": [{"type": "line", "from": [10, 10], "to": [300, 300], "color": "blue"}]})


def scripted(replies):
    seen = []

    def chat(text, images):
        seen.append((text, [Path(p).name for p in images]))
        return {"text": replies[len(seen) - 1] if len(seen) <= len(replies) else replies[-1]}
    return chat, seen


def test_rollout_logs_every_turn_and_finishes(tmp_path):
    chat, _ = scripted([turn("draw", LINE), turn("done", ("finish", {"answer": "answer"}))])
    meta = agent.solve(Exam(tmp_path), task(), "fake", tmp_path / "out", chat=chat)
    out = tmp_path / "out"
    assert meta["stopped"] == "finish" and meta["turns"] == 2 and meta["answered"] is True
    assert meta["px_per_cm"] > 0
    for name in ("turn-01.json", "turn-02.json", "frame-00-0.png", "frame-01-0.png", "final.json", "final-0.png"):
        assert (out / name).is_file(), name
    assert (out / "answer.txt").read_text() == "answer"
    assert len(json.loads((out / "final.json").read_text())["elements"]) == 1
    assert json.loads((out / "turn-01.json").read_text())["thought"] == "draw"


def test_reference_pages_only_in_turn_one_and_on_request(tmp_path):
    chat, seen = scripted([turn("look", LINE), turn("again", ("view_page", {"index": 0})),
                           turn("done", ("finish", {"answer": "a"}))])
    agent.solve(Exam(tmp_path), task(), "fake", tmp_path / "out", chat=chat)
    refs = [any(n.startswith("ref-") for n in names) for _, names in seen]
    assert refs == [True, False, True]


def test_zoom_crop_is_sent_next_turn(tmp_path):
    chat, seen = scripted([turn("zoom", ("zoom", {"box": [0, 0, 200, 200], "page": 0})),
                           turn("done", ("finish", {"answer": "a"}))])
    agent.solve(Exam(tmp_path), task(), "fake", tmp_path / "out", chat=chat)
    assert any(n.startswith("zoom-") for n in seen[1][1]) and not any(n.startswith("zoom-") for n in seen[0][1])


def test_no_finish_stops_after_max_turns_with_empty_answer(tmp_path):
    chat, _ = scripted([turn("draw", LINE)])
    meta = agent.solve(Exam(tmp_path), task(), "fake", tmp_path / "out", chat=chat, max_turns=3)
    assert meta["stopped"] == "turns" and meta["answered"] is False and meta["turns"] == 3
    assert (tmp_path / "out" / "answer.txt").read_text() == ""
    assert len(json.loads((tmp_path / "out" / "final.json").read_text())["elements"]) == 3


def test_bad_reply_is_logged_and_the_loop_goes_on(tmp_path):
    chat, seen = scripted(["no json", turn("done", ("finish", {"answer": "a"}))])
    meta = agent.solve(Exam(tmp_path), task(), "fake", tmp_path / "out", chat=chat)
    assert json.loads((tmp_path / "out" / "turn-01.json").read_text())["error"] == "no JSON turn found"
    assert meta["stopped"] == "finish" and "no JSON turn found" in seen[1][0]


def test_the_agent_never_gets_a_text_answer(tmp_path):
    chat, seen = scripted([turn("done", ("finish", {"answer": "a"}))])
    agent.solve(Exam(tmp_path), task() | {"text_answer": "SECRET"}, "fake", tmp_path / "out", chat=chat)
    assert all("SECRET" not in text for text, _ in seen) and "Draw the force diagram." in seen[0][0]


def test_safety_stop(tmp_path):
    times = iter([0, 0, agent.SAFETY_S + 1, agent.SAFETY_S + 1, agent.SAFETY_S + 1])
    chat, _ = scripted([turn("draw", LINE)])
    meta = agent.solve(Exam(tmp_path), task(), "fake", tmp_path / "out", chat=chat, clock=lambda: next(times))
    assert meta["stopped"] == "safety" and meta["turns"] == 1
