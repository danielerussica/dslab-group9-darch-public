"""Drawing harness v0-v3: calls, budget, zoom, look-backs, failures."""
import json

from PIL import Image

from baseline import exams
from drawing import harness

DRAWING = '```json\n{"elements": [{"type": "line", "from": [10, 10], "to": [200, 200]}]}\n```'
EMPTY = "I cannot see the figure."


def _exam(tmp_path):
    items = tmp_path / "items"
    items.mkdir()
    Image.new("RGB", (2481, 1754), "white").save(items / "p1.png")
    (items / "t1.txt").write_text("Draw the force diagram.")
    task = {"n": 1, "title": "Cable", "minutes": 10, "text": "t1.txt", "images": ["p1.png"], "worksheet_images": []}
    (items / "exam.json").write_text(json.dumps({"tasks": [task]}))
    return exams.Exam("test_exam", items, tmp_path / "solutions"), task


def _chat(replies, seen):
    def chat(text, images):
        seen.append((text, images))
        return {"text": replies.pop(0) if replies else DRAWING, "finish_reason": "stop",
                "tokens_in": 1, "tokens_out": 1, "duration_s": 0}
    return chat


def _run(tmp_path, version, replies, clock=None):
    exam, task = _exam(tmp_path)
    seen = []
    meta = harness.draw(exam, task, "H = 300 kN", "qwen3.8fp8", version, tmp_path / "out",
                        chat=_chat(replies, seen), clock=clock or (lambda: 0.0))
    return meta, seen


def test_v0_draws_then_looks_back_once(tmp_path):
    meta, seen = _run(tmp_path, "v0", [DRAWING, DRAWING])
    assert meta["calls"] == 2 and meta["stopped"] == "done" and meta["elements"] == 1
    assert (tmp_path / "out" / "final-0.png").is_file()


def test_v3_stops_at_the_call_cap(tmp_path):
    meta, _ = _run(tmp_path, "v3", [DRAWING] * 20)
    assert meta["calls"] == harness.MAX_CALLS == 8 and meta["stopped"] == "calls"


def test_v3_stops_when_the_drawer_is_done(tmp_path):
    meta, _ = _run(tmp_path, "v3", [DRAWING, DRAWING, '{"done": true}'])
    assert meta["calls"] == 3 and meta["stopped"] == "done" and meta["elements"] == 1


def test_time_cap_keeps_the_last_valid_drawing(tmp_path):
    times = iter([0, 10, 1000, 1000, 1000])
    meta, _ = _run(tmp_path, "v3", [DRAWING] * 5, clock=lambda: next(times))
    assert meta["stopped"] == "time" and meta["elements"] == 1


def test_two_replies_without_json_fail_with_an_empty_drawing(tmp_path):
    meta, _ = _run(tmp_path, "v0", [EMPTY, EMPTY])
    assert meta["failure"] == "no_json" and meta["elements"] == 0
    assert json.loads((tmp_path / "out" / "final.json").read_text())["elements"] == []


def test_look_back_without_elements_keeps_the_previous_drawing(tmp_path):
    meta, _ = _run(tmp_path, "v0", [DRAWING, EMPTY])
    assert meta["elements"] == 1 and meta["failure"] is None


def test_v2_zoom_sends_an_enlarged_crop(tmp_path):
    meta, seen = _run(tmp_path, "v2", ['{"zoom": [100, 100, 300, 200], "page": 0}', DRAWING, DRAWING])
    crop = Image.open(seen[1][1][-1])
    assert crop.size == (400, 200) and meta["calls"] == 3


def test_v0_ignores_a_zoom_request(tmp_path):
    meta, seen = _run(tmp_path, "v0", ['{"zoom": [100, 100, 300, 200]}', DRAWING, DRAWING])
    assert meta["failure"] is None and meta["calls"] == 3
    assert all(len(images) == 1 for _, images in seen)


def test_prompt_has_the_answer_and_no_solution(tmp_path):
    _, seen = _run(tmp_path, "v1", [DRAWING, DRAWING])
    first = seen[0][0]
    assert "H = 300 kN" in first and "Draw the force diagram." in first and "force_scale" in first
    assert not any(w in t.lower() for t, _ in seen for w in ("solution", "lösung"))
