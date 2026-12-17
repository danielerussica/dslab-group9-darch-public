"""Rollout viewer: one step per turn, controls, escaping, failure marks, index links."""
import json
from pathlib import Path

from PIL import Image

from drawing import viewer


def rollout(folder, thoughts=("draw a line", "finish"), results=None):
    Image.new("RGB", (40, 30), "white").save(folder / "frame-00-0.png")
    for n, thought in enumerate(thoughts, 1):
        Image.new("RGB", (40, 30), "white").save(folder / f"frame-{n:02d}-0.png")
        res = (results or {}).get(n, [{"tool": "draw", "ok": True, "result": {"ids": ["e1"]}, "error": None}])
        (folder / f"turn-{n:02d}.json").write_text(json.dumps(
            {"turn": n, "reply": "", "thought": thought, "calls": [{"tool": r["tool"], "args": {}} for r in res],
             "results": res, "error": None, "images_sent": []}))
    (folder / "meta.json").write_text(json.dumps({"exam": "e", "task": 1, "drawer": "d", "turns": len(thoughts),
                                                  "stopped": "finish"}))
    return folder


def test_viewer_has_one_step_per_turn_and_controls(tmp_path):
    html = viewer.rollout_html(rollout(tmp_path))
    assert "frame-01-0.png" in html and "frame-02-0.png" in html and "frame-00-0.png" in html
    assert html.count('class="step"') == 3  # the blank start and two turns
    assert "play" in html.lower() and 'type="range"' in html


def test_model_text_is_escaped(tmp_path):
    html = viewer.rollout_html(rollout(tmp_path, thoughts=("<script>alert(1)</script>",)))
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_failed_call_is_marked(tmp_path):
    bad = {1: [{"tool": "measure", "ok": False, "result": None, "error": "ValueError: a point"}]}
    html = viewer.rollout_html(rollout(tmp_path, thoughts=("measure",), results=bad))
    assert 'class="call fail"' in html and "ValueError: a point" in html


def test_scores_on_the_last_step_and_write(tmp_path):
    rollout(tmp_path)
    path = viewer.write_rollout(tmp_path, scores={"geometry": 4.2, "answer": 7})
    html = path.read_text()
    assert path.name == "viewer.html" and "4.2" in html and "7" in html


def test_index_links_every_rollout():
    rows = [{"exam": "e", "task": t, "drawer": d, "run": 1, "geometry": 3.5, "answer": 6, "href": f"{d}/{t}/viewer.html"}
            for t, d in ((1, "a"), (1, "b"), (2, "a"))]
    html = viewer.index_html(rows)
    assert html.count("<a ") == 3 and "a/2/viewer.html" in html and "3.5" in html


# --- step-by-step replay: every tool call and every drawn element is a step -----------------------------

def real_rollout(tmp_path, replies):
    """A genuine rollout folder made by the agent loop with a scripted model."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_agent_loop import Exam, scripted, task
    from drawing import agent
    chat, _ = scripted(replies)
    out = tmp_path / "out"
    agent.solve(Exam(tmp_path), task(), "fake", out, chat=chat)
    return out


def turn(thought, *calls):
    return json.dumps({"thought": thought, "calls": [{"tool": t, "args": a} for t, a in calls]})


THREE = ("draw", {"elements": [{"type": "line", "from": [10, 10], "to": [300, 300], "color": "blue"},
                               {"type": "arrow", "from": [400, 400], "to": [500, 400], "color": "green"},
                               {"type": "text", "at": [600, 600], "text": "S1 = 30 kN"}]})


def test_each_element_is_its_own_step(tmp_path):
    out = real_rollout(tmp_path, [turn("draw three", THREE),
                                  turn("tidy", ("erase", {"ids": ["e2"]}), ("finish", {"answer": "a"}))])
    r = viewer.replay_steps(out)
    assert r["mode"] == "animated"
    assert [s["kind"] for s in r["steps"]] == ["start", "element", "element", "element", "call", "call"]
    assert r["steps"][3]["ids"] == ["e1", "e2", "e3"] and r["steps"][3]["new"] == ["e3"]
    assert r["steps"][4]["ids"] == ["e1", "e3"]


def test_a_replay_that_does_not_match_the_log_falls_back(tmp_path):
    out = real_rollout(tmp_path, [turn("draw three", THREE), turn("done", ("finish", {"answer": "a"}))])
    final = json.loads((out / "final.json").read_text())
    (out / "final.json").write_text(json.dumps(final | {"elements": final["elements"][:1]}))
    assert viewer.replay_steps(out)["mode"] == "turns"


def test_animated_viewer_embeds_steps_safely(tmp_path):
    out = real_rollout(tmp_path, [turn("</script><b>x", THREE), turn("done", ("finish", {"answer": "a"}))])
    html = viewer.rollout_html(out)
    assert "</script><b>x" not in html and "<canvas" in html
    assert html.count('class="step"') == len(viewer.replay_steps(out)["steps"])


def test_failed_call_in_a_replay_is_marked(tmp_path):
    out = real_rollout(tmp_path, [turn("oops", ("fly", {})), turn("done", ("finish", {"answer": "a"}))])
    html = viewer.rollout_html(out)
    assert 'class="call fail' in html and "unknown tool" in html


def test_an_erased_element_stays_available_for_earlier_steps(tmp_path):
    out = real_rollout(tmp_path, [turn("draw three", THREE),
                                  turn("tidy", ("erase", {"ids": ["e2"]}), ("finish", {"answer": "a"}))])
    r = viewer.replay_steps(out)
    assert "e2" in r["elements"]
    assert "drawing e2" in viewer.rollout_html(out)


def test_a_rounding_difference_still_replays(tmp_path):
    out = real_rollout(tmp_path, [turn("draw three", THREE), turn("done", ("finish", {"answer": "a"}))])
    final = json.loads((out / "final.json").read_text())
    final["elements"][1]["to"][0] += 0.1  # e.g. an older log written with a slightly different px_per_cm
    (out / "final.json").write_text(json.dumps(final))
    assert viewer.replay_steps(out)["mode"] == "animated"
    final["elements"][1]["to"][0] += 5
    (out / "final.json").write_text(json.dumps(final))
    assert viewer.replay_steps(out)["mode"] == "turns"


def test_a_failed_draw_call_draws_nothing_in_the_replay(tmp_path):
    bad = ("draw", {"elements": [{"type": "line", "from": [0, 0], "to": [9, 9]}], "colour": "red"})  # not an argument
    out = real_rollout(tmp_path, [turn("bad draw", bad), turn("done", ("finish", {"answer": "a"}))])
    r = viewer.replay_steps(out)
    assert r["mode"] == "animated" and [s["kind"] for s in r["steps"]] == ["start", "call", "call"]


def test_a_page_given_to_the_draw_call_replays(tmp_path):
    two = ("draw", {"elements": [{"type": "line", "from": [0, 0], "to": [9, 9]}], "page": 0})
    out = real_rollout(tmp_path, [turn("draw", two), turn("done", ("finish", {"answer": "a"}))])
    assert viewer.replay_steps(out)["mode"] == "animated"


# --- the left side shows what the agent sees: the camera zooms in on a zoom call, a viewed page replaces the canvas

def test_a_zoom_step_carries_its_box_for_the_left_side(tmp_path):
    out = real_rollout(tmp_path, [turn("draw three", THREE),
                                  turn("look", ("zoom", {"box": [-50, 100, 400, 300], "page": 0})),
                                  turn("done", ("finish", {"answer": "a"}))])
    r = viewer.replay_steps(out)
    zooms = [s["zoom"] for s in r["steps"] if s.get("zoom")]
    assert zooms == [{"page": 0, "box": [0, 100, 400, 300]}]  # clamped to the page, as the agent's crop is
    assert [s.get("zoom") for s in r["steps"]].index(zooms[0]) == 4  # start, three elements, then the zoom


def test_zoom_and_page_views_go_to_the_left_not_the_right(tmp_path):
    out = real_rollout(tmp_path, [turn("look", ("zoom", {"box": [0, 0, 200, 200], "page": 0})),
                                  turn("again", ("view_page", {"index": 0})),
                                  turn("done", ("finish", {"answer": "a"}))])
    html = viewer.rollout_html(out)
    assert 'class="zoom"' not in html
    data = json.loads(html.split('id="data">')[1].split("</script>")[0])
    assert [s.get("zoom") for s in data["steps"]][1] == {"page": 0, "box": [0, 0, 200, 200]}
    assert [s.get("image") for s in data["steps"]][2] == "ref-0.png"
    assert 'id="view"' in html  # the reference page is shown in place of the canvas
