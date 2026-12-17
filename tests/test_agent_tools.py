"""Agent tools: the board, drawing, erasing, the force scale, construction tools and turn dispatch."""
import pytest
from PIL import Image

from drawing import agent_tools as at, canvas


def board():
    return at.Board(pages=[Image.new("RGB", (1600, 1131), "white")], px_per_cm=38.1, elements={})


REF = {"from": [100, 100], "to": [100, 250], "value_kn": 400}  # 150 px = 400 kN


# --- Task 1: board, draw, erase, force scale ---------------------------------------------------------

def test_draw_gives_ids_and_drops_bad_elements():
    b = board()
    r = at.draw(b, [{"type": "line", "from": [0, 0], "to": [100, 0]}, {"type": "blob"}])
    assert r["ids"] == ["e1"] and r["dropped"] == 1


def test_force_needs_a_scale():
    b = board()
    force = {"type": "force", "from": [300, 300], "angle_deg": 90, "value_kn": 200}
    r = at.draw(b, [force])
    assert r["ids"] == [] and "force needs set_force_scale first" in r["notes"]
    s = at.set_force_scale(b, force_ref=REF)
    assert s["px_per_kn"] == 0.375 and s["source"] == "force_ref"
    r = at.draw(b, [force])
    assert b.elements[r["ids"][0]]["to"] == [300, 225]


def test_written_scale_when_no_reference():
    s = at.set_force_scale(board(), force_scale="1 cm = 200 kN")
    assert s["px_per_kn"] == pytest.approx(38.1 / 200) and s["source"] == "force_scale"


def test_erase_reports_unknown_ids():
    b = board()
    at.draw(b, [{"type": "line", "from": [0, 0], "to": [100, 0]}])
    assert at.erase(b, ["e1", "e9"]) == {"erased": ["e1"], "unknown": ["e9"]}
    assert b.elements == {}


def test_spec_renders_and_grey_is_a_colour():
    b = board()
    r = at.draw(b, [{"type": "line", "from": [0, 0], "to": [100, 0], "color": "grey", "style": "dashed"}])
    assert b.elements[r["ids"][0]]["color"] == "grey"
    assert canvas.render(b.pages[0], b.spec()).size == (1600, 1131)
    assert b.spec()["elements"] == list(b.elements.values())


def test_point_off_page_is_clamped():
    b = board()
    r = at.draw(b, [{"type": "line", "from": [0, 0], "to": [5000, -20]}])
    assert b.elements[r["ids"][0]]["to"] == [1600, 0]


# --- Task 2: construction tools --------------------------------------------------------------------

def test_measure_length_angle_and_kn():
    b = board()
    at.set_force_scale(b, force_ref=REF)
    m = at.measure(b, [0, 100], [0, 25])
    assert m["px"] == 75 and m["kn"] == 200 and m["angle_deg"] == 90 and m["cm"] == pytest.approx(75 / 38.1, abs=0.01)
    assert at.measure(board(), [0, 100], [0, 25])["kn"] is None
    zero = at.measure(b, [5, 5], [5, 5])
    assert zero["px"] == 0 and zero["angle_deg"] is None


def test_parallel_through_a_point():
    b = board()
    p = at.parallel(b, through=[200, 200], to=[[0, 0], [100, 100]], length=100)
    ends = sorted([p["from"], p["to"]])
    assert ends[0] == pytest.approx([164.6, 164.6], abs=0.1) and ends[1] == pytest.approx([235.4, 235.4], abs=0.1)
    full = at.parallel(b, through=[200, 300], angle_deg=0)
    assert sorted([full["from"][0], full["to"][0]]) == [0, 1600] and full["from"][1] == pytest.approx(300)
    assert b.elements == {}
    drawn = at.parallel(b, through=[200, 300], angle_deg=0, draw=True)
    el = b.elements[drawn["id"]]
    assert el["color"] == "grey" and el["style"] == "dashed"
    with pytest.raises(ValueError):
        at.parallel(b, through=[1, 1])


def test_intersect_and_parallel_lines():
    b = board()
    assert at.intersect(b, [[0, 0], [10, 0]], [[5, -5], [5, 5]]) == {"point": [5.0, 0.0]}
    assert at.intersect(b, [[0, 0], [10, 0]], [[0, 5], [10, 5]]) == {"parallel": True}


def test_polygon_close_gives_the_closing_force():
    b = board()
    at.set_force_scale(b, force_ref=REF)
    c = at.polygon_close(b, [[0, 0], [150, 0], [150, 150]])
    assert c["from"] == [150, 150] and c["to"] == [0, 0]
    assert c["kn"] == pytest.approx(565.7, abs=0.5) and c["angle_deg"] == pytest.approx(135)
    with pytest.raises(ValueError, match="need at least 2 points"):
        at.polygon_close(b, [[0, 0]])


# --- Task 3: turn parsing and dispatch -------------------------------------------------------------

def test_parse_turn_takes_the_last_turn_object():
    reply = ('I will draw.\n```json\n{"thought": "draw a line", "calls": [{"tool": "draw", "args": '
             '{"elements": []}}, {"tool": "finish", "args": {"answer": "x"}}]}\n```')
    thought, calls, error = at.parse_turn(reply)
    assert thought == "draw a line" and [c["tool"] for c in calls] == ["draw", "finish"] and error is None
    assert at.parse_turn("no json here") == ("", [], "no JSON turn found")


def test_unknown_tool_and_bad_args_are_errors():
    b = board()
    r = at.run_tool(b, {"tool": "fly", "args": {}})
    assert r["ok"] is False and "fly" in r["error"]
    r = at.run_tool(b, {"tool": "measure", "args": {"a": "x", "b": [0, 0]}})
    assert r["ok"] is False and r["error"]
    r = at.run_tool(b, {"tool": "measure", "args": {"a": [0, 0]}})
    assert r["ok"] is False


def test_zoom_and_view_page_ask_for_images():
    b = board()
    assert at.run_tool(b, {"tool": "zoom", "args": {"box": [0, 0, 100, 100], "page": 0}})["image"] == \
        {"kind": "zoom", "page": 0, "box": [0, 0, 100, 100]}
    assert at.run_tool(b, {"tool": "view_page", "args": {"index": 1}})["image"] == {"kind": "page", "index": 1}


def test_call_limit():
    calls = [{"tool": "measure", "args": {"a": [0, 0], "b": [1, 1]}}] * 8
    results = at.run_turn(board(), calls)
    assert [r["error"] for r in results[-2:]] == ["over the 6-call limit"] * 2 and all(r["ok"] for r in results[:6])


def test_finish_runs_last():
    b = board()
    results = at.run_turn(b, [{"tool": "finish", "args": {"answer": "done"}},
                              {"tool": "draw", "args": {"elements": [{"type": "line", "from": [0, 0], "to": [9, 9]}]}}])
    assert [r["tool"] for r in results] == ["draw", "finish"]
    assert results[1]["result"] == {"answer": "done"} and b.elements


def test_draw_accepts_a_page_for_all_its_elements():
    b = at.Board(pages=[Image.new("RGB", (1600, 1131), "white")] * 2, px_per_cm=38.1)
    r = at.draw(b, [{"type": "line", "from": [0, 0], "to": [9, 9]},
                    {"type": "line", "from": [0, 0], "to": [9, 9], "page": 0}], page=1)
    assert [b.elements[i]["page"] for i in r["ids"]] == [1, 0]
