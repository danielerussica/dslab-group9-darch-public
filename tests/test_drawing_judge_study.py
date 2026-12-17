"""The judge study's drawing variants: words removed, or only words kept."""
from drawing import judge_study

SPEC = {"scale": "", "force_scale": "", "dropped": 0, "elements": [
    {"type": "line", "from": [0, 0], "to": [10, 10], "color": "red", "label": "S1 = 30 kN", "page": 0},
    {"type": "text", "at": [5, 5], "color": "black", "label": "1-5 is better", "page": 0}]}


def test_lines_only_drops_text_and_labels():
    els = judge_study.lines_only(SPEC)["elements"]
    assert [e["type"] for e in els] == ["line"] and els[0]["label"] == ""
    assert SPEC["elements"][0]["label"] == "S1 = 30 kN"  # the input is not changed


def test_text_only_keeps_only_text():
    assert [e["type"] for e in judge_study.text_only(SPEC)["elements"]] == ["text"]
