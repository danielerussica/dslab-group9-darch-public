"""Judge v2: solution sheet once per task, code facts, one reason-first check per sub-question, code score."""
import json

import pytest

from drawing import judge2

SHEET = {"subquestions": [
    {"id": "a", "asks": "force diagram of flow 1-5", "points": 6,
     "elements": [{"id": "a1", "what": "member 1"}, {"id": "a2", "what": "member 5"}]},
    {"id": "b", "asks": "force diagram of flow 1'-5'", "points": 4, "elements": [{"id": "b1", "what": "member 1'"}]}]}

SPEC = {"scale": "1 cm = 2 m", "force_scale": "1 cm = 200 kN", "dropped": 0, "elements": [
    {"type": "line", "from": [0, 0], "to": [100, 0], "color": "blue", "label": "1", "page": 0, "style": "solid"},
    {"type": "text", "at": [10, 10], "color": "black", "label": "1-5 is better", "page": 0}]}


class Exam:
    name = "e"

    def reference(self, task):
        return {"text": "solution text", "images": ["solution.png"]}


TASK = {"n": 11, "title": "Force flow in frames"}


def fake_chat(replies):
    calls = []

    def chat(text, images, max_tokens):
        calls.append(text)
        key = "sheet" if "Do NOT grade" in text else text.split("This part asks: ")[1].split("\n")[0]
        return {"text": replies[key] if isinstance(replies[key], str) else replies[key].pop(0)}
    return chat, calls


def checks(*pairs):
    return json.dumps({"checks": [{"element": e, "evidence": "seen", "verdict": v} for e, v in pairs]})


def test_facts_give_angle_length_and_value_at_the_stated_scale():
    lines = judge2.facts(SPEC, px_per_cm=50)
    assert "angle 0 deg" in lines[0] and "length 100 px" in lines[0] and "400 kN" in lines[0]
    up = judge2.facts({"force_scale": "", "elements": [
        {"type": "arrow", "from": [0, 100], "to": [0, 0], "color": "red"}]}, px_per_cm=50)
    assert "angle 90 deg" in up[0] and "kN" not in up[0]
    assert 'text' in lines[1] and "1-5 is better" in lines[1]


def test_score_weights_parts_by_points_and_counts_missing_checks_as_no(tmp_path):
    chat, calls = fake_chat({"sheet": json.dumps(SHEET),
                             "force diagram of flow 1-5": checks(("a1", "yes"), ("a2", "partly")),
                             "force diagram of flow 1'-5'": checks()})
    g = judge2.grade_drawing(Exam(), TASK, SPEC, ["d.png"], 50, tmp_path, chat=chat)
    assert g["score"] == round(10 * (6 * 0.75 + 4 * 0) / 10, 1)
    assert g["calls"] == 3 and len(g["parts"]) == 2
    # the sheet is saved and reused: a second grade makes only the two check calls
    judge2.grade_drawing(Exam(), TASK, SPEC, ["d.png"], 50, tmp_path, chat=chat)
    assert len(calls) == 5 and (tmp_path / "e-task-11.json").is_file()


def test_check_prompt_asks_for_evidence_before_the_verdict(tmp_path):
    chat, calls = fake_chat({"sheet": json.dumps(SHEET), "force diagram of flow 1-5": checks(("a1", "yes")),
                             "force diagram of flow 1'-5'": checks(("b1", "yes"))})
    judge2.grade_drawing(Exam(), TASK, SPEC, ["d.png"], 50, tmp_path, chat=chat)
    check = calls[1]
    assert check.index('"evidence"') < check.index('"verdict"')
    assert "angle 0 deg" in check and "member 5" in check


def test_a_drawing_with_only_words_scores_zero_without_a_call(tmp_path):
    chat, calls = fake_chat({})
    words = SPEC | {"elements": [SPEC["elements"][1]]}
    assert judge2.grade_drawing(Exam(), TASK, words, ["d.png"], 50, tmp_path, chat=chat)["score"] == 0
    assert calls == []


def test_parts_beyond_the_call_limit_are_merged():
    sheet = {"subquestions": [{"id": str(i), "asks": f"q{i}", "points": 1, "elements": [{"id": f"e{i}"}]}
                              for i in range(6)]}
    parts = judge2.parts(sheet)
    assert len(parts) == judge2.MAX_PARTS
    assert [e["id"] for e in parts[-1]["elements"]] == ["e3", "e4", "e5"] and parts[-1]["points"] == 3


def test_a_check_reply_without_json_is_retried_then_fails(tmp_path):
    chat, calls = fake_chat({"sheet": json.dumps(SHEET), "force diagram of flow 1-5": ["no json", "still none"],
                             "force diagram of flow 1'-5'": checks()})
    with pytest.raises(ValueError):
        judge2.grade_drawing(Exam(), TASK, SPEC, ["d.png"], 50, tmp_path, chat=chat)


def test_mirrored_and_half_controls_stay_in_place_but_change_the_geometry():
    from drawing import judge2_eval
    spec = {"elements": [{"type": "line", "from": [100, 100], "to": [300, 200]}]}
    m = judge2_eval.mirrored(spec)["elements"][0]
    assert m["from"] == [300, 100] and m["to"] == [100, 200]
    h = judge2_eval.half(spec)["elements"][0]
    assert h["from"] == [150, 125] and h["to"] == [250, 175]
    assert spec["elements"][0]["from"] == [100, 100]  # the input is not changed
