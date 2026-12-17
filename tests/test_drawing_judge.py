"""Open drawing judge, faithfulness check and judge controls. No test reads a real solution."""
import json

import pytest
from PIL import Image

from baseline import exams
from drawing import judge

GRADE = '{"score": 6, "garbage": false, "reason": "r"}'


def _exam(tmp_path):
    items, sol = tmp_path / "items", tmp_path / "solutions"
    items.mkdir()
    sol.mkdir()
    (items / "t1.txt").write_text("Draw the force diagram.")
    (sol / "s1.png").write_bytes(b"png")
    (sol / "solutions.json").write_text(json.dumps({"1": {"images": ["s1.png"], "text": "SOLUTION TEXT"}}))
    task = {"n": 1, "title": "Cable", "minutes": 10, "text": "t1.txt", "images": [], "worksheet_images": []}
    return exams.Exam("test_exam", items, sol), task


def _chat(replies, seen):
    def chat(text, images, max_tokens):
        seen.append((text, images, max_tokens))
        return {"text": replies.pop(0)}
    return chat


def test_grade_drawing_sends_the_drawing_then_the_solution_and_never_the_answer(tmp_path):
    exam, task = _exam(tmp_path)
    seen = []
    g = judge.grade_drawing(exam, task, [tmp_path / "final-0.png"], chat=_chat([GRADE], seen))
    text, images, _ = seen[0]
    assert g["score"] == 6
    assert [p.name for p in images] == ["final-0.png", "s1.png"]
    assert "SOLUTION TEXT" in text and "only the sub-questions" in text.lower()


def test_grade_text_counts_a_description_a_draughtsman_could_reproduce(tmp_path):
    exam, task = _exam(tmp_path)
    seen = []
    judge.grade_text(exam, task, "H = 300 kN, cable sags 3 m", chat=_chat([GRADE], seen))
    text, images, _ = seen[0]
    assert "H = 300 kN" in text and "draughtsman" in text and "only the sub-questions" in text.lower()
    assert [p.name for p in images] == ["s1.png"]


def test_a_reply_without_a_grade_is_retried_once_then_raises(tmp_path):
    exam, task = _exam(tmp_path)
    seen = []
    with pytest.raises(ValueError):
        judge.grade_text(exam, task, "x", chat=_chat(["no grade", "still none"], seen))
    assert [s[2] for s in seen] == [2000, 4000]


def test_faithfulness_never_sees_the_solution(tmp_path):
    seen = []
    reply = '{"faithful": false, "failures": ["wrong_position", "invented"]}'
    r = judge.check_faithful("Draw it.", "H = 300 kN", [tmp_path / "final-0.png"], chat=_chat([reply], seen))
    text, images, _ = seen[0]
    assert r == {"faithful": False, "failures": ["wrong_position", "other"]}
    assert [p.name for p in images] == ["final-0.png"] and "solution" not in text.lower()


def test_controls_build_blank_random_and_shifted_drawings():
    page = Image.new("RGB", (1000, 500), "white")
    spec = {"scale": "", "force_scale": "", "dropped": 0, "elements": [
        {"type": "line", "from": [10, 10], "to": [900, 20], "color": "red", "label": "", "page": 0, "style": "solid"},
        {"type": "point", "at": [100, 100], "color": "black", "label": "O", "page": 0}]}
    c = judge.controls(page, spec, seed=1)
    assert c["blank"]["elements"] == []
    assert len(c["random"]["elements"]) == 2
    assert c["shifted"]["elements"][0]["from"] == [210, 10] and c["shifted"]["elements"][0]["to"] == [1000, 20]
    assert c["shifted"]["elements"][1]["at"] == [300, 100]


def test_control_stop_rule():
    assert judge.controls_pass({"faithful": 8, "blank": 1, "random": 1.5, "shifted": 5})
    assert not judge.controls_pass({"faithful": 8, "blank": 2.5, "random": 1, "shifted": 5})
    assert not judge.controls_pass({"faithful": 8, "blank": 1, "random": 1, "shifted": 6.5})


def test_drawing_prompt_grades_geometry_before_labels():
    p = judge.DRAWING_PROMPT.lower()
    assert "pass through" in p and "where" in p
    assert "labels earn nothing on their own" in p
    assert "moved away from" in p


def test_shift_gap_uses_only_drawings_that_score_on_their_own():
    graded = [{"faithful": [8, 8, 8], "shifted": [2, 2, 2], "blank": [0], "random": [0]},
              {"faithful": [1, 1, 1], "shifted": [1, 1, 1], "blank": [0], "random": [0]}]
    means = judge.control_means(graded)
    assert means["faithful"] == 8 and means["shifted"] == 2 and means["blank"] == 0 and means["drawings"] == 1
