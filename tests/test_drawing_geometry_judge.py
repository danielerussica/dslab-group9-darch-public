"""Geometry judge: solution strokes = solution page minus the blank page; score = overlap with the student's lines."""
import numpy as np
from PIL import Image, ImageDraw

from drawing import geometry_judge as gj


def page(lines, size=(800, 600)):
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    for (a, b) in lines:
        d.line([a, b], fill="black", width=2)
    return im


PRINTED = [((200, 100), (700, 100))]
SOLUTION = [((200, 300), (700, 500))]


def test_solution_strokes_keep_what_the_solution_adds_and_drop_printed_lines_and_letters():
    blank = page(PRINTED)
    sol = page(PRINTED + SOLUTION)
    ImageDraw.Draw(sol).text((400, 200), "F", fill="black")  # a label: too small to be a stroke
    mask = gj.solution_strokes(blank, sol)
    assert mask[400, 450] or mask[399, 450] or mask[401, 450]  # on the solution line (y = 300 + 0.4*(x-200))
    assert not mask[95:106, 250:650].any()  # the printed line is gone
    assert not mask[195:215, 395:410].any()  # the letter is gone


def test_score_is_10_for_the_same_lines_0_for_none_and_lower_for_part():
    sol = np.zeros((600, 800), bool)
    sol[300, 100:700] = True
    assert gj.score(sol, sol.copy())["score"] == 10
    assert gj.score(sol, np.zeros_like(sol))["score"] == 0
    half = np.zeros_like(sol)
    half[300, 100:400] = True
    s = gj.score(sol, half)
    assert 5 < s["score"] < 8 and s["precision"] == 1.0


def test_lines_far_from_the_solution_score_low():
    sol = np.zeros((600, 800), bool)
    sol[300, 100:700] = True
    far = np.zeros_like(sol)
    far[500, 100:700] = True
    assert gj.score(sol, far)["score"] == 0


def test_student_strokes_ignore_words():
    spec = {"elements": [{"type": "line", "from": [100, 100], "to": [300, 100], "color": "red", "label": "S1 = 30 kN"},
                         {"type": "text", "at": [400, 400], "color": "black", "label": "1-5 is better"}]}
    mask = gj.student_strokes(spec, (800, 600), 0)
    assert mask[98:103, 150].any() and not mask[380:420, 380:500].any()


def _poly(size=(800, 600)):
    m = np.zeros(size[::-1], bool)
    m[200, 200:500] = True
    m[200:400, 500] = True
    m[np.arange(200, 400), np.arange(200, 400)] = True
    return m


def test_free_mode_finds_a_correct_drawing_at_another_size_and_place():
    sol = _poly()
    small = np.zeros_like(sol)
    small[400, 500:650] = True
    small[400:500, 650] = True
    small[np.arange(400, 500), np.arange(500, 600)] = True
    assert gj.score(sol, small)["score"] < 2  # fixed comparison: wrong place and size
    fitted = gj.score_layers([{"other": sol}], [{"other": small}], mode="free")
    assert fitted["score"] > 8 and 0.4 < fitted["scale"] < 0.6


def test_free_mode_still_rejects_a_different_shape():
    sol = _poly()
    other = np.zeros_like(sol)
    other[100:500, 300] = True  # one long vertical line
    assert gj.score_layers([{"other": sol}], [{"other": other}], mode="free")["score"] < 5


def test_colour_mode_needs_the_same_colour():
    red = np.zeros((600, 800), bool)
    red[300, 100:700] = True
    blue = np.zeros_like(red)
    blue[100:500, 400] = True
    sol = {"red": red, "blue": blue}
    assert gj.score_layers([sol], [{"red": red, "blue": blue}], mode="colour")["score"] == 10
    swapped = gj.score_layers([sol], [{"red": blue, "blue": red}], mode="colour")["score"]
    assert swapped < 2


def test_mode_from_the_task_text():
    assert gj.mode_of_text("Kräfteplan 1cm ≙ 200 kN") == "fixed"
    assert gj.mode_of_text("Zeichnen Sie qualitativ den Kräfteverlauf") == "colour"
    assert gj.mode_of_text("Lageplan 1:100, determine the support reactions") == "free"


def test_a_pixel_in_two_colour_layers_counts_once():
    line = np.zeros((600, 800), bool)
    line[300, 100:700] = True
    s = gj.score_layers([{"red": line}], [{"red": line, "other": line}], mode="colour")
    assert s["score"] == 10 and s["precision"] == 1.0


def test_the_edge_of_a_red_solution_line_is_red_not_any_colour():
    blank = Image.new("RGB", (800, 600), "white")
    sol = blank.copy()
    d = ImageDraw.Draw(sol)
    d.line([(100, 300), (700, 300)], fill=(150, 120, 120), width=6)  # a mixed-shade edge band
    d.line([(100, 300), (700, 300)], fill=(220, 20, 20), width=2)    # the red core
    layers = gj.solution_layers(blank, sol)
    assert layers["red"].sum() > 0 and layers["other"].sum() == 0
