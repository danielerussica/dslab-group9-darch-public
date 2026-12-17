"""Drawing pilot: the model's JSON drawing spec is parsed, checked and rendered onto the task page."""
from PIL import Image

from drawing import canvas


def test_parse_spec_takes_the_last_json_block():
    reply = ('notes\n```json\n{"elements": [{"type": "point", "at": [1, 2]}]}\n```\nmore\n'
             '```json\n{"scale": "1 cm = 10 kN", "elements": [{"type": "line", "from": [0, 0], "to": [10, 10]}]}\n```')
    spec = canvas.parse_spec(reply, size=(100, 100))
    assert spec["scale"] == "1 cm = 10 kN"
    assert [e["type"] for e in spec["elements"]] == ["line"]


def test_parse_spec_falls_back_to_a_bare_object():
    reply = 'Here it is: {"elements": [{"type": "arrow", "from": [5, 5], "to": [50, 5], "color": "red"}]} done'
    spec = canvas.parse_spec(reply, size=(100, 100))
    assert spec["elements"][0]["color"] == "red"


def test_parse_spec_without_json_returns_no_elements():
    spec = canvas.parse_spec("I cannot draw this.", size=(100, 100))
    assert spec["elements"] == [] and spec["dropped"] == 0


def test_parse_spec_drops_bad_elements_and_clamps_points():
    reply = ('```json\n{"elements": ['
             '{"type": "line", "from": [-5, 10], "to": [120, 50]},'
             '{"type": "line", "from": ["a", 1], "to": [2, 2]},'
             '{"type": "spiral", "at": [1, 1]},'
             '{"type": "polyline", "points": [[1, 1]]},'
             '{"type": "text", "at": [10, 10], "text": "S1 = 40 kN"}]}\n```')
    spec = canvas.parse_spec(reply, size=(100, 80))
    assert [e["type"] for e in spec["elements"]] == ["line", "text"]
    assert spec["elements"][0]["from"] == [0, 10] and spec["elements"][0]["to"] == [100, 50]
    assert spec["dropped"] == 3


def test_unknown_color_becomes_black():
    reply = '{"elements": [{"type": "point", "at": [3, 3], "color": "purple"}]}'
    assert canvas.parse_spec(reply, size=(10, 10))["elements"][0]["color"] == "black"


def test_add_grid_keeps_the_size_and_marks_the_page():
    page = Image.new("RGB", (400, 300), "white")
    gridded = canvas.add_grid(page, step=100)
    assert gridded.size == (400, 300)
    assert gridded.getpixel((100, 150)) != (255, 255, 255)  # a grid line
    assert page.getpixel((100, 150)) == (255, 255, 255)  # the input is not changed


def test_render_draws_each_element_in_its_color():
    page = Image.new("RGB", (200, 200), "white")
    spec = {"elements": [{"type": "line", "from": [10, 100], "to": [190, 100], "color": "red", "label": ""},
                         {"type": "arrow", "from": [100, 10], "to": [100, 190], "color": "blue", "label": "N"}]}
    out = canvas.render(page, spec)
    r, g, b = out.getpixel((50, 100))
    assert r > 150 and g < 100 and b < 100
    r, g, b = out.getpixel((100, 50))
    assert b > 150 and r < 100
    assert page.getpixel((50, 100)) == (255, 255, 255)


def test_fit_scales_the_page_to_the_long_side():
    page = Image.new("RGB", (2481, 1754), "white")
    small = canvas.fit(page, long_side=1600)
    assert small.size == (1600, 1131)


def test_parse_spec_accepts_a_bare_list_of_elements():
    reply = '```json\n[{"type": "line", "from": [0, 0], "to": [10, 10]}, {"type": "point", "at": [5, 5]}]\n```'
    spec = canvas.parse_spec(reply, size=(100, 100))
    assert [e["type"] for e in spec["elements"]] == ["line", "point"]


def test_parse_spec_salvages_valid_elements_from_broken_json():
    reply = ('```json\n{"scale": "1 cm = 10 kN", "elements": [\n'
             '  {"type": "point", "at": [10, 10], "label": "A"},\n'
             '  {"type": "point", "at": [20, 20], "label": "S},\n'
             '  {"type": "line", "from": [0, 0], "to": [50, 50], "color": "red"}\n]}\n```')
    spec = canvas.parse_spec(reply, size=(100, 100))
    assert [e["type"] for e in spec["elements"]] == ["point", "line"]


# --- drawing-only test: dashed lines, page indices, force arrows to scale ---------------------------

def test_line_keeps_dashed_style_and_defaults_to_solid():
    spec = canvas.parse_spec('{"elements": [{"type": "line", "from": [0,0], "to": [9,9], "style": "dashed"},'
                             '{"type": "line", "from": [0,0], "to": [9,9], "style": "wavy"}]}', size=(10, 10))
    assert [e["style"] for e in spec["elements"]] == ["dashed", "solid"]


def test_render_dashed_line_leaves_gaps():
    page = Image.new("RGB", (200, 20), "white")
    spec = canvas.parse_spec('{"elements": [{"type": "line", "from": [0,10], "to": [200,10], "style": "dashed"}]}',
                             (200, 20))
    row = [canvas.render(page, spec).getpixel((x, 10)) for x in range(200)]
    assert (255, 255, 255) in row and canvas.COLORS["black"] in row


def test_text_longer_than_80_characters_is_cut():
    spec = canvas.parse_spec('{"elements": [{"type": "text", "at": [1,1], "text": "' + "x" * 200 + '"}]}', (10, 10))
    assert len(spec["elements"][0]["label"]) == 80


def test_px_per_cm_of_an_a3_page_fitted_to_1600():
    assert round(canvas.px_per_cm(2481, 1600), 1) == 38.1


def test_kn_per_cm_reads_the_page_scale():
    assert canvas.kn_per_cm("1cm = 200 kN") == 200 and canvas.kn_per_cm("1 cm ≙ 10 kN") == 10
    assert canvas.kn_per_cm("no scale") is None


def test_force_arrow_is_drawn_to_scale():
    reply = ('{"force_scale": "1 cm = 200 kN", "elements": [{"type": "force", "from": [100, 100], '
             '"angle_deg": 0, "value_kn": 400, "label": "H"}]}')
    spec = canvas.parse_spec(reply, size=(1600, 1131), px_per_cm=38.1)
    arrow = spec["elements"][0]
    assert arrow["type"] == "arrow" and abs(arrow["to"][0] - (100 + 2 * 38.1)) < 0.5


def test_force_parallel_to_two_points_and_reversed():
    reply = ('{"force_scale": "1 cm = 100 kN", "elements": [{"type": "force", "from": [500, 500], '
             '"parallel_to": [[0, 0], [0, 10]], "sense": -1, "value_kn": 100}]}')
    arrow = canvas.parse_spec(reply, size=(1600, 1131), px_per_cm=40)["elements"][0]
    assert arrow["to"] == [500, 460]


def test_force_without_a_scale_is_dropped():
    spec = canvas.parse_spec('{"elements": [{"type": "force", "from": [1,1], "angle_deg": 0, "value_kn": 5}]}',
                             size=(10, 10), px_per_cm=40)
    assert spec["elements"] == [] and spec["dropped"] == 1


def test_element_with_page_index_out_of_range_is_dropped():
    reply = '{"elements": [{"type": "point", "at": [1,1], "page": 2}, {"type": "point", "at": [1,1], "page": 1}]}'
    spec = canvas.parse_spec(reply, size=(10, 10), pages=2)
    assert [e["page"] for e in spec["elements"]] == [1]


def test_render_draws_only_the_elements_of_its_page():
    page = Image.new("RGB", (20, 20), "white")
    spec = canvas.parse_spec('{"elements": [{"type": "point", "at": [10,10], "page": 1}]}', (20, 20), pages=2)
    assert canvas.render(page, spec, page_index=0).getpixel((10, 10)) == (255, 255, 255)
    assert canvas.render(page, spec, page_index=1).getpixel((10, 10)) != (255, 255, 255)


def test_a_printed_reference_force_sets_the_force_scale():
    # the printed F = 400 kN is 150 px long, although the label says 1 cm = 200 kN (2 cm = 76 px)
    reply = ('{"force_scale": "1 cm = 200 kN", "force_ref": {"from": [100, 100], "to": [100, 250], "value_kn": 400}, '
             '"elements": [{"type": "force", "from": [300, 300], "angle_deg": 90, "value_kn": 200}]}')
    spec = canvas.parse_spec(reply, size=(1600, 1131), px_per_cm=38.1)
    assert spec["elements"][0]["to"] == [300, 225]
    assert spec["force_ref"] == {"from": [100, 100], "to": [100, 250], "value_kn": 400}


def test_a_broken_reference_falls_back_to_the_written_scale():
    reply = ('{"force_scale": "1 cm = 200 kN", "force_ref": {"from": [100, 100], "to": [100, 101], "value_kn": 400}, '
             '"elements": [{"type": "force", "from": [100, 100], "angle_deg": 0, "value_kn": 400}]}')
    spec = canvas.parse_spec(reply, size=(1600, 1131), px_per_cm=38.1)
    assert abs(spec["elements"][0]["to"][0] - (100 + 2 * 38.1)) < 0.5 and spec["force_ref"] is None
