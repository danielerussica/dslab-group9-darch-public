import ast
import json
from pathlib import Path

import fitz
import pytest

from baseline import exams

REPO = Path(__file__).resolve().parent.parent


def make_pdf(path: Path, pages: list[str]) -> None:
    doc = fitz.open()
    for words in pages:
        page = doc.new_page()
        page.insert_text((72, 72), words)
    doc.save(path)


def make_folder(tmp_path: Path, worksheet: bool = True, formulae: bool = True) -> Path:
    folder = tmp_path / "exam"
    folder.mkdir()
    make_pdf(folder / "e_task.pdf", ["cover", "intro", "Task one: part a", "part b", "Task two"])
    make_pdf(folder / "e_solution.pdf", ["solution one", "solution two"])
    if formulae:
        make_pdf(folder / "e_formulae.pdf", ["F = m a", "sigma = N / A"])
    if worksheet:
        make_pdf(folder / "e_worksheet.pdf", ["sheet one", "sheet two"])
    return folder


def entry(**changes) -> dict:
    e = {"folder": "exam", "heldout": False, "context_pages": [2], "tasks": [
        {"n": 1, "title": "Arch", "minutes": 30, "pages": [3, 4], "solution_pages": [1], "worksheet_pages": [1, 2]},
        {"n": 2, "title": "Beam", "minutes": 10, "pages": [5], "solution_pages": [2], "worksheet_pages": []}]}
    return {**e, **changes}


def render(tmp_path: Path, e: dict, **kw) -> Path:
    return exams.render("test_exam", e, make_folder(tmp_path, **kw), tmp_path / "items", tmp_path / "solutions")


def test_render_writes_task_worksheet_context_formula_and_solution(tmp_path):
    out = render(tmp_path, entry())
    m = json.loads((out / "exam.json").read_text())
    t1, t2 = m["tasks"]
    assert t1["images"] == ["task-01-1.png", "task-01-2.png"] and t2["images"] == ["task-02-1.png"]
    assert t1["worksheet_images"] == ["task-01-worksheet-1.png", "task-01-worksheet-2.png"]
    assert t2["worksheet_images"] == [] and t1["minutes"] == 30
    assert m["context_images"] == ["context-1.png"] and "intro" in (out / "context.txt").read_text()
    assert m["formula_images"] == ["reference-1.png", "reference-2.png"]
    text = (out / "task-01.txt").read_text()
    assert "part a" in text and "part b" in text and "Task two" not in text
    assert all((out / n).stat().st_size > 0 for n in t1["images"] + t1["worksheet_images"] + m["formula_images"])
    sol = json.loads((tmp_path / "solutions" / "solutions.json").read_text())
    assert sol["1"]["images"] == ["task-01-solution-1.png"] and "solution one" in sol["1"]["text"]
    assert not any("solution" in p.name for p in out.iterdir())


def test_render_takes_the_context_from_another_pdf(tmp_path):
    folder = make_folder(tmp_path)
    make_pdf(folder / "info.pdf", ["general notes", "more"])
    out = exams.render("test_exam", entry(context_pdf="info.pdf", context_pages=[1]), folder,
                       tmp_path / "items", tmp_path / "solutions")
    assert "general notes" in (out / "context.txt").read_text()


def test_render_removes_files_of_an_earlier_render(tmp_path):
    (tmp_path / "items").mkdir()
    (tmp_path / "items" / "formula-sheet-1.png").write_bytes(b"old")
    out = render(tmp_path, entry())
    assert not (out / "formula-sheet-1.png").exists()


@pytest.mark.parametrize("tasks, message", [
    ([{"n": 1, "pages": [3, 4]}, {"n": 2, "pages": [4]}], "tasks 1 and 2 both use pages 4"),
    ([{"n": 1, "pages": [4, 3]}], "list each page once, in order"),
    ([{"n": 1, "pages": [9]}], "task 1 asks for pages 9, but the PDF has 5 pages"),
])
def test_check_pages_rejects(tasks, message):
    with pytest.raises(ValueError, match=message):
        exams.check_pages(tasks, 5)


def test_render_rejects_worksheet_pages_without_a_worksheet(tmp_path):
    with pytest.raises(ValueError, match="worksheet_pages 1, but the PDF has 0 pages"):
        render(tmp_path, entry(), worksheet=False)
    assert not (tmp_path / "items").exists()


def test_render_rejects_unsafe_exam_name(tmp_path):
    with pytest.raises(ValueError, match="exam name"):
        exams.render("../x", entry(), make_folder(tmp_path), tmp_path / "items", tmp_path / "solutions")


def test_render_without_formula_sheet_when_the_entry_says_so(tmp_path):
    out = render(tmp_path, entry(formulae=False), formulae=False)
    assert json.loads((out / "exam.json").read_text())["formula_images"] == []
    assert not list(out.glob("reference-*.png"))


@pytest.mark.parametrize("flag, has_file", [(True, False), (False, True)])
def test_render_rejects_a_formula_flag_that_does_not_match_the_folder(tmp_path, flag, has_file):
    with pytest.raises(ValueError, match="formulae"):
        render(tmp_path, entry(formulae=flag), formulae=has_file)


def test_every_course_has_a_prompt_file():
    for key, c in exams.courses().items():
        assert (exams.HERE / c["prompt"]).is_file(), key
        assert c["name"] in (exams.HERE / c["prompt"]).read_text(), key


def test_exam_list_is_complete_and_consistent():
    spec = exams.spec()
    for name, e in spec.items():
        folder = exams.DATA / e["folder"]
        if folder.is_dir():  # the exam PDFs are not part of the repository
            assert len(list(folder.glob("*_task.pdf"))) == 1, name
            assert len(list(folder.glob("*_solution.pdf"))) == 1, name
            assert len(list(folder.glob("*_formulae.pdf"))) == (1 if e.get("formulae", True) else 0), name
        assert e["course"] in exams.courses(), name
        assert exams.load(name).course == e["course"], name
        assert [t["n"] for t in e["tasks"]] == list(range(1, len(e["tasks"]) + 1)), name
        assert all(t["pages"] and t["solution_pages"] and t["minutes"] > 0 for t in e["tasks"]), name


def test_heldout_exams_render_into_data():
    for name, e in exams.spec().items():
        exam = exams.load(name)
        assert ("data" in exam.items_dir.parts) == e["heldout"], name
        assert exams.DATA in exam.solutions_dir.parents and exams.DATA in exam.answers_dir("m").parents


def test_baseline_never_imports_metaharness():
    for f in (REPO / "baseline").glob("*.py"):
        tree = ast.parse(f.read_text())
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not any(n.split(".")[0] in ("metaharness", "harness") for n in names), f.name
