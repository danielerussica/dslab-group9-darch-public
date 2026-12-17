"""The exams of the baseline: where every file of an exam lives, and how its PDFs become images.

Render: python3 -m baseline.exams [exam ...]   (all exams if none is named)
- task pages of public exams go to items/<exam>/ (the Meta-Harness proposer may read them)
- task pages of held-out exams go to data/items/<exam>/ (never in items/ or results/)
- solution pages of every exam go to data/solutions/<exam>/ (only the judge reads them)
The exam list is exams.json next to this file. All path rules of the baseline are in this file.
"""
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import fitz

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SPEC_FILE = HERE / "exams.json"
DATA = REPO / "data"
PUBLIC_ITEMS = REPO / "items"
HELDOUT_ITEMS = DATA / "items"
SOLUTIONS = DATA / "solutions"
ANSWERS = DATA / "baseline" / "answers"
GRADES = DATA / "baseline" / "grades"
DPI = 150
SOLUTION_DPI = 110


@dataclass(frozen=True)
class Exam:
    name: str
    items_dir: Path
    solutions_dir: Path | None = None
    answers_root: Path = ANSWERS
    grades_root: Path = GRADES
    course: str = "sd12"  # a key of "courses" in exams.json: picks the prompt and the course name

    def answers_dir(self, model: str) -> Path:
        """<answers_root>/<model>/<exam>/task-NN_run-R.json"""
        return Path(self.answers_root) / model / self.name

    @property
    def grades_dir(self) -> Path:
        """<grades_root>/<exam>/<model>_run-R.json"""
        return Path(self.grades_root) / self.name

    def manifest(self) -> dict:
        """The rendered exam.json: tasks with their images, intro page and formula sheet."""
        return json.loads((Path(self.items_dir) / "exam.json").read_text())

    def reference(self, task: dict) -> dict:
        """The solution pages of one task, as images and text. Only the judge gets this."""
        sol = json.loads((Path(self.solutions_dir) / "solutions.json").read_text())[str(task["n"])]
        return {"images": [Path(self.solutions_dir) / p for p in sol["images"]], "text": sol["text"]}


def spec() -> dict:
    """name -> exam entry of exams.json."""
    return json.loads(SPEC_FILE.read_text())["exams"]


def courses() -> dict:
    """course key -> {"name": the course name for the prompts, "prompt": the student prompt file}."""
    return json.loads(SPEC_FILE.read_text())["courses"]


def load(name: str) -> Exam:
    e = spec()[name]
    return Exam(name, (HELDOUT_ITEMS if e["heldout"] else PUBLIC_ITEMS) / name, SOLUTIONS / name,
                course=e["course"])


def check_pages(tasks: list[dict], n_pages: int, key: str = "pages") -> None:
    """Fail if a task lists a page twice or out of order, a page the PDF lacks, or a page of another task."""
    seen = {}
    for task in tasks:
        pages = task.get(key, [])
        if pages != sorted(set(pages)):
            raise ValueError(f"task {task['n']} has {key} {pages}; list each page once, in order")
        for page in pages:
            if not 1 <= page <= n_pages:
                raise ValueError(f"task {task['n']} asks for {key} {page}, but the PDF has {n_pages} pages")
            if page in seen:
                raise ValueError(f"tasks {seen[page]} and {task['n']} both use {key} {page}")
            seen[page] = task["n"]


def _one(folder: Path, pattern: str) -> Path | None:
    """The single file in folder that matches pattern, or None. Fail if there are several."""
    found = sorted(folder.glob(pattern))
    if len(found) > 1:
        raise ValueError(f"{folder} has {len(found)} files {pattern}, expected one")
    return found[0] if found else None


def _render(doc, pages: list[int], out_dir: Path, stem: str, dpi: int) -> tuple[list[str], str]:
    names, texts = [], []
    for i, p in enumerate(pages, 1):
        name = f"{stem}-{i}.png"
        doc[p - 1].get_pixmap(dpi=dpi).save(out_dir / name)
        names.append(name)
        texts.append(doc[p - 1].get_text())
    return names, "\n".join(texts)


def render(name: str, entry: dict, folder: Path, items_dir: Path, solutions_dir: Path) -> Path:
    """Render one exam: task, intro, worksheet and formula pages to items_dir, solution pages to solutions_dir.

    items_dir and solutions_dir are emptied first, so no file of an earlier render stays behind.
    An exam with "formulae": false in its entry has no formula sheet; all other exams must have one.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"exam name {name!r} must be letters, digits, _ or -")
    task_doc = fitz.open(_one(folder, "*_task.pdf"))
    sol_doc = fitz.open(_one(folder, "*_solution.pdf"))
    formula = _one(folder, "*_formulae.pdf")
    if entry.get("formulae", True) != bool(formula):
        raise ValueError(f"{folder} has {'a' if formula else 'no'} *_formulae.pdf, "
                         f"but exams.json says formulae={entry.get('formulae', True)}")
    formula_doc = fitz.open(formula) if formula else None
    sheet = _one(folder, "*_worksheet.pdf")
    sheet_doc = fitz.open(sheet) if sheet else None
    context_doc = fitz.open(folder / entry["context_pdf"]) if "context_pdf" in entry else task_doc
    tasks = entry["tasks"]
    check_pages(tasks, len(task_doc))
    check_pages(tasks, len(sol_doc), "solution_pages")
    check_pages(tasks, len(sheet_doc) if sheet_doc else 0, "worksheet_pages")

    for d in (items_dir, solutions_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    context_images, context_text = _render(context_doc, entry.get("context_pages", []), items_dir, "context", DPI)
    (items_dir / "context.txt").write_text(context_text)
    formula_images, _ = _render(formula_doc, list(range(1, len(formula_doc) + 1)), items_dir, "reference", DPI) \
        if formula_doc else ([], "")
    manifest_tasks, solutions = [], {}
    for t in tasks:
        stem = f"task-{t['n']:02d}"
        images, text = _render(task_doc, t["pages"], items_dir, stem, DPI)
        (items_dir / f"{stem}.txt").write_text(text)
        worksheet_images, _ = _render(sheet_doc, t.get("worksheet_pages", []), items_dir, f"{stem}-worksheet", DPI)
        manifest_tasks.append({"n": t["n"], "title": t["title"], "minutes": t["minutes"], "images": images,
                               "image": images[0], "text": f"{stem}.txt", "worksheet_images": worksheet_images})
        sol_images, sol_text = _render(sol_doc, t["solution_pages"], solutions_dir, f"{stem}-solution", SOLUTION_DPI)
        solutions[str(t["n"])] = {"images": sol_images, "text": sol_text}
    manifest = {"exam": name, "tasks": manifest_tasks, "context_images": context_images,
                "context_text": "context.txt", "formula_images": formula_images}
    (items_dir / "exam.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    (solutions_dir / "solutions.json").write_text(json.dumps(solutions, indent=2, ensure_ascii=False))
    return items_dir


def build(name: str) -> Path:
    """Render one exam of exams.json to its real folders."""
    exam = load(name)
    return render(name, spec()[name], DATA / spec()[name]["folder"], exam.items_dir, exam.solutions_dir)


def main(argv: list[str]) -> None:
    """Render the exams named on the command line, or all of them."""
    for name in argv or spec():
        print(f"{name}: {build(name).relative_to(REPO)}")


if __name__ == "__main__":
    main(sys.argv[1:])
