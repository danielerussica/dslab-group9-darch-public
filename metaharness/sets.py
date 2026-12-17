"""Exam sets for the search: search (the proposer sees it), val (picks the winner), test (reported once).

The exams, their files and their rendering are in baseline/exams.py (python3 -m baseline.exams).
Split: seeded random.Random(9) of the ten multi-question exams; 2016_summer is fixed in search because it
was seen during development. Val and test exams must be held out (rendered to data/items/), search exams
must not be (the proposer reads their pages in items/).
"""
from baseline import exams

REPO = exams.REPO
Exam = exams.Exam
SETS = {
    "search": ["2016_summer", "2016_winter", "2014_summer"],
    "val": ["2012_winter", "2011_summer", "2010_summer"],
    "test": ["2013_summer", "2011_winter", "2012_summer", "2013_winter", "2014_winter"],
}


def check_split(spec: dict) -> None:
    """Fail if the sets overlap, name an unknown exam, or disagree with the heldout flags."""
    names = [n for s in SETS.values() for n in s]
    if len(names) != len(set(names)):
        raise ValueError("an exam is in two sets")
    for set_name, members in SETS.items():
        for n in members:
            if spec[n]["heldout"] != (set_name != "search"):
                raise ValueError(f"{n} is in {set_name} but has heldout={spec[n]['heldout']}")


def set_of(name: str) -> str:
    """'search', 'val' or 'test'."""
    return next(s for s, names in SETS.items() if name in names)


def load_set(set_name: str) -> list[exams.Exam]:
    check_split(exams.spec())
    return [exams.load(n) for n in SETS[set_name]]
