"""Grade the answers of one ensemble condition with the baseline judge, unchanged (qwen3.5, baseline prompt).

Usage: python3 -m ensemble.judge --condition mixed-moa --exam 2016_summer
Reads data/ensemble/answers/<condition>/<exam>/, writes data/ensemble/grades/<exam>/<condition>_run-R.json.
Prints scores only, never reasons, because reasons quote the solution.
"""
import argparse
import sys

from baseline import exams, judge, models
from ensemble.conditions import CONDITIONS
from ensemble.student import ensemble_exam


def main(argv: list[str]) -> None:
    """Command line entry point: grade one condition on one exam."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    p.add_argument("--exam", required=True, choices=sorted(exams.spec()))
    a = p.parse_args(argv)
    models.load_env()
    exam = ensemble_exam(exams.load(a.exam))
    written = judge.grade_student(a.condition, exam)
    print(f"wrote {len(written)} grade files to {exam.grades_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
