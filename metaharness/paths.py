"""Where a Meta-Harness run keeps its files.

Without a run name the folders are results/metaharness/<model>/ and data/metaharness/<model>/,
as the October pilot used them. With a run name they move one level down,
results/metaharness/<run>/<model>/, so a new run never touches the pilot.
"""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
KINDS = ("results", "data")
RUN_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def model_dir(kind: str, model: str, run: str | None = None) -> Path:
    """REPO/<kind>/metaharness[/<run>]/<model>. kind is "results" (public) or "data" (judge reasons)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    if run is not None and (not RUN_NAME.match(run) or run in (".", "..")):
        raise ValueError(f"run name {run!r} may use only letters, digits, '.', '_' and '-'")
    base = REPO / kind / "metaharness"
    return (base / run if run else base) / model
