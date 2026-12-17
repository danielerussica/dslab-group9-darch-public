"""A gate for every `claude -p` call of the run, shared by all processes on this machine.

- At most MH_CLAUDE_SLOTS calls run at the same time (default 2), across every lane.
- At most MH_CLAUDE_BUDGET calls start in any rolling 5 hours (default 400); then callers wait.
- A reply that says a usage or rate limit was reached never fails a task: the caller waits
  MH_CLAUDE_LIMIT_WAIT_S (default 15 min) and tries again.

The gate is a folder of lock files (MH_CLAUDE_GATE_DIR, default <repo>/.runs/claude-gate).
"""
import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WINDOW_S = 5 * 3600


def _dir() -> Path:
    d = Path(os.environ.get("MH_CLAUDE_GATE_DIR", REPO / ".runs" / "claude-gate"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def slots() -> int:
    return int(os.environ.get("MH_CLAUDE_SLOTS", "2"))


def budget() -> int:
    """Calls per rolling 5 h. <gate dir>/budget.txt overrides the environment, so a running lane can be re-tuned."""
    f = _dir() / "budget.txt"
    if f.is_file() and f.read_text().strip():
        return int(f.read_text().strip())
    return int(os.environ.get("MH_CLAUDE_BUDGET", "400"))


def limit_wait_s() -> float:
    return float(os.environ.get("MH_CLAUDE_LIMIT_WAIT_S", "900"))


def calls_in_window(now: float | None = None) -> int:
    """Calls started in the last 5 hours, from the shared call log."""
    now = time.time() if now is None else now
    f = _dir() / "calls.log"
    if not f.is_file():
        return 0
    return sum(1 for line in f.read_text().split() if line and now - float(line) < WINDOW_S)


def _record(now: float, weight: int = 1) -> None:
    with open(_dir() / "calls.log", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(f"{now:.0f}\n" * weight)


def is_limit(text: str) -> bool:
    """True if a claude -p reply says a usage or rate limit was reached."""
    t = (text or "").lower()
    return "limit" in t and any(w in t for w in ("usage", "rate", "reset", "reached", "exceeded", "hit your"))


def limit_reply(stdout: str, stderr: str, returncode: int) -> bool:
    """True only for a failed claude -p call whose output names a usage or rate limit.

    A normal reply ({"is_error": false, ...}) is never a limit, even if its text says "limit reached".
    Every match is logged to <gate dir>/limit-hits.log, so a false alarm can be checked."""
    try:
        failed = bool(json.loads(stdout).get("is_error")) or returncode != 0
    except (json.JSONDecodeError, AttributeError):
        failed = returncode != 0  # plain text (the proposer's report): only a failed exit counts
    hit = failed and is_limit(stdout[-2000:] + stderr[-2000:])
    if hit:
        with open(_dir() / "limit-hits.log", "a") as f:
            f.write(f"{time.strftime('%F %T')} exit {returncode}: {(stdout[-300:] + ' | ' + stderr[-300:]).strip()!r}\n")
    return hit


@contextmanager
def slot(poll_s: float = 2.0, sleep=time.sleep, weight: int = 1):
    """Hold one of the shared slots for the length of one claude -p call. weight: how many calls it counts as
    (a proposer session costs as much as many judge calls)."""
    while True:
        if calls_in_window() >= budget():
            sleep(60)
            continue
        for i in range(slots()):
            f = open(_dir() / f"slot-{i}", "a")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                _record(time.time(), weight)
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        sleep(poll_s)
