"""Meta-Harness search loop (Lee et al. 2026, arXiv 2603.28052), smallest version.

Each iteration a Claude Code proposer reads every earlier candidate (code, raw traces, scores)
in the workspace, writes one new harness.py, and the loop scores it with the open judge.
The proposer gets no shell and cannot read data/, so it never sees the key or judge reasons.

Usage: python3 -m metaharness.search --run 2026-11 --model qwen3.6 --iterations 20 --patience 5
Workspace:     results/metaharness/[<run>/]<model>/search/          (committed, like results/)
Judge reasons: data/metaharness/[<run>/]<model>/search/reasons/     (private: the proposer cannot read data/)
Only the search set is evaluated here. Val and test live in data/ and are never shown to the proposer.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

from baseline import models
from metaharness import candidate, evaluate, paths, sets

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASELINE = HERE / "baseline.py"
PROPOSER_PROMPT = HERE / "proposer.md"
PROPOSER_TOOLS = "Read,Write,Edit,Glob,Grep"
PROPOSER_BLOCKED = "Bash,WebFetch,WebSearch,Agent,NotebookEdit"
PROPOSER_TIMEOUT_S = 1800
# ANTHROPIC_ keys are dropped too, so the proposer always uses the claude.ai login and never a
# per-token API key.
SECRET_ENV_PREFIXES = ("SWISSAI_", "LITELLM_", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


def candidate_rows(workspace: Path) -> list[dict]:
    """scores.json plus the first line of notes.md for every candidate, best first."""
    rows = []
    for d in sorted((workspace / "candidates").glob("*/")):
        f = d / "eval" / "scores.json"
        scores = json.loads(f.read_text()) if f.is_file() else {"valid": False, "problems": ["not evaluated"]}
        notes = d / "notes.md"
        hypothesis = notes.read_text().strip().splitlines()[0] if notes.is_file() and notes.read_text().strip() else ""
        rows.append({**scores, "candidate": d.name, "hypothesis": hypothesis})
    return sorted(rows, key=lambda r: (not r.get("valid"), -r.get("percent", 0)))


def write_leaderboard(workspace: Path) -> Path:
    """leaderboard.md in the workspace: one row per candidate, best first."""
    lines = ["# Leaderboard (search set; set % = mean of the exam %)", "",
             "| candidate | set % | per run | per exam | calls | tokens out | truncated | errors | hypothesis |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in candidate_rows(workspace):
        if r.get("valid"):
            per_exam = ", ".join(f"{e} {v['percent']}" for e, v in r.get("per_exam", {}).items())
            lines.append(f"| {r['candidate']} | {r['percent']} | {r['percent_per_run']} | {per_exam} "
                         f"| {r['calls']} | {r['tokens_out']} | {r.get('truncated', 0)} "
                         f"| {r['harness_errors']} | {r['hypothesis']} |")
        else:
            lines.append(f"| {r['candidate']} | invalid | | | | | | {'; '.join(r.get('problems', []))} "
                         f"| {r['hypothesis']} |")
    out = workspace / "leaderboard.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def next_name(workspace: Path) -> str:
    """Three-digit name after the highest existing candidate."""
    names = [int(d.name) for d in (workspace / "candidates").glob("*/") if d.name.isdigit()]
    return f"{max(names, default=-1) + 1:03d}"


def blocked_paths(workspace: Path, allowed: list[Path], repo: Path = REPO) -> list[Path]:
    """Every file and folder of the repo the proposer must not read: all but its workspace and `allowed`.

    Walks down only into folders that hold the workspace or an allowed folder, and blocks every
    sibling on the way. So the pilot, docs/, data/, .env and other exams' items are all blocked.
    """
    keep = [Path(workspace).resolve()] + [Path(a).resolve() for a in allowed]
    blocked = []

    def walk(folder: Path) -> None:
        for child in sorted(folder.iterdir()):
            child = child.resolve()
            if child in keep:
                continue
            if child.is_dir() and any(k.is_relative_to(child) for k in keep):
                walk(child)
            else:
                blocked.append(child)

    walk(Path(repo).resolve())
    return blocked


def proposer_command(prompt: str, items_dirs: list[Path], workspace: Path,
                     proposer_model: str | None, repo: Path = REPO) -> list[str]:
    """claude -p with file tools only; it can read its workspace and the search task pages, nothing else
    in the repo, and not the session transcripts under ~/.claude/projects."""
    deny = ["Read(~/.claude/projects/**)"]
    for b in blocked_paths(workspace, items_dirs, repo):
        deny += [f"Read(/{b}/**)", f"Read(/{b})"] if b.is_dir() else [f"Read(/{b})"]
    # It may write candidates, never the exam pages or any score file.
    deny += [f"Edit(/{Path(d).resolve()}/**)" for d in items_dirs]
    deny += [f"Edit(/{Path(workspace).resolve()}/candidates/*/eval/**)"]
    # --restricted confines the file tools to the working directories (cwd and --add-dir) and ignores the
    # user's and the project's settings files, so nothing outside the repo is readable either.
    cmd = ["claude", "-p", prompt, "--restricted", "--allowedTools", PROPOSER_TOOLS,
           "--disallowedTools", PROPOSER_BLOCKED, "--permission-mode", "acceptEdits"]
    for d in items_dirs:
        cmd += ["--add-dir", str(Path(d).resolve())]
    cmd += ["--settings", json.dumps({"permissions": {"deny": deny}, "includeGitInstructions": False})]
    return cmd + (["--model", proposer_model] if proposer_model else [])


def proposer_env(workspace: Path) -> dict:
    """The proposer's environment: no API keys, and no git status or commit messages in its session
    context (they name the transfer test and the pilot). Checked live on 7 Nov 2026 with claude 2.1.319."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(SECRET_ENV_PREFIXES)}
    env["CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS"] = "1"
    return env


def propose(workspace: Path, name: str, items_dirs: list[Path], model: str, max_calls: int,
            proposer_model: str | None = None) -> None:
    """Run the Claude Code proposer once in the workspace; it writes candidates/<name>/."""
    listing = "\n".join(f"- `{Path(d).resolve()}`" for d in items_dirs)
    prompt = PROPOSER_PROMPT.read_text().format(model=model, name=name, max_calls=max_calls,
                                                items_dirs=listing)
    env = proposer_env(workspace)
    cmd = proposer_command(prompt, items_dirs, workspace, proposer_model)
    print(f"proposer: writing candidate {name}")
    done = subprocess.run(cmd, cwd=workspace, env=env, capture_output=True, text=True,
                          timeout=PROPOSER_TIMEOUT_S)
    out_dir = workspace / "candidates" / name
    if out_dir.is_dir():
        (out_dir / "proposer_log.md").write_text(done.stdout + (f"\n\nSTDERR:\n{done.stderr}" if done.stderr else ""))
    else:
        print(f"proposer wrote nothing (exit {done.returncode}): {done.stderr[-500:]}")


def seed(workspace: Path) -> Path:
    """candidates/000 is the baseline harness, copied once."""
    d = workspace / "candidates" / "000"
    if not (d / "harness.py").is_file():
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(BASELINE, d / "harness.py")
        (d / "notes.md").write_text("Baseline: one call with all task pages plus the formula sheet, as harness/student.py.\n")
    return d


def scores_in_order(workspace: Path) -> list[dict]:
    """scores.json of every scored candidate, in the order they were proposed (000 first)."""
    rows = []
    for d in sorted((Path(workspace) / "candidates").glob("*/")):
        f = d / "eval" / "scores.json"
        if f.is_file():
            rows.append(json.loads(f.read_text()) | {"candidate": d.name})
    return rows


def iterations_since_best(rows: list[dict]) -> int:
    """Proposals in a row since the last strictly higher set percent. rows[0] (000) is the reference."""
    if not rows:
        return 0
    best, since = rows[0].get("percent", 0.0) if rows[0].get("valid") else 0.0, 0
    for r in rows[1:]:
        if r.get("valid") and r.get("percent", 0.0) > best:
            best, since = r["percent"], 0
        else:
            since += 1
    return since


def proposals_made(workspace: Path) -> int:
    """Candidates with a harness.py, not counting the baseline 000."""
    return sum(1 for d in (Path(workspace) / "candidates").glob("*/")
               if d.name != "000" and (d / "harness.py").is_file())


def _has_broken_runs(cand: Path) -> bool:
    return any(evaluate.needs_redo(json.loads(f.read_text())) for f in (cand / "eval").glob("*/task-*_run-*.json"))


def run_search(workspace: Path, iterations: int, propose_fn, evaluate_fn, patience: int | None = None,
               retry_wait_s: float = 1200, max_retries: int = 6, sleep=time.sleep) -> None:
    """Seed and score the baseline, then propose and score candidates until one of the stops:

    - the workspace holds `iterations` proposals (a resumed search counts the ones already there);
    - `patience` proposals in a row did not beat the best set percent so far.
    propose_fn(workspace, name) writes candidates/<name>/; evaluate_fn(candidate_dir) scores it.
    Candidates that have code but no scores (a stopped run) are scored first, so a search resumes.
    If the proposer writes nothing (for example a usage limit), wait and retry the same name.
    """
    workspace = Path(workspace)
    seed(workspace)
    for cand in sorted((workspace / "candidates").glob("*/")):
        if (cand / "harness.py").is_file() and (not (cand / "eval" / "scores.json").is_file()
                                               or _has_broken_runs(cand)):
            evaluate_fn(cand)
    write_leaderboard(workspace)
    while True:
        done = proposals_made(workspace)
        since = iterations_since_best(scores_in_order(workspace))
        if done >= iterations:
            print(f"stopped: {done} of {iterations} iterations done", flush=True)
            break
        if patience is not None and since >= patience:
            print(f"stopped: {since} iterations without a new best", flush=True)
            break
        name = next_name(workspace)
        cand = workspace / "candidates" / name
        for attempt in range(max_retries + 1):
            print(f"=== iteration {done + 1}/{iterations}: candidate {name}", flush=True)
            propose_fn(workspace, name)
            if (cand / "harness.py").is_file():
                shutil.rmtree(cand / "eval", ignore_errors=True)  # only the loop writes scores
                break
            if attempt < max_retries:
                print(f"no candidate written; waiting {retry_wait_s:.0f} s", flush=True)
                sleep(retry_wait_s)
        else:
            print("proposer failed repeatedly; stopping", flush=True)
            break
        evaluate_fn(cand)
        write_leaderboard(workspace)
    print((workspace / "leaderboard.md").read_text())


def evaluate_search(cand_dir: Path, model: str, runs: int, workers: int, max_calls: int,
                    run: str | None = None) -> dict:
    """Score one candidate on the search set: traces into its eval/, reasons into data/.

    Task runs hurt by rate limits or judge failures are re-run before the scores count.
    """
    private = paths.model_dir("data", model, run) / "search" / "reasons" / Path(cand_dir).name
    out = Path(cand_dir) / "eval"
    args = (cand_dir, sets.load_set("search"), model, out, private)
    if not (out / "scores.json").is_file() and any(out.glob("*/task-*_run-*.json")):
        # A stopped evaluation: keep the finished task runs, run only the rest.
        evaluate.repair(*args, runs=runs, workers=workers, max_calls=max_calls)
    elif not (out / "scores.json").is_file():
        scores = evaluate.evaluate(*args, runs=runs, workers=workers, max_calls=max_calls)
        if not scores.get("valid"):
            return scores
    if evaluate.broken_runs(out):
        # Raises InfraFailure if the endpoint stays down, so an outage never counts toward the plateau.
        return evaluate.repair_until_clean(*args, runs=runs, workers=workers, max_calls=max_calls)
    return json.loads((out / "scores.json").read_text())


def main(argv: list[str]) -> None:
    """Command line entry point: run the search for one student model."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(models.MODELS))
    p.add_argument("--iterations", type=int, default=5, help="total proposals in the workspace, 000 not counted")
    p.add_argument("--patience", type=int, default=None, help="stop after N proposals in a row with no new best")
    p.add_argument("--runs", type=int, default=3, help="runs per task per candidate; noise is high with 1")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-calls", type=int, default=candidate.MAX_CALLS)
    p.add_argument("--proposer-model", default=None, help="claude --model value, e.g. opus")
    p.add_argument("--run", default=None, help="run name; folders go one level down, e.g. 2026-11")
    a = p.parse_args(argv)
    models.load_env()
    items_dirs = [e.items_dir for e in sets.load_set("search")]
    workspace = paths.model_dir("results", a.model, a.run) / "search"
    workspace.mkdir(parents=True, exist_ok=True)
    run_search(
        workspace, a.iterations, patience=a.patience,
        propose_fn=partial(propose, items_dirs=items_dirs, model=a.model, max_calls=a.max_calls,
                           proposer_model=a.proposer_model),
        evaluate_fn=partial(evaluate_search, model=a.model, runs=a.runs, workers=a.workers,
                            max_calls=a.max_calls, run=a.run),
    )


if __name__ == "__main__":
    main(sys.argv[1:])
