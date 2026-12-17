"""After the search: pick the winner on val, confirm it once on test, draw the figure.

python3 -m metaharness.report select --run 2026-11 --model qwen3.6 --top 4 --runs 3   # baseline + top 4 on val
python3 -m metaharness.report test   --run 2026-11 --model qwen3.6 --runs 3           # baseline vs winner on test
python3 -m metaharness.report transfer --run 2026-11 --model qwen3.6 --solver gemma4 --runs 3  # winner on B
python3 -m metaharness.report plot   --run 2026-11 --model qwen3.6 --out results/metaharness/2026-11/transfer.png

Without --run the pilot's folders are used. Val and test traces stay in data/, which the proposer
cannot read. Only aggregate percentages go to results/metaharness/[<run>/]<model>/summary.json.
"""
import argparse
import json
import random
import sys
from pathlib import Path
from statistics import mean, stdev

from baseline import models
from baseline.score import exam_score
from metaharness import evaluate, paths, search, sets

BOOTSTRAP = 5000


def workspace(model: str, run: str | None = None) -> Path:
    return paths.model_dir("results", model, run) / "search"


def summary_file(model: str, run: str | None = None) -> Path:
    return paths.model_dir("results", model, run) / "summary.json"


def read_summary(model: str, run: str | None = None) -> dict:
    f = summary_file(model, run)
    return json.loads(f.read_text()) if f.is_file() else {}


def write_summary(model: str, update: dict, run: str | None = None) -> dict:
    s = {**read_summary(model, run), **update}
    summary_file(model, run).parent.mkdir(parents=True, exist_ok=True)
    summary_file(model, run).write_text(json.dumps(s, indent=2))
    return s


def search_rows(model: str, run: str | None = None) -> list[dict]:
    """Every candidate's search scores, in the order they were proposed."""
    return search.scores_in_order(workspace(model, run))


def scored(model: str, set_name: str, cand: str, runs: int, run: str | None = None) -> dict:
    """Scores of one candidate on val or test; evaluates it first if needed, re-runs infra failures."""
    from metaharness import transfer  # transfer imports this module
    out, private = evaluate.heldout_dirs(model, set_name, cand, run)
    models.load_env()
    return transfer.evaluate_clean(workspace(model, run) / "candidates" / cand, sets.load_set(set_name),
                                   model, out, private, runs)


def task_means(model: str, set_name: str, cand: str, run: str | None = None) -> tuple[dict, dict]:
    """(exam, task) -> mean score over runs, and exam -> {task: minutes}."""
    from metaharness import transfer
    return transfer.task_means(evaluate.heldout_dirs(model, set_name, cand, run)[0])


def set_percent(means: dict, minutes: dict, picks: dict | None = None) -> float:
    """Mean over exams of the minute-weighted exam percent. picks: exam -> task list (bootstrap)."""
    out = []
    for exam, mins in minutes.items():
        tasks = picks[exam] if picks else list(mins)
        weights = {i: mins[t] for i, t in enumerate(tasks)}
        grades = {i: means[(exam, t)] for i, t in enumerate(tasks)}
        out.append(exam_score(grades, weights))
    return mean(out)


def paired_bootstrap(base: dict, cand: dict, minutes: dict, seed: int = 0) -> dict:
    """Difference cand - base in set percent, with a 95 % interval from resampling tasks per exam."""
    rng = random.Random(seed)
    diffs = []
    for _ in range(BOOTSTRAP):
        picks = {e: [rng.choice(list(m)) for _ in m] for e, m in minutes.items()}
        diffs.append(set_percent(cand, minutes, picks) - set_percent(base, minutes, picks))
    diffs.sort()
    return {"diff": round(set_percent(cand, minutes) - set_percent(base, minutes), 1),
            "ci95": [round(diffs[int(0.025 * BOOTSTRAP)], 1), round(diffs[int(0.975 * BOOTSTRAP)], 1)],
            "p_not_better": round(sum(d <= 0 for d in diffs) / BOOTSTRAP, 4)}


def select(model: str, top: int, runs: int, run: str | None = None) -> dict:
    """Evaluate the baseline and the top search candidates on val; the best val score wins."""
    rows = [r for r in search_rows(model, run) if r.get("valid")]
    best = [r["candidate"] for r in sorted(rows, key=lambda r: -r["percent"]) if r["candidate"] != "000"][:top]
    val = {c: scored(model, "val", c, runs, run) for c in ["000"] + best}
    winner = max(best, key=lambda c: val[c]["percent"]) if best else "000"
    result = {"val": {c: {"percent": s["percent"], "percent_per_run": s["percent_per_run"]} for c, s in val.items()},
              "winner": winner}
    print(json.dumps(result, indent=2))
    return write_summary(model, result, run)


def test(model: str, runs: int, run: str | None = None) -> dict:
    """Baseline vs the val winner on test, once, with a paired bootstrap interval."""
    winner = read_summary(model, run)["winner"]
    res = {c: scored(model, "test", c, runs, run) for c in ("000", winner)}
    base, minutes = task_means(model, "test", "000", run)
    cand, _ = task_means(model, "test", winner, run)
    result = {"test": {c: {"percent": s["percent"], "percent_per_run": s["percent_per_run"],
                           "per_exam": {e: v["percent"] for e, v in s["per_exam"].items()}}
                       for c, s in res.items()},
              "test_lift": paired_bootstrap(base, cand, minutes)}
    print(json.dumps(result, indent=2))
    return write_summary(model, result, run)


def transfer_rows(model: str, run: str | None = None) -> list[tuple[str, float, list, str]]:
    """(solver, test lift, 95 % interval, label): solver A from test_lift first, then every transfer file."""
    s = read_summary(model, run)
    rows = [(model, s["test_lift"]["diff"], s["test_lift"]["ci95"], "solver A")] if s.get("test_lift") else []
    for f in sorted(summary_file(model, run).parent.glob("transfer-*.json")):
        r = json.loads(f.read_text())
        rows.append((r["solver"], r["lift_b"]["diff"], r["lift_b"]["ci95"], r["verdict"]))
    return rows


def _transfer_panel(cx, rows: list) -> None:
    """Test lift per solver with its 95 % interval, a line at 0, the verdict under each point."""
    xs = list(range(len(rows)))
    for x, (solver, diff, ci, label) in zip(xs, rows):
        color = "#d1495b" if label == "solver A" else "#4a6fa5"
        cx.errorbar([x], [diff], yerr=[[diff - ci[0]], [ci[1] - diff]], fmt="o", color=color, capsize=4)
        cx.annotate(label, (x, ci[0]), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8)
    cx.axhline(0, color="grey", ls="--", lw=1)
    cx.set_xticks(xs, [r[0] for r in rows])
    cx.set_xlim(-0.6, len(rows) - 0.4)
    cx.set_ylabel("test lift, points (winner - baseline)")
    cx.set_title("transfer of the winner to other solvers", fontsize=10)
    cx.grid(alpha=0.3, axis="y")


def plot(model: str, out: Path, run: str | None = None) -> Path:
    """Left: search score per candidate and best so far. Middle: baseline vs winner on search, val, test.
    Right, once a transfer file exists: the test lift of every solver with its interval and verdict."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = search_rows(model, run)
    s = read_summary(model, run)
    trows = transfer_rows(model, run)
    has_transfer = any(r[3] != "solver A" for r in trows)
    if has_transfer:
        fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [2.2, 1, 1.2]})
        _transfer_panel(cx, trows)
    else:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    xs = list(range(len(rows)))
    valid = [(i, r) for i, r in zip(xs, rows) if r.get("valid")]
    ys = [r["percent"] for _, r in valid]
    errs = [stdev(r["percent_per_run"]) / len(r["percent_per_run"]) ** 0.5 if len(r["percent_per_run"]) > 1 else 0
            for _, r in valid]
    ax.errorbar([i for i, _ in valid], ys, yerr=errs, fmt="o", color="#4a6fa5", ecolor="#9fb3d1",
                capsize=2, label="candidate (mean of runs ± s.e.)")
    best, line = -1.0, []
    for _, r in valid:
        best = max(best, r["percent"])
        line.append(best)
    ax.step([i for i, _ in valid], line, where="post", color="#d1495b", label="best so far")
    if valid:
        ax.axhline(valid[0][1]["percent"], color="grey", ls="--", lw=1, label="baseline 000")
    for c in s.get("val", {}):
        i = next((i for i, r in valid if r["candidate"] == c), None)
        if i is not None:
            ax.scatter([i], [rows[i]["percent"]], s=140, facecolors="none", edgecolors="#edae49", lw=2)
    if s.get("winner"):
        i = next((i for i, r in valid if r["candidate"] == s["winner"]), None)
        if i is not None:
            ax.annotate(f"val winner {s['winner']}", (i, rows[i]["percent"]), xytext=(5, 12),
                        textcoords="offset points", fontsize=9)
    ax.set_xlabel("iteration (candidate number)")
    ax.set_ylabel("search set score, % of points")
    ax.set_title(f"Meta-Harness search, student {model}")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)

    if s.get("winner"):
        w = s["winner"]
        search_pct = {r["candidate"]: r["percent"] for r in rows if r.get("valid")}
        groups = [("search", search_pct.get("000"), search_pct.get(w)),
                  ("val", s.get("val", {}).get("000", {}).get("percent"), s.get("val", {}).get(w, {}).get("percent")),
                  ("test", s.get("test", {}).get("000", {}).get("percent"), s.get("test", {}).get(w, {}).get("percent"))]
        groups = [g for g in groups if g[1] is not None and g[2] is not None]
        x = range(len(groups))
        bx.bar([i - 0.2 for i in x], [g[1] for g in groups], 0.4, color="#bbbbbb", label="baseline 000")
        bx.bar([i + 0.2 for i in x], [g[2] for g in groups], 0.4, color="#d1495b", label=f"winner {w}")
        for i, g in zip(x, groups):
            bx.text(i - 0.2, g[1] + 0.5, f"{g[1]:.1f}", ha="center", fontsize=8)
            bx.text(i + 0.2, g[2] + 0.5, f"{g[2]:.1f}", ha="center", fontsize=8)
        bx.set_xticks(list(x), [g[0] for g in groups])
        lift = s.get("test_lift")
        title = "baseline vs winner"
        if lift:
            title += f"\ntest lift {lift['diff']:+.1f} pts, 95 % CI [{lift['ci95'][0]:+.1f}, {lift['ci95'][1]:+.1f}]"
        bx.set_title(title, fontsize=10)
        bx.set_ylabel("% of points")
        bx.legend(fontsize=8, loc="lower right")
        bx.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return out


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["select", "test", "transfer", "plot"])
    p.add_argument("--solver", choices=sorted(models.MODELS), help="transfer: solver B")
    p.add_argument("--model", required=True)
    p.add_argument("--top", type=int, default=4)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("results/metaharness/metaharness.png"))
    p.add_argument("--run", default=None, help="run name; folders go one level down, e.g. 2026-11")
    a = p.parse_args(argv)
    if a.step == "select":
        select(a.model, a.top, a.runs, a.run)
    elif a.step == "test":
        test(a.model, a.runs, a.run)
    elif a.step == "transfer":
        if not a.solver:
            p.error("transfer needs --solver")
        from metaharness import transfer
        models.load_env()
        transfer.run(a.model, a.solver, a.run, a.runs)
    else:
        plot(a.model, a.out, a.run)


if __name__ == "__main__":
    main(sys.argv[1:])
