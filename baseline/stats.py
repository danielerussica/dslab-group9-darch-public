"""Statistics of the exam scores: mean, 95 % interval, variance decomposition and cluster bootstrap.

Run from the repo root, with .venv active:
    python3 -m baseline.stats                     # baseline and ensemble grades
    python3 -m baseline.stats --seed 7 --boot 20000

Writes results/baseline/stats.json and stats.md, and the appendix tables of the report to
docs/report/tables/ (variance.tex, bootstrap.tex).

Notation (all scores in percentage points, 0..100):
- S[m, e, r]: score of model m on exam e in run r, score.exam_percent (minute weights, not rounded).
- Exam mean: Sbar[m, e] = mean over the R runs. Model mean: mu[m] = mean over the E exams of Sbar[m, e],
  so every exam counts the same, whatever its number of tasks or minutes.

Three separate results per model:
1. Mean and its 95 % interval (primary): mu +- t(0.975, E-1) * s / sqrt(E), with s the sample SD of the
   E exam means. The sample size is E (exams).
2. Variance decomposition (descriptive only): one-way random-effects ANOVA of S[m, e, r] with exam as the
   group, method-of-moments estimates. The raw between-exam estimate can be negative; it is kept as is.
   No intervals for these components.
3. Cluster bootstrap (sensitivity check of 1): resample E exams with replacement, the same exams for all
   models in a replicate, and take the 2.5 and 97.5 percentiles of the resampled means.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from baseline import exams, score

ENSEMBLE_GRADES = exams.DATA / "ensemble" / "grades"
OUT_DIR = score.LEADERBOARD_DIR
TABLE_DIR = exams.REPO / "docs" / "report" / "tables"
SEED = 20261129  # default seed of the cluster bootstrap; --seed overrides it
N_BOOT = 10_000
LEVEL = 0.95


# ---------------------------------------------------------------- data

def run_scores(grades_root: Path, minutes_of=score.exam_minutes) -> dict:
    """model -> exam -> {run: S} from the grade files in grades_root/<exam>/<model>_run-R.json."""
    out: dict = {}
    for exam_dir in sorted(d for d in Path(grades_root).iterdir() if d.is_dir()):
        minutes = minutes_of(exam_dir.name)
        for f in sorted(exam_dir.glob("*_run-*.json")):
            j = json.loads(f.read_text())
            grades = {int(k): v["score"] for k, v in j["tasks"].items()}
            runs = out.setdefault(j["model"], {}).setdefault(exam_dir.name, {})
            if j["run"] in runs:
                raise ValueError(f"two grade files for {j['model']}, {exam_dir.name}, run {j['run']}")
            runs[j["run"]] = score.exam_percent(grades, minutes)
    return out


def score_array(runs: dict, models: list[str] | None = None) -> tuple[list[str], list[str], np.ndarray]:
    """(models, exams, S) with S of shape (models, exams, runs).

    The design must be balanced: every model has the same exams and the same runs on each. The analysis
    below assumes this, so a gap raises an error instead of being dropped in silence."""
    models = sorted(runs) if models is None else models
    exam_names = sorted(runs[models[0]])
    run_ids = sorted(runs[models[0]][exam_names[0]])
    for m in models:
        if sorted(runs[m]) != exam_names:
            raise ValueError(f"{m} has exams {sorted(runs[m])}, expected {exam_names}")
        for e in exam_names:
            if sorted(runs[m][e]) != run_ids:
                raise ValueError(f"{m} on {e} has runs {sorted(runs[m][e])}, expected {run_ids}")
    s = np.array([[[runs[m][e][r] for r in run_ids] for e in exam_names] for m in models], dtype=float)
    return models, exam_names, s


def exam_means(s: np.ndarray) -> np.ndarray:
    """Sbar[..., e]: mean over the runs (last axis)."""
    return s.mean(axis=-1)


# ---------------------------------------------------------------- 1. mean and Student t interval

def t_cdf(t: float, df: int) -> float:
    """CDF of Student's t with an integer df >= 1, exact series (Abramowitz & Stegun 26.7.3 and 26.7.4)."""
    if df < 1 or int(df) != df:
        raise ValueError("df must be an integer >= 1")
    theta = math.atan(abs(t) / math.sqrt(df))
    c2, sin = math.cos(theta) ** 2, math.sin(theta)
    if df % 2:  # odd: A = 2/pi * (theta + sin * cos * (1 + 2/3 cos^2 + 2*4/(3*5) cos^4 + ...))
        term, total = 1.0, 1.0 if df > 1 else 0.0
        for k in range(3, df - 1, 2):
            term *= (k - 1) / k * c2
            total += term
        a = 2 / math.pi * (theta + sin * math.cos(theta) * total)
    else:  # even: A = sin * (1 + 1/2 cos^2 + 1*3/(2*4) cos^4 + ...)
        term, total = 1.0, 1.0
        for k in range(2, df - 1, 2):
            term *= (k - 1) / k * c2
            total += term
        a = sin * total
    return 0.5 + 0.5 * a if t >= 0 else 0.5 - 0.5 * a


def t_quantile(p: float, df: int) -> float:
    """Inverse of t_cdf, by bisection, to about 1e-12."""
    if not 0 < p < 1:
        raise ValueError("p must lie in (0, 1)")
    if p < 0.5:
        return -t_quantile(1 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2


def t_interval(means: np.ndarray, level: float = LEVEL) -> dict:
    """Mean of the exam means with its Student t interval, df = E - 1. means: shape (E,).

    Not clipped to 0..100: the interval is reported as computed."""
    means = np.asarray(means, dtype=float)
    e = len(means)
    if e < 2:
        raise ValueError("need at least two exams")
    mu, sd = float(means.mean()), float(means.std(ddof=1))
    t = t_quantile(0.5 + level / 2, e - 1)
    half = t * sd / math.sqrt(e)
    return {"mean": mu, "sd_exam_means": sd, "n_exams": e, "df": e - 1, "t": t, "half_width": half,
            "lo": mu - half, "hi": mu + half}


# ---------------------------------------------------------------- 2. variance decomposition

def anova(s: np.ndarray) -> dict:
    """One-way random-effects ANOVA of one model's run scores, s of shape (E, R), exam as the group.

    Method of moments: var_run = MS_W, var_exam_raw = (MS_B - MS_W) / R. var_exam_raw can be negative
    (MS_B < MS_W: the exam means vary less than the run noise alone would make them); it is kept as is,
    sd_exam is then None, and var_exam_zero gives the separately labelled boundary value 0."""
    s = np.asarray(s, dtype=float)
    e, r = s.shape
    if e < 2 or r < 2:
        raise ValueError("need at least two exams and two runs")
    sbar_e, sbar = s.mean(axis=1), s.mean()
    ss_w = float(((s - sbar_e[:, None]) ** 2).sum())
    ss_b = float(r * ((sbar_e - sbar) ** 2).sum())
    ms_w, ms_b = ss_w / (e * (r - 1)), ss_b / (e - 1)
    var_exam = (ms_b - ms_w) / r
    return {"n_exams": e, "n_runs": r, "mean": float(sbar),
            "ss_within": ss_w, "df_within": e * (r - 1), "ms_within": ms_w,
            "ss_between": ss_b, "df_between": e - 1, "ms_between": ms_b,
            "var_run": ms_w, "sd_run": math.sqrt(ms_w),
            "var_exam_raw": var_exam, "var_exam_negative": var_exam < 0,
            "sd_exam": math.sqrt(var_exam) if var_exam >= 0 else None,
            "var_exam_zero": max(var_exam, 0.0)}


# ---------------------------------------------------------------- 3. cluster bootstrap

def bootstrap_indices(n_exams: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Exam indices of each replicate, shape (n_boot, n_exams), drawn with replacement. An exam drawn
    twice counts twice."""
    return np.random.default_rng(seed).integers(0, n_exams, size=(n_boot, n_exams))


def cluster_bootstrap(s: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED, level: float = LEVEL) -> dict:
    """Percentile interval of each model's mean, resampling exams. s: shape (models, E, R).

    Each replicate uses the same exam indices for every model, so the models stay paired by exam. Returns
    the replicate means (models, n_boot) and the lo / hi percentiles (numpy's linear interpolation)."""
    means = exam_means(s)  # (models, E): the same three-run aggregation as the primary analysis
    idx = bootstrap_indices(means.shape[1], n_boot, seed)
    reps = means[:, idx].mean(axis=2)  # (models, n_boot)
    lo, hi = np.percentile(reps, [100 * (1 - level) / 2, 100 * (1 + level) / 2], axis=1)
    return {"seed": seed, "n_boot": n_boot, "replicates": reps, "lo": lo, "hi": hi}


# ---------------------------------------------------------------- all together

def analyse(runs: dict, models: list[str] | None = None, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """The three results for every model, from one score array, so every table and plot uses the same
    numbers."""
    models, exam_names, s = score_array(runs, models)
    means = exam_means(s)
    boot = cluster_bootstrap(s, n_boot, seed)
    per_model = {}
    for i, m in enumerate(models):
        per_model[m] = {"exam_means": dict(zip(exam_names, means[i].tolist())),
                        "t_interval": t_interval(means[i]),
                        "anova": anova(s[i]),
                        "bootstrap": {"lo": float(boot["lo"][i]), "hi": float(boot["hi"][i])}}
    return {"exams": exam_names, "n_runs": s.shape[2], "level": LEVEL,
            "bootstrap": {"seed": seed, "n_boot": n_boot, "resampling_unit": "exam",
                          "interval": "percentile"},
            "models": per_model}


def paired_difference(result: dict, a: str, b: str) -> dict:
    """mu[a] - mu[b] with a paired Student t interval over the exam-mean differences (df = E - 1)."""
    ea, eb = result["models"][a]["exam_means"], result["models"][b]["exam_means"]
    return t_interval(np.array([ea[e] - eb[e] for e in result["exams"]]))


# ---------------------------------------------------------------- output

NAMES = {  # short model name -> name in the report
    "glm5.3flash": "GLM 5.3 Flash", "qwen3.8": "Qwen 3.8", "deepseek": "DeepSeek V4.1", "qwen3.6": "Qwen 3.6",
    "gemma4": "Gemma 4", "qwen3.5": "Qwen 3.5", "mistral": "Mistral Small 3.2", "apertus8b": "Apertus 8B",
    "apertus70b": "Apertus 70B", "self-moa": "Self-MoA", "mixed-moa": "Mixed MoA",
}


def order(result: dict, models: list[str]) -> list[str]:
    """Best mean first, as in the plots."""
    return sorted(models, key=lambda m: (-result["models"][m]["t_interval"]["mean"], m))


def fmt(x: float | None, nd: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def markdown(result: dict, groups: list[list[str]]) -> str:
    """Three tables: mean with both intervals, variance decomposition, ANOVA sums of squares."""
    b = result["bootstrap"]
    lines = [f"# Score statistics: {len(result['exams'])} exams, {result['n_runs']} runs each", "",
             "Scores in percentage points (pp). Mean: equal-weight mean of the exam means. "
             f"t interval: 95 %, df = {len(result['exams']) - 1}, over the exam means. Bootstrap: 95 % "
             f"percentile, {b['n_boot']} replicates resampling exams, seed {b['seed']}.", "",
             "| Model | Mean (pp) | SD of exam means (pp) | 95 % t interval | 95 % bootstrap interval |",
             "|---|---|---|---|---|"]
    for ms in groups:
        for m in order(result, ms):
            t, bo = result["models"][m]["t_interval"], result["models"][m]["bootstrap"]
            lines.append(f"| {m} | {fmt(t['mean'])} | {fmt(t['sd_exam_means'])} | [{fmt(t['lo'])}, {fmt(t['hi'])}] "
                         f"| [{fmt(bo['lo'])}, {fmt(bo['hi'])}] |")
    lines += ["", "## Variance decomposition (descriptive, no intervals)", "",
              "One-way random-effects ANOVA of the run scores, exam as the group, method of moments. "
              "Between-exam variance: raw estimate (MS_B - MS_W) / R, negative values kept. "
              "SD n/a where the raw estimate is negative.", "",
              "| Model | Mean (pp) | Between-exam var., raw (pp²) | Between-exam SD (pp) "
              "| Within-exam (run) var. (pp²) | Within-exam (run) SD (pp) | SS_B | MS_B | SS_W | MS_W |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for ms in groups:
        for m in order(result, ms):
            a = result["models"][m]["anova"]
            lines.append(f"| {m} | {fmt(a['mean'])} | {fmt(a['var_exam_raw'])} | {fmt(a['sd_exam'])} "
                         f"| {fmt(a['var_run'])} | {fmt(a['sd_run'])} | {fmt(a['ss_between'])} "
                         f"| {fmt(a['ms_between'])} | {fmt(a['ss_within'])} | {fmt(a['ms_within'])} |")
    return "\n".join(lines) + "\n"


def latex_variance(result: dict, groups: list[list[str]]) -> str:
    """Rows of the appendix table tab:variance (the report holds caption and header)."""
    rows = []
    for i, ms in enumerate(groups):
        if i:
            rows.append(r"\midrule")
        for m in order(result, ms):
            a = result["models"][m]["anova"]
            var_b = f"${a['var_exam_raw']:.1f}$" if a["var_exam_raw"] >= 0 else f"$-{-a['var_exam_raw']:.1f}$"
            rows.append(f"{NAMES.get(m, m)} & {a['mean']:.1f} & {var_b} & {fmt(a['sd_exam']).replace('n/a', '--')} "
                        f"& {a['var_run']:.1f} & {a['sd_run']:.1f} \\\\")
    return "% Made by python3 -m baseline.stats. Do not edit by hand.\n" + "\n".join(rows) + "\n"


def latex_bootstrap(result: dict, groups: list[list[str]]) -> str:
    """Rows of the appendix table tab:bootstrap."""
    rows = []
    for i, ms in enumerate(groups):
        if i:
            rows.append(r"\midrule")
        for m in order(result, ms):
            t, bo = result["models"][m]["t_interval"], result["models"][m]["bootstrap"]
            rows.append(f"{NAMES.get(m, m)} & {t['mean']:.1f} & {t['sd_exam_means']:.1f} "
                        f"& [{t['lo']:.1f}, {t['hi']:.1f}] & [{bo['lo']:.1f}, {bo['hi']:.1f}] \\\\")
    return "% Made by python3 -m baseline.stats. Do not edit by hand.\n" + "\n".join(rows) + "\n"


def to_json(result: dict) -> str:
    return json.dumps(result, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))


def main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grades", type=Path, nargs="+", default=[exams.GRADES, ENSEMBLE_GRADES],
                   help="grade folders; each is one group of rows in the tables")
    p.add_argument("--seed", type=int, default=SEED, help=f"bootstrap seed (default {SEED})")
    p.add_argument("--boot", type=int, default=N_BOOT, help=f"bootstrap replicates (default {N_BOOT})")
    p.add_argument("--out", type=Path, default=OUT_DIR, help="folder for stats.json and stats.md")
    p.add_argument("--tables", type=Path, default=TABLE_DIR, help="folder for the LaTeX table rows")
    a = p.parse_args(argv)
    if a.boot < 1:
        p.error("--boot must be at least 1")

    runs, groups = {}, []
    for root in a.grades:
        r = run_scores(root)
        if set(r) & set(runs):
            raise ValueError(f"model names in {root} repeat names of an earlier folder")
        runs.update(r)
        groups.append(sorted(r))
    result = analyse(runs, n_boot=a.boot, seed=a.seed)

    a.out.mkdir(parents=True, exist_ok=True)
    a.tables.mkdir(parents=True, exist_ok=True)
    (a.out / "stats.json").write_text(to_json(result))
    (a.out / "stats.md").write_text(markdown(result, groups))
    (a.tables / "variance.tex").write_text(latex_variance(result, groups))
    (a.tables / "bootstrap.tex").write_text(latex_bootstrap(result, groups))
    print(markdown(result, groups))
    print(f"wrote stats.json and stats.md to {a.out}, variance.tex and bootstrap.tex to {a.tables}")


if __name__ == "__main__":
    main(sys.argv[1:])
