import json
import math
from pathlib import Path

import numpy as np
import pytest

from baseline import stats
from baseline.score import exam_percent


# ---------------------------------------------------------------- weighted exam score

def test_exam_percent_nonuniform_weights():
    minutes = {1: 10, 2: 30, 3: 60}  # P_max = 10 * 100
    assert exam_percent({1: 10, 2: 5, 3: 0}, minutes) == pytest.approx(100 * (100 + 150) / 1000)
    # weights enter once: doubling every weight leaves the percent unchanged
    assert exam_percent({1: 10, 2: 5, 3: 0}, {k: 2 * w for k, w in minutes.items()}) == pytest.approx(25.0)


@pytest.mark.parametrize("minutes", [{1: 30, 2: 30, 3: 40}, {n: w for n, w in enumerate([24, 24, 21, 21, 60, 30], 1)},
                                     {n: 5 * n for n in range(1, 13)}])
def test_exam_percent_all_or_nothing_for_any_number_of_tasks(minutes):
    assert exam_percent({t: 10 for t in minutes}, minutes) == pytest.approx(100.0)
    assert exam_percent({t: 0 for t in minutes}, minutes) == 0.0
    assert exam_percent({}, minutes) == 0.0  # ungraded tasks count as 0


def test_exam_percent_ignores_grades_of_unknown_tasks():
    assert exam_percent({1: 10, 99: 10}, {1: 1, 2: 1}) == pytest.approx(50.0)


# ---------------------------------------------------------------- data and aggregation

def write_grades(root: Path, exam: str, model: str, run: int, scores: dict) -> None:
    d = root / exam
    d.mkdir(parents=True, exist_ok=True)
    tasks = {str(n): {"score": s, "garbage": False, "reason": "secret"} for n, s in scores.items()}
    (d / f"{model}_run-{run}.json").write_text(json.dumps({"model": model, "run": run, "tasks": tasks}))


def test_run_scores_and_score_array(tmp_path: Path):
    minutes = {"e1": {1: 1, 2: 3}, "e2": {1: 1, 2: 1, 3: 1, 4: 1}}
    for r, (a, b) in enumerate([(10, 0), (0, 10), (10, 10)], 1):
        write_grades(tmp_path, "e1", "m", r, {1: a, 2: b})
        write_grades(tmp_path, "e2", "m", r, {1: a, 2: b})
    runs = stats.run_scores(tmp_path, minutes_of=minutes.__getitem__)
    models, exams, s = stats.score_array(runs)
    assert (models, exams, s.shape) == (["m"], ["e1", "e2"], (1, 2, 3))
    assert s[0, 0].tolist() == pytest.approx([25.0, 75.0, 100.0])
    assert s[0, 1].tolist() == pytest.approx([25.0, 25.0, 50.0])
    assert stats.exam_means(s)[0].tolist() == pytest.approx([200 / 3, 100 / 3])


def test_score_array_rejects_unbalanced_runs():
    with pytest.raises(ValueError):
        stats.score_array({"m": {"e1": {1: 0.0, 2: 0.0}, "e2": {1: 0.0}}})
    with pytest.raises(ValueError):
        stats.score_array({"a": {"e1": {1: 0.0}}, "b": {"e2": {1: 0.0}}})


# ---------------------------------------------------------------- Student t interval

@pytest.mark.parametrize("df, q", [(1, 12.706204736174698), (2, 4.302652729749464), (5, 2.570581835636314),
                                   (15, 2.131449545559323), (30, 2.042272456301238)])
def test_t_quantile_matches_tables(df, q):
    assert stats.t_quantile(0.975, df) == pytest.approx(q, abs=1e-9)
    assert stats.t_quantile(0.025, df) == pytest.approx(-q, abs=1e-9)


def test_t_cdf_symmetric_and_bounded():
    assert stats.t_cdf(0, 7) == 0.5
    assert stats.t_cdf(1.3, 8) + stats.t_cdf(-1.3, 8) == pytest.approx(1.0)


def test_t_interval_uses_exams_as_sample_size():
    means = np.arange(16, dtype=float)  # 16 exam means
    ci = stats.t_interval(means)
    sd = math.sqrt(((means - 7.5) ** 2).sum() / 15)
    half = 2.131449545559323 * sd / 4
    assert (ci["mean"], ci["df"], ci["n_exams"]) == (7.5, 15, 16)
    assert ci["sd_exam_means"] == pytest.approx(sd)
    assert (ci["lo"], ci["hi"]) == pytest.approx((7.5 - half, 7.5 + half))


def test_t_interval_is_not_clipped():
    ci = stats.t_interval(np.array([0.0, 0.0, 0.0, 30.0]))
    assert ci["lo"] < 0


# ---------------------------------------------------------------- ANOVA

def test_anova_sums_of_squares_by_hand():
    s = np.array([[1.0, 2.0, 3.0], [4.0, 6.0, 8.0], [0.0, 0.0, 3.0]])  # exam means 2, 6, 1; grand mean 3
    a = stats.anova(s)
    ss_w = (1 + 0 + 1) + (4 + 0 + 4) + (1 + 1 + 4)
    ss_b = 3 * ((2 - 3) ** 2 + (6 - 3) ** 2 + (1 - 3) ** 2)
    assert (a["ss_within"], a["df_within"], a["ss_between"], a["df_between"]) == (ss_w, 6, ss_b, 2)
    assert a["ms_within"] == pytest.approx(ss_w / 6)
    assert a["ms_between"] == pytest.approx(ss_b / 2)
    assert a["var_run"] == pytest.approx(ss_w / 6)
    assert a["var_exam_raw"] == pytest.approx((ss_b / 2 - ss_w / 6) / 3)
    assert a["sd_exam"] == pytest.approx(math.sqrt(a["var_exam_raw"]))
    assert a["sd_run"] == pytest.approx(math.sqrt(ss_w / 6))
    assert a["var_exam_negative"] is False


def test_anova_ss_add_up_to_total():
    s = np.random.default_rng(1).normal(50, 10, size=(16, 3))
    a = stats.anova(s)
    assert a["ss_within"] + a["ss_between"] == pytest.approx(((s - s.mean()) ** 2).sum())


def test_anova_keeps_negative_between_exam_estimate():
    s = np.array([[0.0, 10.0, 5.0], [10.0, 0.0, 5.0], [5.0, 0.0, 10.0]])  # equal exam means, noisy runs
    a = stats.anova(s)
    assert a["ms_between"] == 0.0
    assert a["var_exam_raw"] == pytest.approx(-a["ms_within"] / 3)
    assert a["var_exam_raw"] < 0 and a["var_exam_negative"] is True
    assert a["sd_exam"] is None  # no square root of a negative estimate, no absolute value
    assert a["var_exam_zero"] == 0.0


# ---------------------------------------------------------------- cluster bootstrap

def test_bootstrap_is_reproducible_and_seed_configurable():
    s = np.random.default_rng(0).uniform(0, 100, size=(2, 16, 3))
    a, b = stats.cluster_bootstrap(s, n_boot=500, seed=3), stats.cluster_bootstrap(s, n_boot=500, seed=3)
    c = stats.cluster_bootstrap(s, n_boot=500, seed=4)
    assert np.array_equal(a["replicates"], b["replicates"])
    assert not np.array_equal(a["replicates"], c["replicates"])


def test_bootstrap_resamples_exams_with_repeats_and_pairs_models():
    e = 16
    means = np.arange(e, dtype=float)
    s = np.stack([np.repeat(means[:, None], 3, axis=1), np.repeat(2 * means[:, None], 3, axis=1)])
    out = stats.cluster_bootstrap(s, n_boot=200, seed=5)
    idx = stats.bootstrap_indices(e, 200, 5)
    assert any(len(set(row)) < e for row in idx)  # repeats occur and are not removed
    expected = means[idx].mean(axis=1)  # duplicates count as separate clusters
    assert out["replicates"][0] == pytest.approx(expected)
    assert out["replicates"][1] == pytest.approx(2 * expected)  # same exams for both models


def test_bootstrap_aggregates_runs_like_primary_analysis():
    s = np.zeros((1, 16, 3))
    s[0, :, 0] = 30.0  # exam mean 10 everywhere
    out = stats.cluster_bootstrap(s, n_boot=100, seed=0)
    assert out["replicates"] == pytest.approx(10.0)
    assert (out["lo"][0], out["hi"][0]) == pytest.approx((10.0, 10.0))


def test_bootstrap_percentile_interval():
    s = np.random.default_rng(2).uniform(0, 100, size=(1, 16, 3))
    out = stats.cluster_bootstrap(s, n_boot=2000, seed=9)
    assert out["lo"][0] == pytest.approx(np.percentile(out["replicates"][0], 2.5))
    assert out["hi"][0] == pytest.approx(np.percentile(out["replicates"][0], 97.5))


# ---------------------------------------------------------------- whole analysis

def test_analyse_and_outputs(tmp_path: Path):
    minutes = {f"e{i}": {1: 1, 2: 2} for i in range(4)}
    for i in range(4):
        for r in (1, 2, 3):
            write_grades(tmp_path / "g", f"e{i}", "good", r, {1: 10, 2: (i + r) % 11})
            write_grades(tmp_path / "g", f"e{i}", "bad", r, {1: 0, 2: r})
    runs = stats.run_scores(tmp_path / "g", minutes_of=minutes.__getitem__)
    res = stats.analyse(runs, n_boot=300, seed=1)
    good = res["models"]["good"]
    assert good["t_interval"]["df"] == 3
    assert good["t_interval"]["mean"] == pytest.approx(good["anova"]["mean"])
    assert good["t_interval"]["mean"] == pytest.approx(np.mean(list(good["exam_means"].values())))
    assert res["bootstrap"] == {"seed": 1, "n_boot": 300, "resampling_unit": "exam", "interval": "percentile"}
    # the "bad" model has the same exam means on every exam: between-exam estimate is negative
    assert res["models"]["bad"]["anova"]["var_exam_negative"] is True
    tex = stats.latex_variance(res, [["bad", "good"]])
    assert "--" in tex and "$-" in tex
    md = stats.markdown(res, [["bad", "good"]])
    assert "secret" not in md + tex + stats.to_json(res)
    d = stats.paired_difference(res, "good", "bad")
    assert d["mean"] == pytest.approx(good["t_interval"]["mean"] - res["models"]["bad"]["t_interval"]["mean"])
