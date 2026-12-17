"""Gate: the scorer must reproduce the published Twin-2K-500 benchmark numbers.

Published (LLM_simulation_results/.../Text Persona - GPT4.1-mini/mad_accuracy_summary.xlsx):
respondent-level task accuracy: test-retest 0.817, GPT-4.1-mini 0.717, random 0.592;
column-level: 0.827 / 0.720 / 0.566; per-task values below.
"""
import numpy as np
import pandas as pd
import pytest

from twin import data, score
from .conftest import requires_data

PUBLISHED_TASKS = {  # task: (retest, gpt-4.1-mini, random)
    "Allais": (0.741, 0.563, 0.499),
    "WTA/WTP-Thaler": (0.892, 0.797, 0.610),
    "absolute vs. relative savings": (0.792, 0.649, 0.504),
    "anchoring and adjustment": (0.842, 0.630, 0.633),
    "base rate": (0.835, 0.793, 0.672),
    "conjunction problem (Linda)": (0.824, 0.761, 0.652),
    "denominator neglect": (0.722, 0.574, 0.505),
    "false consensus": (0.861, 0.744, 0.642),
    "framing problem": (0.803, 0.701, 0.638),
    "less is more": (0.831, 0.757, 0.591),
    "myside": (0.846, 0.766, 0.621),
    "non-separability of risks and benefits": (0.863, 0.803, 0.627),
    "omission": (0.806, 0.715, 0.601),
    "outcome bias": (0.863, 0.845, 0.626),
    "pricing": (0.839, 0.671, 0.500),
    "prob matching vs. max": (0.744, 0.762, 0.504),
    "sunk cost fallacy": (0.788, 0.662, 0.634),
}


@pytest.fixture(scope="module")
def results(truth_frames):
    w13, w4 = truth_frames
    llm = data.load_gpt41mini_predictions()
    sc = score.Scorer(w13)
    return {
        "scorer": sc,
        "w4": w4,
        "llm": llm,
        "retest": sc.score(w4, masks=[llm]),
        "llm_res": sc.score(llm, masks=[w4]),
        "random": sc.score_random(seed=0, masks=[w4, llm]),
    }


@requires_data
def test_headline_numbers(results):
    r = results["retest"].summary()
    l = results["llm_res"].summary()
    rnd = results["random"].summary()
    assert abs(r["accuracy"] - 0.817) <= 0.005
    assert abs(l["accuracy"] - 0.717) <= 0.005
    assert abs(rnd["accuracy"] - 0.592) <= 0.010  # different RNG stream than the original
    for s in (r, l, rnd):
        assert s["n_respondents"] == 2058
        assert s["min_tasks_used"] == 17 and s["max_tasks_used"] == 17
    assert abs(r["column_level_accuracy"] - 0.827) <= 0.005
    assert abs(l["column_level_accuracy"] - 0.720) <= 0.005


@requires_data
def test_per_task_numbers(results):
    retest = results["retest"].task_accuracy()
    llm = results["llm_res"].task_accuracy()
    rnd = results["random"].task_accuracy()
    assert set(retest.index) == set(PUBLISHED_TASKS) == set(score.TASK_ORDER)
    for task, (pr, pl, prand) in PUBLISHED_TASKS.items():
        assert abs(retest[task] - pr) <= 0.005, task
        assert abs(llm[task] - pl) <= 0.005, task
        assert abs(rnd[task] - prand) <= 0.03, task


@requires_data
def test_confidence_intervals_match(results):
    s = results["retest"].summary()
    assert abs(s["ci_low"] - 0.814) <= 0.002 and abs(s["ci_high"] - 0.820) <= 0.002
    s = results["llm_res"].summary()
    assert abs(s["ci_low"] - 0.714) <= 0.002 and abs(s["ci_high"] - 0.720) <= 0.002


@requires_data
def test_decile_thresholds_from_pooled_wave13(results):
    thr = results["scorer"].thresholds
    assert set(thr) == {"QID164_GROUP", "QID168_GROUP"}
    assert all(len(v) == 9 and np.all(np.diff(v) >= 0) for v in thr.values())


@requires_data
def test_consistency_of_identical_predictions_is_one(results):
    sc, w4 = results["scorer"], results["w4"]
    res = sc.consistency(w4, w4)
    assert np.allclose(res.respondent.values, 1.0)
    assert res.summary()["n_respondents"] == 2058


@requires_data
def test_masks_change_validity_but_not_formula(results):
    sc, w4 = results["scorer"], results["w4"]
    unmasked = sc.score(w4)
    masked = results["retest"]
    assert unmasked.cells.notna().sum().sum() >= masked.cells.notna().sum().sum()
    # the random baseline is masked to the truth
    rb = sc.random_baseline(seed=1, like=w4)
    assert rb.notna().sum().sum() == sc.prepare(w4).notna().sum().sum()


def test_assign_decile_boundaries():
    thr = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    assert score.assign_decile(10, thr) == 1
    assert score.assign_decile(10.5, thr) == 2
    assert score.assign_decile(95, thr) == 10
    assert np.isnan(score.assign_decile(np.nan, thr))


def test_tables_are_consistent():
    assert len(score.COLUMN_RANGES) == 122
    assert set(score.COLUMN_RANGES) == set(score.COLUMN_TASK)
    assert len(set(score.COLUMN_TASK.values())) == 17
    for c in score.ANCHOR_COLUMNS:
        assert score.COLUMN_RANGES[c] == (1, 10)
    assert score.COLUMN_RANGES["QID181_TEXT"] == (0, 20)


def test_synthetic_scoring():
    truth = pd.DataFrame({"QID192": [1, 2, 1], "QID193": [np.nan, np.nan, 2], "QID181_TEXT": ["5", "10", np.nan]},
                         index=pd.Index([1, 2, 3], name="pid"))
    pred = pd.DataFrame({"QID192": [1, 1, 2], "QID181_TEXT": [5, 20, 3]}, index=pd.Index([1, 2, 3], name="pid"))
    res = score.score_predictions(pred, truth)
    # respondent 1: Allais exact (1.0), sunk cost exact (1.0) -> 1.0
    # respondent 2: Allais off by 1 of range 1 (0.0), sunk cost |20-10|/20 = 0.5 -> acc 0.5 -> mean 0.25
    # respondent 3: Allais 0.0 only (QID193 not predicted; sunk cost truth missing) -> 0.0
    assert np.allclose(res.respondent.loc[[1, 2, 3]].values, [1.0, 0.25, 0.0])
    assert res.n_tasks_used.loc[3] == 1
    assert set(res.task_level["task"]) == {"Allais", "sunk cost fallacy"}
