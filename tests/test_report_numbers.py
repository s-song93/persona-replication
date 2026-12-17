"""The report's baselines, and the paired interval printed by scripts/report_numbers.py."""
from .conftest import requires_data
from .test_runconfig import _load_script


def test_mean_ci():
    rn = _load_script("report_numbers")
    assert rn.mean_ci([0.0, 0.0, 0.0]) == "+0.000 [+0.000, +0.000]"
    assert rn.mean_ci([1.0, 2.0, 3.0]) == "+2.000 [-0.484, +4.484]"


@requires_data
def test_baselines_match_the_report():
    rn = _load_script("report_numbers")
    got = {name: round(res.summary()["accuracy"], 3) for name, res in rn.baseline_results().items()}
    assert got == {"GPT-4.1-mini (released answers)": 0.717, "Median of other participants": 0.755,
                   "Another participant's answer": 0.674, "Random answers": 0.592, "Human test-retest": 0.817}
