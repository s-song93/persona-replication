"""The report's baselines, and the tables and paired intervals printed by scripts/report_numbers.py."""
import pandas as pd

from .conftest import requires_data
from .test_runconfig import _load_script


def test_mean_ci():
    rn = _load_script("report_numbers")
    assert rn.mean_ci([0.0, 0.0, 0.0]) == "+0.000 [+0.000, +0.000]"
    assert rn.mean_ci([1.0, 2.0, 3.0]) == "+2.000 [-0.484, +4.484]"


def test_persona_table(tmp_path, capsys):
    rn = _load_script("report_numbers")
    rows = [(pid, task, cond, acc) for pid in (1, 2, 3) for task, shift in (("a", 0.0), ("b", 0.2))
            for cond, acc in (("own", 0.6 + shift), ("random", 0.5 + shift), ("contrast", 0.4 + shift), ("none", 0.1 * pid + shift))]
    (tmp_path / "mech").mkdir()
    pd.DataFrame(rows, columns=["pid", "task", "condition", "accuracy"]).to_csv(tmp_path / "mech" / "records.csv", index=False)
    table, people = rn.persona_table(tmp_path)
    assert list(table.index) == ["a", "b", "average"] and people.shape == (3, 4)
    assert table.loc["average"].round(3).to_dict() == {"own": 0.7, "random": 0.6, "contrast": 0.5, "none": 0.3}
    rn.persona([tmp_path])
    out = capsys.readouterr().out
    assert "own minus stranger     +0.100 [+0.100, +0.100]" in out and "own minus none         +0.400 [+0.152, +0.648]" in out


@requires_data
def test_baselines_match_the_report():
    rn = _load_script("report_numbers")
    got = {name: round(res.summary()["accuracy"], 3) for name, res in rn.baseline_results().items()}
    assert got == {"GPT-4.1-mini (released answers)": 0.717, "Median of other participants": 0.755,
                   "Another participant's answer": 0.674, "Random answers": 0.592, "Human test-retest": 0.817}
