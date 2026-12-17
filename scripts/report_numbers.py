#!/usr/bin/env python3
"""Numbers in the report that the other scripts do not print.

    python scripts/report_numbers.py baselines
    python scripts/report_numbers.py accuracy $TWIN_RESULTS_DIR/summary/predict_9b [...]
    python scripts/report_numbers.py persona $TWIN_RESULTS_DIR/runs/observe_27b [...]
    python scripts/report_numbers.py mech $TWIN_RESULTS_DIR/runs/ablate_patch_27b [...]

baselines  accuracy of GPT-4.1-mini (released answers), the median of the other participants, another
           participant's answer, random answers, and human test-retest. Needs only the dataset.
accuracy   mean accuracy per condition, and the paired differences "full minus none" and "full minus
           demographics" with 95 % confidence intervals. Takes folders written by score_run.py.
persona    accuracy in the single-question tests with the own persona, a random stranger's, a contrasting
           one and none, per task and on average, and the average differences with paired 95 %
           confidence intervals. Takes observation run folders.
mech       share of no-persona answers and gap closed, for the selected components and the control sets
           (mean, with the lowest and highest set in brackets). Takes ablation run folders; the
           observation run they used must be in the same runs/ folder.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def mean_ci(x) -> str:
    """Mean with a t-based 95 % interval."""
    from scipy import stats
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+.3f} [{x.mean() - half:+.3f}, {x.mean() + half:+.3f}]"


def baseline_results(seed: int = 0):
    """Name -> ScoreResult for the predictors that use no model run of this project."""
    from twin import data, score
    wave4 = data.load_wave4_responses()
    scorer = score.Scorer(data.load_wave13_responses())
    truth, rng = scorer.truth, np.random.default_rng(seed)
    median, other = truth * np.nan, truth * np.nan
    for col in truth.columns:                          # one column = one version of a question
        v = truth[col].dropna()
        n, a = len(v), v.to_numpy(float)
        if n < 3:
            continue
        median.loc[v.index, col] = [np.median(np.delete(a, i)) for i in range(n)]      # everyone else's median
        k = rng.integers(0, n - 1, size=n)                                             # one random other person
        other.loc[v.index, col] = a[np.where(k < np.arange(n), k, k + 1)]
    return {"GPT-4.1-mini (released answers)": scorer.score(data.load_gpt41mini_predictions(), masks=[wave4]),
            "Median of other participants": scorer.score(median, masks=[wave4], prepared=True),
            "Another participant's answer": scorer.score(other, masks=[wave4], prepared=True),
            "Random answers": scorer.score_random(seed=seed, masks=[wave4]),
            "Human test-retest": scorer.score(wave4, masks=[wave4])}


def baselines() -> None:
    for name, res in baseline_results().items():
        print(f"{name:34s} {res.summary()['accuracy']:.3f}")


def accuracy(folders) -> None:
    for folder in folders:
        acc = {c: pd.read_csv(folder / f"thinking.{c}" / "respondent.csv", index_col="pid").accuracy
               for c in ("full", "demographics", "none")}
        print(folder.name, {c: round(float(a.mean()), 3) for c, a in acc.items()})
        for other in ("none", "demographics"):
            print(f"   full minus {other:13s}", mean_ci((acc["full"] - acc[other]).dropna()))


PERSONAS = {"own": "own", "random": "stranger", "contrast": "contrast", "none": "none"}      # condition -> label
PERSONA_DIFFERENCES = (("own", "random"), ("own", "none"), ("random", "none"), ("own", "contrast"))


def persona_table(folder: Path):
    """(accuracy per task and on average, accuracy per person) by persona, for one observation run."""
    records = pd.read_csv(folder / "mech" / "records.csv")
    people = records.pivot_table(index="pid", columns="condition", values="accuracy")[list(PERSONAS)]
    table = records.pivot_table(index="task", columns="condition", values="accuracy")[list(PERSONAS)]
    table.loc["average"] = people.mean()
    return table, people


def persona(folders) -> None:
    for folder in folders:
        table, people = persona_table(folder)
        print(f"{folder.name}: {len(people)} people")
        print(table.rename(columns=PERSONAS).rename_axis(index=None, columns=None).to_string(float_format="{:.3f}".format))
        for a, b in PERSONA_DIFFERENCES:
            print(f"   {PERSONAS[a] + ' minus ' + PERSONAS[b]:22s}", mean_ci(people[a] - people[b]))


def mech_table(folder: Path):
    """(share of no-persona answers without intervention, table of per-set values) for one ablation run."""
    from twin import runconfig
    observe = folder.parent / runconfig.load_yaml(folder / "config.yaml")["run"]["mech"]["observe_run"] / "mech"
    records = pd.read_csv(observe / "records.csv")
    with np.load(observe / "arrays.npz") as z:
        probs = z["probs"]
    none = {(r.pid, r.task): probs[i] for i, r in records[records.condition == "none"].iterrows()}
    ablate = pd.read_json(folder / "mech" / "ablate.jsonl", lines=True)
    start = ablate[ablate.name == "unablated"]
    ref = [none[p, t] for p, t in zip(start.pid, start.task)]
    # total variation distance between the own-persona and the no-persona answer distributions
    distance = np.mean([0.5 * np.abs(np.array(p) - q[:len(p)]).sum() for p, q in zip(start.probs, ref)])
    same = float(np.mean([pred == np.nanargmax(q) + 1 for pred, q in zip(start.pred, ref)]))
    pairs = pd.read_csv(folder / "mech" / "ablation_pairs.csv")
    table = pairs.groupby(["k", "name"])[["agree_none", "shift_to_none"]].mean()
    table["gap_closed"] = table["shift_to_none"] / distance
    return same, table


def mech(folders) -> None:
    for folder in folders:
        same, table = mech_table(folder)
        print(f"{folder.name}: no-persona answer without intervention {same:.0%}")
        for k in sorted(table.index.get_level_values("k").unique()):
            sets = table.loc[k]
            sel, ctl = sets.loc["candidate"], sets.drop("candidate")
            cells = [f"{sel[c]:.0%} / {ctl[c].mean():.0%} [{100 * ctl[c].min():.0f}, {100 * ctl[c].max():.0f}]"
                     for c in ("agree_none", "gap_closed")]
            print(f"   size {k:3d}  no-persona answer {cells[0]}   gap closed {cells[1]}   (selected / controls)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", choices=["baselines", "accuracy", "persona", "mech"])
    ap.add_argument("folders", nargs="*", type=Path)
    args = ap.parse_args()
    if args.table == "baselines":
        baselines()
        return 0
    if not args.folders:
        ap.error(f"{args.table} needs at least one folder")
    {"accuracy": accuracy, "persona": persona, "mech": mech}[args.table](args.folders)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
