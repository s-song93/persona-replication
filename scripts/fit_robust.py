#!/usr/bin/env python3
"""Optional mixed-effects regressions for Experiment 2, over the long.csv files of all models.

Not used in the report. Needs an extra package: uv pip install statsmodels

    python scripts/fit_robust.py $TWIN_RESULTS_DIR/summary/robust_*/long.csv \\
        --out $TWIN_RESULTS_DIR/summary/robust_fit

1. condition model : consistency ~ model * perturbation + (1 | persona)
2. dose model      : consistency ~ model * kind * severity + (1 | persona), dose-response
                     kinds only (remove, random, flip), severity in units of 10 % of items
Seeds are averaged within persona x condition first.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("long_csv", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--value", default="consistency", choices=["consistency", "consistency_drop", "d_accuracy"])
    ap.add_argument("--decoding", default="thinking")
    args = ap.parse_args()
    import statsmodels.formula.api as smf

    df = pd.concat([pd.read_csv(p) for p in args.long_csv], ignore_index=True)
    df = df[(df["decoding"] == args.decoding) & (df["kind"] != "full")]
    df = df.groupby(["model", "kind", "perturbation", "severity", "pid"], as_index=False)[args.value].mean().dropna()
    dose = df[df["kind"].isin(["remove", "random", "flip"])].assign(dose=lambda d: d["severity"] * 10)
    n_models = df["model"].nunique()
    prefix = "C(model) * " if n_models > 1 else ""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame, formula in (("condition", df, f"{args.value} ~ {prefix}C(perturbation)"),
                                 ("dose", dose, f"{args.value} ~ {prefix}C(kind) * dose")):
        fit = smf.mixedlm(formula, frame, groups=frame["pid"]).fit(method="lbfgs")
        table = pd.DataFrame({"coef": fit.params, "se": fit.bse, "p": fit.pvalues})
        table.to_csv(out / f"{args.value}_{name}.csv")
        (out / f"{args.value}_{name}.txt").write_text(f"{formula}\nconverged: {fit.converged}\n{fit.summary()}\n")
        print(f"{name}: n={len(frame)} rows, {frame['pid'].nunique()} personas, {n_models} model(s), converged={fit.converged}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
