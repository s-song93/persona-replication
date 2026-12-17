#!/usr/bin/env python3
"""Experiment 2 (robustness), tables across models: per-model rows, a pooled row, Holm correction, dose slopes.

    python scripts/pool_robust.py $TWIN_RESULTS_DIR/summary/robust_*/long.csv --pool 9b,27b,35b_a3b \\
        --out $TWIN_RESULTS_DIR/summary/robust_pooled

Reads the long.csv files written by scripts/analyze_robust.py (one per model) and writes
summary.csv: every model's perturbation means (as in each model's own summary.csv), one
pooled row per perturbation, and Holm-adjusted p values over all per-model perturbation
rows (the ``full`` repeat and pooled rows are not tested); and dose.csv: per persona, the
slope of consistency_drop and d_accuracy on the share of items changed (per 10 %), for
remove / random / flip, per model and pooled. The pooled values are averaged within persona
over the --pool models first (default: all models), on the personas they all have, so the
CI is over personas. No extra packages (scripts/fit_robust.py has the mixed models).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from twin import robust  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("long_csv", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool", help="comma-separated models to pool (default: all)")
    args = ap.parse_args()

    long = pd.concat([pd.read_csv(p) for p in args.long_csv], ignore_index=True)
    models = args.pool.split(",") if args.pool else sorted(long["model"].unique())
    summary = robust.add_holm(pd.concat([robust.summarize(long), robust.pooled_summary(long, models)],
                                        ignore_index=True))
    dose = robust.dose_slopes(long, models)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    dose.to_csv(out / "dose.csv", index=False)

    pd.set_option("display.width", 200)
    for v in robust.EFFECT_VALUES:
        table = summary.pivot_table(index="perturbation", columns="model", values=v, aggfunc="first")
        order = summary.drop_duplicates("perturbation").sort_values(["kind", "severity"])["perturbation"]
        print(f"{v} (Holm-significant per-model cells marked *)")
        marked = table.reindex(order).map(lambda x: f"{x:+.4f}")
        holm = summary.pivot_table(index="perturbation", columns="model", values=f"{v}_holm",
                                   aggfunc="first").reindex(order)
        for m in holm.columns:
            marked.loc[holm[m] < 0.05, m] += "*"
        print(marked.to_string())
        print()
    print("dose slopes per 10 % of items changed")
    print(dose.round(4).to_string(index=False))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
