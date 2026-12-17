#!/usr/bin/env python3
"""Experiment 2 (robustness), tables for one model: accuracy change and consistency under persona perturbations.

    python scripts/analyze_robust.py <robust run dir> --baseline <predict run dir>

Writes long.csv (persona x condition), tasks.csv (task x condition) and summary.csv
(perturbation means with 95 % CIs and p values for the effects). With --baseline there are
two unperturbed runs, the Experiment 1 run and the robust run's own "full" condition, and each
perturbation is compared with both (twin.robust): accuracy against their mean, consistency
as the mean agreement with each, floor as their agreement with each other. --one-reference
uses the Experiment 1 run alone as the reference (the repeat still sets the floor). Without
--baseline, "full" from the robust run is the only reference and no floor is available.
Pool several models and fit the dose slopes with scripts/pool_robust.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from score_run import collect  # noqa: E402

from twin import data, robust, runconfig  # noqa: E402


def model_key(run_dir: Path) -> str:
    cfg = run_dir / "config.yaml"
    return runconfig.load_yaml(cfg)["model"]["key"] if cfg.exists() else run_dir.name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--baseline", help="predict run dir with the 'full' condition (Experiment 1)")
    ap.add_argument("--out", help="output directory (default $TWIN_RESULTS_DIR/summary/<run name>)")
    ap.add_argument("--model", help="model label (default: model.key in the run's config.yaml)")
    ap.add_argument("--one-reference", action="store_true",
                    help="compare with the Experiment 1 run only, not with both unperturbed runs")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out = Path(args.out) if args.out else data.results_dir() / "summary" / run_dir.name
    index = data.holdout_question_index()
    w13, w4 = data.load_wave13_responses(), data.load_wave4_responses()
    model = args.model or model_key(run_dir)
    if args.baseline and model_key(Path(args.baseline)) != model_key(run_dir):
        sys.exit(f"baseline is model {model_key(Path(args.baseline))}, run is {model_key(run_dir)}")
    groups, n = collect([run_dir])
    base_groups = collect([args.baseline])[0] if args.baseline else groups
    longs, tasks = [], []
    for decoding in sorted({d for d, _ in groups}):
        recs = {c: r for (d, c), r in groups.items() if d == decoding}
        if (decoding, "full") not in base_groups:
            sys.exit(f"no 'full' records for decoding {decoding!r} in the baseline")
        preds = {c: robust.prediction_frame(r, index) for c, r in recs.items()}
        preds = {c: p for c, p in preds.items() if len(p)}
        baseline = robust.prediction_frame(base_groups[(decoding, "full")], index)
        if not args.baseline:
            preds.pop("full")
        changed = {(c, int(r["meta"]["pid"])): (r["meta"].get("perturb") or {}).get("n_changed")
                   for c, rr in recs.items() for r in rr.values()}
        lt, tt = robust.long_table(preds, baseline, w13, w4, model, decoding, changed,
                                   two_reference=not args.one_reference)
        longs.append(lt)
        tasks.append(tt)
        for c, r in sorted(recs.items()):
            bad = sum(1 for x in r.values() if not x.get("ok"))
            if bad:
                print(f"warning: {decoding}/{c}: {bad} of {len(r)} records failed and are excluded")
    out.mkdir(parents=True, exist_ok=True)
    long = pd.concat(longs, ignore_index=True)
    summary = robust.summarize(long)
    long.to_csv(out / "long.csv", index=False)
    pd.concat(tasks, ignore_index=True).to_csv(out / "tasks.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    reference = "both" if args.baseline and not args.one_reference else ("baseline" if args.baseline else "full")
    (out / "robust_meta.json").write_text(json.dumps({"run_dir": str(run_dir), "baseline": args.baseline,
                                                      "reference": reference, "model": model, "n_records": n},
                                                     indent=2), encoding="utf-8")
    cols = ["decoding", "perturbation", "n_personas", "accuracy", "d_accuracy", "d_accuracy_p", "consistency",
            "consistency_drop", "consistency_drop_p"]
    print(summary[cols].round(4).to_string(index=False))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
