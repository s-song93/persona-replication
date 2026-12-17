#!/usr/bin/env python3
"""Score run output (JSONL records written by twin.client.run_jobs) against wave 1-3 truth.

    python scripts/score_run.py $TWIN_RESULTS_DIR/runs/<run>            # a run dir: all *.jsonl
    python scripts/score_run.py a.jsonl b.jsonl --out $TWIN_RESULTS_DIR/summary/x

Records are grouped by (decoding, condition) from their meta; each group gets a folder
<out>/<decoding>.<condition>/ with summary.json, task_level.csv, column_level.csv,
respondent.csv and predictions.csv. The headline numbers are printed next to the
published baselines (test-retest 0.817, GPT-4.1-mini 0.717, random 0.592).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from twin import client, data, parse, score  # noqa: E402


def collect(paths):
    groups = collections.defaultdict(dict)
    n_records = 0
    for p in paths:
        p = Path(p)
        files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
        for f in files:
            for rid, rec in client.load_jsonl(f).items():
                n_records += 1
                m = rec.get("meta", {})
                groups[(m.get("decoding", "default"), m.get("condition", "full"))][rid] = rec
    return groups, n_records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="run dir(s) and/or JSONL file(s)")
    ap.add_argument("--out", help="output directory (default: $TWIN_RESULTS_DIR/summary/<first path's name>)")
    ap.add_argument("--pid-key", default="pid", help="meta key holding the persona id")
    ap.add_argument("--no-wave4-mask", action="store_true",
                    help="do not restrict scoring to cells the wave-4 retest also answered (paper rule)")
    ap.add_argument("--seed", type=int, default=0, help="random-baseline seed")
    ap.add_argument("--clip", action="store_true", help="clip normalized differences at 1")
    args = ap.parse_args()

    groups, n_records = collect(args.paths)
    if not groups:
        print("no records found")
        return 1
    out_root = Path(args.out) if args.out else data.results_dir() / "summary" / Path(args.paths[0]).stem
    index = data.holdout_question_index()
    w13 = data.load_wave13_responses()
    w4 = data.load_wave4_responses()
    sc = score.Scorer(w13, clip=args.clip)
    masks = [] if args.no_wave4_mask else [w4]
    print(f"{n_records} records in {len(groups)} group(s)")

    rc = 0
    for (dec, cond), recs in sorted(groups.items()):
        ok = [(r["meta"][args.pid_key], r["answers"]) for r in recs.values() if r.get("ok") and r.get("answers")]
        print(f"\n== {dec} / {cond}: {len(recs)} records, {len(ok)} scorable")
        if not ok:
            rc = 1
            continue
        pred = parse.predictions_frame(ok, index)
        res = sc.score(pred, masks=masks)
        retest = sc.score(w4.reindex(pred.index), masks=[pred] + masks)
        rnd = sc.score_random(seed=args.seed, masks=[pred] + masks)
        out = out_root / f"{dec}.{cond}"
        out.mkdir(parents=True, exist_ok=True)
        summary = {"decoding": dec, "condition": cond, "run": res.summary(), "retest_same_personas": retest.summary(),
                   "random": rnd.summary(), "n_records": len(recs), "n_ok": len(ok),
                   "wave4_mask": not args.no_wave4_mask, "clip": args.clip}
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tl = res.task_level.set_index("task")
        tl["retest_accuracy"] = retest.task_accuracy()
        tl["random_accuracy"] = rnd.task_accuracy()
        tl["normalized_accuracy"] = tl["accuracy"] / tl["retest_accuracy"]
        tl.to_csv(out / "task_level.csv")
        res.column_level.to_csv(out / "column_level.csv", index=False)
        res.respondent.rename("accuracy").to_frame().join(res.n_tasks_used.rename("n_tasks")).to_csv(out / "respondent.csv")
        pred.to_csv(out / "predictions.csv")
        s = summary["run"]
        print(f"accuracy {s['accuracy']:.4f} (95% CI {s['ci_low']:.3f}-{s['ci_high']:.3f}, n={s['n_respondents']}, "
              f"tasks used {s['min_tasks_used']}-{s['max_tasks_used']}); test-retest on these personas "
              f"{summary['retest_same_personas']['accuracy']:.4f}; random {summary['random']['accuracy']:.4f}; "
              f"published GPT-4.1-mini 0.717")
        print(tl[["accuracy", "retest_accuracy", "normalized_accuracy", "random_accuracy", "n_respondents"]].round(3).to_string())
        print(f"written to {out}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
