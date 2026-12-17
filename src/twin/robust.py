"""Experiment 2 (robustness) analysis: accuracy change and consistency of perturbed predictions.

The unperturbed prompt is run twice: in the Experiment 1 prediction run (the *baseline*) and as
the ``full`` condition of the robustness run (the *repeat*). In thinking mode (T = 1.0) the
two runs differ, so each one alone is a noisy reference. By default both are references:

* accuracy          : the paper's respondent-level accuracy against wave 1-3 answers
* baseline_accuracy : mean accuracy of the two unperturbed runs (for ``full``: the baseline's)
* d_accuracy        : accuracy minus baseline_accuracy (paired). For ``full`` this is the
                      repeat minus the baseline, the run-to-run difference
* consistency       : mean agreement of the perturbed prediction with each unperturbed run,
                      same formula as accuracy with that prediction in place of the truth
* consistency_floor : agreement of the two unperturbed runs; below 1 without any perturbation
* consistency_drop  : consistency_floor minus consistency (paired; the perturbation effect)

For a perturbation that changes nothing, d_accuracy and consistency_drop are zero on average.
With ``two_reference=False`` the baseline alone is the reference (consistency against it,
d_accuracy against its accuracy), and the repeat only sets the floor. Without a repeat there
is no floor.

All quantities use the same cells: those with a wave 1-3 and a wave 4 answer.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from . import parse, perturb, score


def prediction_frame(records: Dict[str, Dict[str, Any]], index: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    ok = [(r["meta"]["pid"], r["answers"]) for r in records.values() if r.get("ok") and r.get("answers")]
    return parse.predictions_frame(ok, index)


def condition_fields(condition: str) -> Dict[str, Any]:
    hit = perturb.parse_condition(condition)
    if hit is None:
        return {"perturbation": condition, "kind": condition, "severity": 0.0, "seed": 0}
    spec, seed = hit
    return {"perturbation": spec.name, "kind": spec.kind, "severity": float(spec.severity), "seed": seed}


def long_table(preds: Dict[str, pd.DataFrame], baseline: pd.DataFrame, w13: pd.DataFrame, w4: pd.DataFrame,
               model: str, decoding: str, n_changed: Optional[Dict[Tuple[str, int], int]] = None,
               two_reference: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(per persona x condition, per task x condition). ``preds``: condition -> prediction
    frame; ``preds["full"]``, if present, is an independent repeat of the baseline prompt."""
    sc = score.Scorer(w13)
    masks = [w13, w4]
    base_acc = sc.score(baseline, masks=masks).respondent
    repeat = preds.get("full")
    floor_res = sc.consistency(repeat, baseline, masks=masks) if repeat is not None else None
    floor = floor_res.respondent if floor_res is not None else None
    refs = [baseline]
    ref_acc = base_acc
    if repeat is not None and two_reference:
        refs.append(repeat)
        ref_acc = (base_acc + sc.score(repeat, masks=masks).respondent) / 2
    rows, tasks = [], []
    for cond, pred in sorted(preds.items()):
        acc = sc.score(pred, masks=masks)
        if cond == "full" and floor_res is not None:
            con, con_task, reference = floor, floor_res.task_accuracy(), base_acc
        else:
            cons = [sc.consistency(pred, r, masks=masks) for r in refs]
            con = sum(c.respondent for c in cons) / len(cons)
            con_task = sum(c.task_accuracy() for c in cons) / len(cons)
            reference = ref_acc
        df = pd.DataFrame({"accuracy": acc.respondent, "baseline_accuracy": reference, "consistency": con})
        df = df.dropna(subset=["accuracy", "baseline_accuracy", "consistency"])
        df["d_accuracy"] = df["accuracy"] - df["baseline_accuracy"]
        df["consistency_floor"] = floor.reindex(df.index) if floor is not None else np.nan
        df["consistency_drop"] = df["consistency_floor"] - df["consistency"]
        df.index.name = "pid"
        df = df.reset_index().assign(model=model, decoding=decoding, condition=cond, **condition_fields(cond))
        if n_changed:
            df["n_changed"] = [n_changed.get((cond, int(p))) for p in df["pid"]]
        rows.append(df)
        t = pd.DataFrame({"accuracy": acc.task_accuracy(), "consistency": con_task})
        t.index.name = "task"
        tasks.append(t.reset_index().assign(model=model, decoding=decoding, condition=cond, **condition_fields(cond)))
    return pd.concat(rows, ignore_index=True), pd.concat(tasks, ignore_index=True)


SUMMARY_VALUES = ("accuracy", "d_accuracy", "consistency", "consistency_drop")
EFFECT_VALUES = ("d_accuracy", "consistency_drop")      # tested against zero
KEYS = ["model", "decoding", "kind", "perturbation", "severity"]
DOSE_KINDS = ("remove", "random", "flip")


def mean_test(values: Sequence[float]) -> Dict[str, float]:
    """Mean, 95 % t interval and two-sided p for mean = 0 (NaN p when the SE is 0)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    mean, se, lo, hi = score.summary_ci(arr)
    p = float(2 * student_t.sf(abs(mean / se), len(arr) - 1)) if se and se > 0 else np.nan
    return {"mean": mean, "lo": lo, "hi": hi, "p": p}


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-adjusted p values; NaN entries stay NaN and do not count as tests."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    running = 0.0
    for rank, i in enumerate(ok[np.argsort(p[ok], kind="stable")]):
        running = max(running, min(1.0, (len(ok) - rank) * p[i]))
        out[i] = running
    return out


def _summary_rows(per_pid: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    out = []
    for key, g in per_pid.groupby(list(keys)):
        row = dict(zip(keys, key), n_personas=int(g["pid"].nunique()))
        for v in SUMMARY_VALUES:
            r = mean_test(g[v].values)
            row.update({v: r["mean"], f"{v}_lo": r["lo"], f"{v}_hi": r["hi"]})
            if v in EFFECT_VALUES:
                row[f"{v}_p"] = r["p"]
        out.append(row)
    return pd.DataFrame(out)


def per_persona(long: pd.DataFrame) -> pd.DataFrame:
    """Seeds averaged within model x perturbation x persona."""
    return long.groupby(KEYS + ["pid"], as_index=False)[list(SUMMARY_VALUES)].mean()


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    """Mean, 95 % CI and p (effects only) per model x perturbation. Seeds are averaged within
    persona first, so the CI is over personas, not over persona x seed cells."""
    return _summary_rows(per_persona(long), KEYS).sort_values(
        ["model", "decoding", "kind", "severity"]).reset_index(drop=True)


def _pooled_per_persona(long: pd.DataFrame, models: Sequence[str]) -> Tuple[pd.DataFrame, str]:
    """Per-persona values averaged over ``models``, on the personas every model has."""
    missing = sorted(set(models) - set(long["model"]))
    if missing:
        raise ValueError(f"models {missing} are not in the long table")
    per = per_persona(long[long["model"].isin(models)])
    common = set.intersection(*(set(g["pid"]) for _, g in per.groupby("model")))
    if not common:
        raise ValueError(f"models {list(models)} share no personas")
    per = per[per["pid"].isin(common)]
    counts = per.groupby(KEYS[1:] + ["pid"])["model"].nunique()
    if (counts != len(models)).any():
        raise ValueError("some perturbations are missing for some of the pooled models")
    return per, "pooled:" + "+".join(models)


def pooled_summary(long: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Like ``summarize``, with the values first averaged within persona over ``models``
    (the CI is over personas, so it accounts for the same personas appearing in every model)."""
    per, name = _pooled_per_persona(long, models)
    pooled = per.groupby(KEYS[1:] + ["pid"], as_index=False)[list(SUMMARY_VALUES)].mean().assign(model=name)
    return _summary_rows(pooled, KEYS).sort_values(["decoding", "kind", "severity"]).reset_index(drop=True)


def add_holm(summary: pd.DataFrame) -> pd.DataFrame:
    """Holm over the per-model perturbation rows of ``summary`` (not ``full``, not pooled
    rows), separately for each effect value; other rows get NaN."""
    out = summary.copy()
    tested = (out["kind"] != "full") & ~out["model"].astype(str).str.startswith("pooled:")
    for v in EFFECT_VALUES:
        out[f"{v}_holm"] = np.nan
        out.loc[tested, f"{v}_holm"] = holm(out.loc[tested, f"{v}_p"].values)
    return out


def dose_slopes(long: pd.DataFrame, models: Sequence[str],
                values: Sequence[str] = EFFECT_VALUES) -> pd.DataFrame:
    """Dose-response: per persona, the least-squares slope of a value on the share of items
    changed (in units of 10 %), for remove / random / flip. One row per model and one for
    the slopes averaged within persona over ``models``; mean, 95 % CI and p over personas."""
    per = per_persona(long[long["kind"].isin(DOSE_KINDS)])
    per = per.assign(dose=per["severity"] * 10)
    rows = []
    pooled_per, pooled_name = _pooled_per_persona(long[long["kind"].isin(DOSE_KINDS)], models) if models else (None, None)
    for v in values:
        def slopes(frame: pd.DataFrame) -> pd.DataFrame:
            out = []
            for (m, d, k, pid), g in frame.groupby(["model", "decoding", "kind", "pid"]):
                if g["dose"].nunique() > 1:
                    out.append({"model": m, "decoding": d, "kind": k, "pid": pid,
                                "slope": float(np.polyfit(g["dose"], g[v], 1)[0])})
            return pd.DataFrame(out)
        s = slopes(per)
        if s.empty:
            continue
        for (m, d, k), g in s.groupby(["model", "decoding", "kind"]):
            rows.append({"model": m, "decoding": d, "kind": k, "value": v, "n_personas": len(g),
                         **{f"slope_{a}": b for a, b in mean_test(g["slope"].values).items()}})
        if pooled_per is not None:
            ps = slopes(pooled_per.assign(dose=pooled_per["severity"] * 10))
            ps = ps.groupby(["decoding", "kind", "pid"], as_index=False)["slope"].mean()
            for (d, k), g in ps.groupby(["decoding", "kind"]):
                rows.append({"model": pooled_name, "decoding": d, "kind": k, "value": v, "n_personas": len(g),
                             **{f"slope_{a}": b for a, b in mean_test(g["slope"].values).items()}})
    return pd.DataFrame(rows)
