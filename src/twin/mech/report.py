"""Tables from the observational and ablation outputs (numpy/pandas only)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

METRICS = ("accuracy", "exact", "agree_unablated", "agree_none", "shift_to_none", "valid_mass", "top1_valid")


def layer_table(records: pd.DataFrame, arrays: Dict[str, np.ndarray], fields: Tuple[str, ...]) -> pd.DataFrame:
    """Mean of every per-layer quantity by condition (all personas and tasks)."""
    rows = []
    for cond in records["condition"].unique():
        mask = (records["condition"] == cond).to_numpy()
        means = {f: arrays[f][mask].mean(axis=0) for f in fields}
        for layer in range(len(next(iter(means.values())))):
            rows.append({"condition": cond, "layer": layer, **{f: float(v[layer]) for f, v in means.items()}})
    return pd.DataFrame(rows)


def condition_table(records: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and agreement with the own-persona answer, by condition and task."""
    own = records[records["condition"] == "own"].set_index(["pid", "task"])["pred"].rename("own_pred")
    df = records.join(own, on=["pid", "task"]).assign(agree_own=lambda d: (d["pred"] == d["own_pred"]).astype(float),
                                                      exact=lambda d: (d["pred"] == d["human"]).astype(float))
    cols = ["accuracy", "exact", "agree_own", "valid_mass", "top1_valid"]
    by_task = df.groupby(["condition", "task"])[cols].mean()
    overall = df.groupby("condition")[cols].mean().assign(task="all").set_index("task", append=True)
    return pd.concat([by_task, overall]).reset_index()


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.nansum(np.abs(np.asarray(p, float) - np.asarray(q, float))))


def ablation_pairs(ablated: pd.DataFrame, none_probs: Dict[Tuple[int, str], np.ndarray]) -> pd.DataFrame:
    """One row per persona x task x set with the comparison metrics. ``ablated`` holds columns
    pid, task, k, name, pred, human, accuracy, probs (list), valid_mass, top1_valid, with the
    unablated run as name == "unablated" (k = 0)."""
    base = {(r.pid, r.task): r for r in ablated[ablated["name"] == "unablated"].itertuples()}
    rows: List[Dict] = []
    for r in ablated[ablated["name"] != "unablated"].itertuples():
        b, none = base[(r.pid, r.task)], none_probs[(r.pid, r.task)]
        n = len(r.probs)
        none = np.asarray(none, float)[:n]
        rows.append({"pid": r.pid, "task": r.task, "fold": r.fold, "k": r.k, "name": r.name,
                     "type": "candidate" if r.name == "candidate" else "control",
                     "accuracy": r.accuracy, "exact": float(r.pred == r.human), "agree_unablated": float(r.pred == b.pred),
                     "agree_none": float(r.pred == int(np.nanargmax(none)) + 1),
                     "shift_to_none": tv(b.probs, none) - tv(r.probs, none),
                     "valid_mass": r.valid_mass, "top1_valid": float(r.top1_valid)})
    return pd.DataFrame(rows)


def ablation_summary(pairs: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Candidate vs mean control per k and metric, with persona-bootstrap 95 % CIs on the difference."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, g in pairs.groupby("k"):
        per = g.groupby(["pid", "type"])[list(METRICS)].mean().unstack("type")
        idx = rng.integers(len(per), size=(n_boot, len(per)))
        for m in METRICS:
            cand, ctrl = per[(m, "candidate")].to_numpy(), per[(m, "control")].to_numpy()
            diff = cand - ctrl
            lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
            rows.append({"k": k, "metric": m, "candidate": cand.mean(), "control": ctrl.mean(), "difference": diff.mean(),
                         "ci_low": lo, "ci_high": hi, "n_personas": len(per)})
    return pd.DataFrame(rows)
