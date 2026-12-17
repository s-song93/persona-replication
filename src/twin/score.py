"""Accuracy scoring: a port of the dataset authors' ``evaluation/mad_accuracy_evaluation.py``.

Definitions (kept identical to the original so our numbers are comparable with the
published 0.817 test-retest / 0.717 GPT-4.1-mini / 0.592 random):

* per cell: ``normalized difference = |pred - truth| / (max - min)``; accuracy = 1 - that.
  Ranges come from the original hard-coded table (``column_ranges``), keyed here by
  catalog CSV column instead of the authors' "formatted" column names.
* anchoring text entries (QID164/166 pooled, QID168/170 pooled) are converted to
  deciles (1-10) with thresholds = 10th..90th percentiles of the pooled wave 1-3
  values of the group; ``value <= threshold_i`` -> decile i+1, else 10.
* sunk-cost dollar amounts use range (0, 20). Differences are NOT clipped at 1
  (``clip=False``), as in the original.
* 17 tasks (``column_task``). As in the original table, the proportion-dominance
  items QID174-179 are scored inside the "less is more" task.
* three aggregation levels: column, task (cells pooled), and respondent
  (mean over tasks of the respondent's mean task difference). The headline number
  is the respondent-level mean accuracy with a t-based 95% CI.
* validity: a cell counts only where prediction and truth are both non-null; the
  original additionally required the wave-4 and LLM cells to be non-null, which
  ``masks=`` reproduces.
* random baseline: uniform integer in [min, max] per respondent x column, drawn in
  the scored space (deciles for anchoring), masked to valid cells.

Consistency between two prediction sets (robustness) is the same formula with
the second set as "truth" (:func:`Scorer.consistency`).

Adapted from tianyipeng-lab/Digital-Twin-Simulation (Apache License 2.0) and changed for this
project; see NOTICE.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import sem, t as student_t

# --------------------------------------------------------------------------- tables

FALSE_CONSENSUS_IDS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12]
ANCHOR_GROUPS: Dict[str, Tuple[str, ...]] = {
    "QID164_GROUP": ("QID164_TEXT", "QID166_TEXT"),  # African countries low / high anchor
    "QID168_GROUP": ("QID168_TEXT", "QID170_TEXT"),  # redwood low / high anchor
}
ANCHOR_COLUMNS = tuple(c for cols in ANCHOR_GROUPS.values() for c in cols)

TASK_ORDER = [
    "Allais",
    "WTA/WTP-Thaler",
    "absolute vs. relative savings",
    "anchoring and adjustment",
    "base rate",
    "conjunction problem (Linda)",
    "denominator neglect",
    "false consensus",
    "framing problem",
    "less is more",
    "myside",
    "non-separability of risks and benefits",
    "omission",
    "outcome bias",
    "pricing",
    "prob matching vs. max",
    "sunk cost fallacy",
]


def column_ranges() -> Dict[str, Tuple[float, float]]:
    """(min, max) per catalog CSV column; verbatim port of ``get_default_column_ranges``."""
    r: Dict[str, Tuple[float, float]] = {}
    r.update({f"QID287_{i}": (1, 5) for i in FALSE_CONSENSUS_IDS})     # false consensus (self)
    r.update({f"QID290_{i}": (0, 100) for i in FALSE_CONSENSUS_IDS})   # false consensus (others, %)
    r["QID156"] = (0, 100)                                              # base rate, 70 engineers
    r["QID154"] = (0, 100)                                              # base rate, 30 engineers ("Form A")
    for c in ["QID157", "QID158"] + [f"QID160_{i}" for i in (1, 2, 3)] + [f"QID159_{i}" for i in (1, 2, 3)]:
        r[c] = (1, 6)                                                   # framing; Linda
    for c in ("QID161", "QID162"):
        r[c] = (1, 7)                                                   # outcome bias
    for c in ANCHOR_COLUMNS:
        r[c] = (1, 10)                                                  # anchoring, deciles
    for i in range(171, 177):
        r[f"QID{i}"] = (1, 5)                                           # less is more A/B/C; proportion dominance 1A/B/C
    for i in range(177, 180):
        r[f"QID{i}"] = (1, 6)                                           # proportion dominance 2A/B/C
    r["QID181_TEXT"] = (0, 20)                                          # sunk cost (dollar amount)
    r["QID182_TEXT"] = (0, 20)
    for c in ("QID183", "QID184"):
        r[c] = (1, 2)                                                   # absolute vs. relative savings
    for i in (189, 190, 191):
        r[f"QID{i}"] = (1, 10)                                          # WTA/WTP Thaler
    for c in ("QID192", "QID193"):
        r[c] = (1, 2)                                                   # Allais
    for c in ("QID194", "QID195"):
        r[c] = (1, 6)                                                   # myside
    r.update({f"QID198_{i}": (1, 2) for i in range(1, 11)})             # prob matching, problem 1
    r.update({f"QID203_{i}": (1, 2) for i in range(1, 7)})              # prob matching, problem 2
    r.update({f"QID288_{i}": (1, 7) for i in range(1, 5)})              # non-separability, benefits
    r.update({f"QID289_{i}": (1, 7) for i in range(1, 5)})              # non-separability, risks
    r["QID291"] = (1, 4)                                                # omission bias
    r["QID196"] = (1, 2)                                                # denominator neglect
    r.update({f"QID9_{i}": (1, 2) for i in range(1, 41)})               # pricing
    return r


def column_task() -> Dict[str, str]:
    """catalog CSV column -> task name; port of ``get_default_qid_to_task``."""
    m: Dict[str, str] = {}
    m.update({f"QID287_{i}": "false consensus" for i in FALSE_CONSENSUS_IDS})
    m.update({f"QID290_{i}": "false consensus" for i in FALSE_CONSENSUS_IDS})
    m["QID156"] = "base rate"
    m["QID154"] = "base rate"
    m["QID157"] = "framing problem"
    m["QID158"] = "framing problem"
    m.update({f"QID160_{i}": "conjunction problem (Linda)" for i in (1, 2, 3)})
    m.update({f"QID159_{i}": "conjunction problem (Linda)" for i in (1, 2, 3)})
    m["QID161"] = "outcome bias"
    m["QID162"] = "outcome bias"
    for c in ANCHOR_COLUMNS:
        m[c] = "anchoring and adjustment"
    m.update({f"QID{i}": "less is more" for i in range(171, 180)})
    m["QID181_TEXT"] = "sunk cost fallacy"
    m["QID182_TEXT"] = "sunk cost fallacy"
    m["QID183"] = "absolute vs. relative savings"
    m["QID184"] = "absolute vs. relative savings"
    for i in (189, 190, 191):
        m[f"QID{i}"] = "WTA/WTP-Thaler"
    m["QID192"] = "Allais"
    m["QID193"] = "Allais"
    m["QID194"] = "myside"
    m["QID195"] = "myside"
    m.update({f"QID198_{i}": "prob matching vs. max" for i in range(1, 11)})
    m.update({f"QID203_{i}": "prob matching vs. max" for i in range(1, 7)})
    m.update({f"QID288_{i}": "non-separability of risks and benefits" for i in range(1, 5)})
    m.update({f"QID289_{i}": "non-separability of risks and benefits" for i in range(1, 5)})
    m["QID291"] = "omission"
    m["QID196"] = "denominator neglect"
    m.update({f"QID9_{i}": "pricing" for i in range(1, 41)})
    return m


COLUMN_RANGES = column_ranges()
COLUMN_TASK = column_task()
SCORED_COLUMNS: List[str] = list(COLUMN_RANGES)
assert set(COLUMN_TASK) == set(COLUMN_RANGES)
assert set(COLUMN_TASK.values()) == set(TASK_ORDER)


def task_columns(task: str) -> List[str]:
    return [c for c in SCORED_COLUMNS if COLUMN_TASK[c] == task]


# --------------------------------------------------------------------------- helpers


def summary_ci(values: Iterable[float]) -> Tuple[float, float, float, float]:
    """(mean, standard error, 95% CI low, 95% CI high) with the t distribution,
    as ``summary_mad`` in the original (unrounded)."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    mean = float(arr.mean())
    if len(arr) < 2:
        return (mean, 0.0, np.nan, np.nan)
    se = float(sem(arr))
    if se == 0:
        return (mean, 0.0, mean, mean)
    lo, hi = student_t.interval(0.95, len(arr) - 1, loc=mean, scale=se)
    return (mean, se, float(lo), float(hi))


def assign_decile(value: float, thresholds: Sequence[float]) -> float:
    """Decile 1-10 for ``value`` given 9 thresholds (``value <= t_i`` -> i+1)."""
    if pd.isna(value):
        return np.nan
    for i, thr in enumerate(thresholds):
        if value <= thr:
            return i + 1
    return 10


def decile_thresholds(truth: pd.DataFrame) -> Dict[str, np.ndarray]:
    """10th..90th percentiles of the pooled raw wave 1-3 values per anchoring group."""
    out: Dict[str, np.ndarray] = {}
    for group, cols in ANCHOR_GROUPS.items():
        present = [c for c in cols if c in truth.columns]
        if not present:
            continue
        pooled = pd.concat([pd.to_numeric(truth[c], errors="coerce") for c in present]).dropna()
        if len(pooled):
            out[group] = np.percentile(pooled.values, np.arange(10, 100, 10))
    return out


def to_scored_space(df: pd.DataFrame, thresholds: Dict[str, np.ndarray],
                    columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Numeric-coerce the scored columns and decile-transform the anchoring columns.
    Columns absent from ``df`` come back as all-NaN."""
    cols = list(columns) if columns is not None else SCORED_COLUMNS
    series = {c: (pd.to_numeric(df[c], errors="coerce") if c in df.columns
                  else pd.Series(np.nan, index=df.index)) for c in cols}
    out = pd.DataFrame(series, index=df.index)
    for group, gcols in ANCHOR_GROUPS.items():
        if group not in thresholds:
            continue
        thr = thresholds[group]
        for c in gcols:
            if c in out.columns:
                out[c] = out[c].apply(lambda v: assign_decile(v, thr))
    return out.astype(float)


# --------------------------------------------------------------------------- results


@dataclass
class ScoreResult:
    respondent: pd.Series            # per-respondent accuracy (respondents with >= 1 task)
    respondent_tasks: pd.DataFrame   # per-respondent x task accuracy (NaN where no valid cell)
    task_level: pd.DataFrame         # per task: cells pooled
    column_level: pd.DataFrame       # per column
    cells: pd.DataFrame              # per respondent x column accuracy (NaN where invalid)

    @property
    def n_tasks_used(self) -> pd.Series:
        return self.respondent_tasks.notna().sum(axis=1)

    def summary(self) -> Dict[str, float]:
        mean, se, lo, hi = summary_ci(self.respondent.values)
        used = self.n_tasks_used.loc[self.respondent.index]
        return {
            "accuracy": mean,
            "se": se,
            "ci_low": lo,
            "ci_high": hi,
            "n_respondents": int(len(self.respondent)),
            "min_tasks_used": int(used.min()) if len(used) else 0,
            "max_tasks_used": int(used.max()) if len(used) else 0,
            "mean_tasks_used": float(used.mean()) if len(used) else float("nan"),
            "column_level_accuracy": float(self.column_level["accuracy"].mean()) if len(self.column_level) else float("nan"),
        }

    def task_accuracy(self) -> pd.Series:
        """Task -> pooled accuracy (as in the published per-task tables)."""
        return self.task_level.set_index("task")["accuracy"]


def _score_prepared(pred: pd.DataFrame, truth: pd.DataFrame,
                    masks: Sequence[pd.DataFrame] = (), clip: bool = False) -> ScoreResult:
    cols = [c for c in SCORED_COLUMNS if c in pred.columns and c in truth.columns]
    idx = truth.index.intersection(pred.index)
    for m in masks:
        idx = idx.intersection(m.index)
    idx = truth.index[truth.index.isin(idx)]  # keep truth order
    P = pred.reindex(idx)[cols].astype(float)
    T = truth.reindex(idx)[cols].astype(float)
    valid = P.notna() & T.notna()
    for m in masks:
        mcols = [c for c in cols if c in m.columns]
        mv = m.reindex(idx)[mcols].notna().reindex(columns=cols, fill_value=False)
        valid &= mv
    lo = pd.Series({c: COLUMN_RANGES[c][0] for c in cols}, dtype=float)
    hi = pd.Series({c: COLUMN_RANGES[c][1] for c in cols}, dtype=float)
    nd = (P - T).abs() / (hi - lo)
    if clip:
        nd = nd.clip(upper=1.0)
    nd = nd.where(valid)
    cells = 1.0 - nd

    # column level
    col_rows = []
    for c in cols:
        vals = cells[c].dropna()
        if len(vals) == 0:
            continue
        mean, se, ci_lo, ci_hi = summary_ci(vals.values)
        col_rows.append({"column": c, "task": COLUMN_TASK[c], "mad": 1 - mean, "accuracy": mean,
                         "se": se, "ci_low": ci_lo, "ci_high": ci_hi, "n_respondents": int(len(vals))})
    column_level = pd.DataFrame(col_rows, columns=["column", "task", "mad", "accuracy", "se", "ci_low", "ci_high", "n_respondents"])

    # task level (cells pooled) and respondent x task
    task_rows = []
    resp_task: Dict[str, pd.Series] = {}
    for task in TASK_ORDER:
        tcols = [c for c in cols if COLUMN_TASK[c] == task]
        if not tcols:
            continue
        block = cells[tcols]
        flat = block.to_numpy(dtype=float).ravel()     # row-major, like DataFrame.stack
        pooled = flat[~np.isnan(flat)]                 # pandas >= 3 stack() no longer drops NaN
        if len(pooled):
            mean, se, ci_lo, ci_hi = summary_ci(pooled)
            task_rows.append({"task": task, "mad": 1 - mean, "accuracy": mean, "se": se, "ci_low": ci_lo,
                              "ci_high": ci_hi, "n_respondents": int(valid[tcols].any(axis=1).sum()),
                              "n_cells": int(len(pooled))})
        resp_task[task] = block.mean(axis=1)  # NaN if the respondent has no valid cell in the task
    task_level = pd.DataFrame(task_rows, columns=["task", "mad", "accuracy", "se", "ci_low", "ci_high", "n_respondents", "n_cells"])
    respondent_tasks = pd.DataFrame(resp_task, index=idx)
    respondent = respondent_tasks.mean(axis=1)
    respondent = respondent[respondent_tasks.notna().any(axis=1)]
    return ScoreResult(respondent=respondent, respondent_tasks=respondent_tasks, task_level=task_level,
                       column_level=column_level, cells=cells)


class Scorer:
    """Scores prediction frames (catalog CSV columns, indexed by pid) against wave 1-3 truth.

    Decile thresholds for the anchoring items are computed once from the raw truth
    frame and applied to every frame scored, exactly as the original did.
    """

    def __init__(self, truth_raw: pd.DataFrame, clip: bool = False):
        self.thresholds = decile_thresholds(truth_raw)
        self.truth = to_scored_space(truth_raw, self.thresholds)
        self.clip = clip

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return to_scored_space(df, self.thresholds)

    def score(self, pred_raw: pd.DataFrame, masks: Sequence[pd.DataFrame] = (),
              truth: Optional[pd.DataFrame] = None, prepared: bool = False) -> ScoreResult:
        """Accuracy of ``pred_raw`` against the wave 1-3 truth (or ``truth`` if given,
        already in scored space). ``masks``: raw frames whose null cells are excluded
        too (pass the wave-4 frame to use the paper's validity rule)."""
        pred = pred_raw if prepared else self.prepare(pred_raw)
        T = self.truth if truth is None else truth
        return _score_prepared(pred, T, masks=masks, clip=self.clip)

    def consistency(self, pred_a_raw: pd.DataFrame, pred_b_raw: pd.DataFrame,
                    masks: Sequence[pd.DataFrame] = ()) -> ScoreResult:
        """Agreement between two prediction sets with the accuracy formula (b as truth)."""
        return self.score(pred_a_raw, masks=masks, truth=self.prepare(pred_b_raw))

    def random_baseline(self, seed: int = 0, index: Optional[pd.Index] = None,
                        like: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Uniform integer draws in [min, max] per respondent x column, in scored space
        (anchoring columns are drawn as deciles 1-10). If ``like`` is given, cells that
        are null in ``like`` (after preparation) are null here too."""
        rng = np.random.default_rng(seed)
        idx = index if index is not None else self.truth.index
        draws = {c: rng.integers(int(COLUMN_RANGES[c][0]), int(COLUMN_RANGES[c][1]) + 1, size=len(idx))
                 for c in SCORED_COLUMNS}
        out = pd.DataFrame(draws, index=idx, dtype=float)
        if like is not None:
            ref = self.prepare(like).reindex(idx)
            out = out.where(ref.notna())
        return out

    def score_random(self, seed: int = 0, masks: Sequence[pd.DataFrame] = ()) -> ScoreResult:
        rb = self.random_baseline(seed=seed)
        return self.score(rb, masks=masks, prepared=True)


def score_predictions(pred_raw: pd.DataFrame, truth_raw: pd.DataFrame,
                      masks: Sequence[pd.DataFrame] = (), clip: bool = False) -> ScoreResult:
    """One-shot convenience wrapper around :class:`Scorer`."""
    return Scorer(truth_raw, clip=clip).score(pred_raw, masks=masks)
