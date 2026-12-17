"""Candidate layers/experts from the observational pass, control sets, and bootstrap stability.

Selection is cross-fitted: candidates for fold f are chosen on the personas of the other fold,
so the ablation of a persona never uses a component picked because of that persona.

* dense: layer score = mean over persona x task of the MLP's direct-logit contribution under
  the own persona minus without persona (positive = pushes the own-persona answer).
* MoE: expert score = selection frequency under the own persona minus without persona, on the
  question and answer tokens (the risk difference used by SteerMoE).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .prompts import CONDITIONS, REGIONS, stream

Expert = Tuple[int, int]


def pair_mean(records: pd.DataFrame, values: np.ndarray, pids: Sequence[int], cond: str) -> np.ndarray:
    mask = records["pid"].isin(list(pids)).to_numpy() & (records["condition"] == cond).to_numpy()
    return values[mask].mean(axis=0)


def layer_scores(records: pd.DataFrame, dla_mlp: np.ndarray, pids: Sequence[int]) -> np.ndarray:
    return pair_mean(records, dla_mlp, pids, "own") - pair_mean(records, dla_mlp, pids, "none")


def expert_frequency(counts: np.ndarray, tokens: np.ndarray, rows: Sequence[int], cond: str,
                     regions: Sequence[str] = ("question", "answer")) -> np.ndarray:
    """[layers, experts] fraction of tokens that selected the expert, pooled over personas."""
    c = CONDITIONS.index(cond)
    ri = [REGIONS.index(r) for r in regions]
    num = counts[np.asarray(rows)][:, c][:, ri].sum(axis=(0, 1))
    den = tokens[np.asarray(rows)][:, c][:, ri].sum()
    return num / max(1, den)


def expert_scores(counts: np.ndarray, tokens: np.ndarray, rows: Sequence[int], against: str = "none") -> np.ndarray:
    return expert_frequency(counts, tokens, rows, "own") - expert_frequency(counts, tokens, rows, against)


def top_layers(scores: np.ndarray, k: int) -> List[int]:
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


def top_experts(scores: np.ndarray, k: int, top_k: int, num_experts: int) -> List[Expert]:
    """Highest-scoring experts; at most ``num_experts - top_k`` per layer so routing stays valid."""
    out: List[Expert] = []
    per_layer: Dict[int, int] = {}
    for flat in np.argsort(-scores, axis=None, kind="stable"):
        layer, e = divmod(int(flat), num_experts)
        if per_layer.get(layer, 0) >= num_experts - top_k:
            continue
        out.append((layer, e))
        per_layer[layer] = per_layer.get(layer, 0) + 1
        if len(out) == k:
            break
    return out


def control_layers(cands: Sequence[int], types: Sequence[str], rng: np.random.Generator) -> List[int]:
    """One random non-candidate layer per candidate: same mixer type and the same third of the
    depth if possible, then same type anywhere, then any layer."""
    n = len(types)
    third = [min(2, 3 * i // n) for i in range(n)]
    used = set(cands)
    out = []
    for c in cands:
        pools = ([i for i in range(n) if i not in used and types[i] == types[c] and third[i] == third[c]],
                 [i for i in range(n) if i not in used and types[i] == types[c]],
                 [i for i in range(n) if i not in used])
        pool = next((p for p in pools if p), None)
        if pool is None:
            raise ValueError(f"not enough layers for {len(cands)} matched controls")
        pick = int(pool[int(rng.integers(len(pool)))])
        used.add(pick)
        out.append(pick)
    return sorted(out)


def control_experts(cands: Sequence[Expert], usage: np.ndarray, rng: np.random.Generator, window: int = 10) -> List[Expert]:
    """One random non-candidate expert per candidate from the same layer, among the ``window``
    closest in baseline (no-persona) usage."""
    used = set(cands)
    out: List[Expert] = []
    for layer, e in cands:
        pool = [x for x in np.argsort(np.abs(usage[layer] - usage[layer, e]), kind="stable") if (layer, int(x)) not in used]
        if not pool:
            raise ValueError(f"layer {layer}: no experts left for controls")
        pick = int(pool[int(rng.integers(min(window, len(pool))))])
        used.add((layer, pick))
        out.append((layer, pick))
    return sorted(out)


def jaccard(a: Sequence, b: Sequence) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def bootstrap_stability(score_fn, select_fn, units: Sequence[int], n_boot: int, rng: np.random.Generator) -> Dict[str, float]:
    """Jaccard overlap of the selected set with sets from persona bootstrap samples."""
    base = select_fn(score_fn(list(units)))
    js = []
    for _ in range(n_boot):
        sample = [units[i] for i in rng.integers(len(units), size=len(units))]
        js.append(jaccard(base, select_fn(score_fn(sample))))
    return {"mean": float(np.mean(js)), "p05": float(np.percentile(js, 5)), "p95": float(np.percentile(js, 95))}


def bootstrap_layer_scores(records: pd.DataFrame, dla_mlp: np.ndarray):
    """Persona-resampling version of :func:`layer_scores` (duplicates count with multiplicity)."""
    pids = sorted(records["pid"].unique())
    per = {}
    for cond in ("own", "none"):
        mask = (records["condition"] == cond).to_numpy()
        pid = records["pid"].to_numpy()
        per[cond] = {p: dla_mlp[mask & (pid == p)].mean(axis=0) for p in pids}
    return lambda sample: np.mean([per["own"][p] - per["none"][p] for p in sample], axis=0)


def build_sets(kind: str, ks: Sequence[int], n_controls: int, seed: int, folds: Dict[int, Dict]) -> List[Dict]:
    """Candidate and control sets per fold and size. ``folds[f]`` describes the *training* data
    for fold f: {"scores", and for layers "types"; for experts "usage", "top_k"}."""
    sets = []
    for f, info in folds.items():
        for k in ks:
            if kind == "layers":
                cand = sorted(top_layers(info["scores"], k))
            else:
                cand = sorted(top_experts(info["scores"], k, info["top_k"], info["usage"].shape[1]))
            sets.append({"fold": f, "k": k, "name": "candidate", "members": cand})
            for c in range(n_controls):
                rng = stream("control", kind, seed, f, k, c)
                ctrl = control_layers(cand, info["types"], rng) if kind == "layers" else control_experts(cand, info["usage"], rng)
                sets.append({"fold": f, "k": k, "name": f"control_{c}", "members": ctrl})
    return sets
