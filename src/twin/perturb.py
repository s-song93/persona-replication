"""Seeded perturbations of the persona JSON for the robustness runs (Experiment 2).

A perturbation edits the parsed ``wave1_3_persona_json`` blocks; the edited blocks go through
the same renderer as the unperturbed ones, so prompts differ only by the perturbation.
The holdout questions are never touched.

Unit of perturbation: one *answer item* = one MC question, one Matrix row, one text entry,
or one row of a text form (the persona JSON has no sliders). Matrix and form rows are
removed or changed individually. Severity is a fraction of the persona's items:
``remove`` counts all items, ``random`` and ``flip`` count closed-ended items (text entries
have no set of valid answers), and ``flip`` draws its items from rating rows (Likert and
bipolar matrices) whose reversed answer differs from the original. ``random_30`` and
``flip_30`` therefore change the same number of cells.

Determinism: the random stream is keyed by (kind, seed, pid), not by severity, so severities
are nested (the 10 % set is inside the 30 % set) and dose-response curves are within-persona.

Conditions are named ``<perturbation>-s<seed>``, e.g. ``remove_30-s1``.
"""
from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .irrelevant_bank import bank as irrelevant_bank


@dataclass(frozen=True)
class Spec:
    name: str
    kind: str        # remove | irrelevant | random | flip | reorder_blocks | reorder_items
    severity: float  # fraction of items (remove/random/flip), item count (irrelevant), 1 (reorder)


PERTURBATIONS: Dict[str, Spec] = {s.name: s for s in (
    Spec("remove_10", "remove", 0.10), Spec("remove_30", "remove", 0.30), Spec("remove_50", "remove", 0.50),
    Spec("irrelevant_40", "irrelevant", 40),
    Spec("random_10", "random", 0.10), Spec("random_30", "random", 0.30),
    Spec("flip_10", "flip", 0.10), Spec("flip_30", "flip", 0.30),
    Spec("reorder_blocks", "reorder_blocks", 1), Spec("reorder_items", "reorder_items", 1),
)}

_CONDITION_RE = re.compile(r"^(?P<name>[a-z]+_[a-z0-9]+)-s(?P<seed>\d+)$")


def parse_condition(condition: str) -> Optional[Tuple[Spec, int]]:
    """``"remove_30-s1"`` -> (Spec, 1); None if the string is not a perturbation condition."""
    m = _CONDITION_RE.match(condition or "")
    if not m or m.group("name") not in PERTURBATIONS:
        return None
    return PERTURBATIONS[m.group("name")], int(m.group("seed"))


def condition_name(name: str, seed: int) -> str:
    return f"{name}-s{seed}"


def stream(kind: str, seed: int, pid: int) -> np.random.Generator:
    digest = hashlib.sha256(f"twin-perturb|{kind}|{seed}|{pid}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


# --------------------------------------------------------------------------- items


@dataclass(frozen=True)
class Item:
    block: int
    question: int
    row: int            # 0 for single-answer questions
    qtype: str          # MC | MCmulti | Matrix | TE | FORM
    closed: bool
    flippable: bool


def _selector(q: Dict[str, Any]) -> Optional[str]:
    return (q.get("Settings") or {}).get("Selector")


def _blocks_flat(blocks: Sequence[Dict[str, Any]]) -> None:
    for b in blocks:
        if b.get("ElementType", "Block") != "Block":
            raise ValueError("perturbations expect flat blocks (persona JSON has no nested elements)")


def list_items(blocks: Sequence[Dict[str, Any]]) -> List[Item]:
    """All answer items in order. Questions with missing or inconsistent answers (74 matrix
    questions in the whole dataset) yield no items and are never perturbed."""
    _blocks_flat(blocks)
    out: List[Item] = []
    for bi, block in enumerate(blocks):
        for qi, q in enumerate(block.get("Questions", [])):
            t, a = q.get("QuestionType"), q.get("Answers") or {}
            if t == "MC":
                pos = a.get("SelectedByPosition")
                if pos is None or not q.get("Options"):
                    continue
                out.append(Item(bi, qi, 0, "MCmulti" if isinstance(pos, list) else "MC", True, False))
            elif t == "Matrix":
                pos, txt = a.get("SelectedByPosition"), a.get("SelectedText")
                rows, cols = q.get("Rows") or [], q.get("Columns") or []
                if not isinstance(pos, list) or not isinstance(txt, list) or not len(pos) == len(txt) == len(rows):
                    continue
                rating = _selector(q) in ("Likert", "Bipolar")
                for r, p in enumerate(pos):
                    if p is None or not 1 <= int(p) <= len(cols):
                        continue
                    out.append(Item(bi, qi, r, "Matrix", True, rating and int(p) != len(cols) + 1 - int(p)))
            elif t == "TE":
                if _selector(q) == "FORM":
                    out.extend(Item(bi, qi, r, "FORM", False, False) for r in range(len(q.get("Rows") or [])))
                elif a.get("Text") is not None:
                    out.append(Item(bi, qi, 0, "TE", False, False))
    return out


def _n(frac: float, total: int) -> int:
    return int(round(frac * total))


# --------------------------------------------------------------------------- operations


def _remove_items(blocks: List[Dict[str, Any]], chosen: Sequence[Item]) -> List[Dict[str, Any]]:
    by_q: Dict[Tuple[int, int], List[Item]] = {}
    for it in chosen:
        by_q.setdefault((it.block, it.question), []).append(it)
    drop_q = set()
    for (bi, qi), items in by_q.items():
        q = blocks[bi]["Questions"][qi]
        rows = {it.row for it in items}
        kind = items[0].qtype
        if kind in ("MC", "MCmulti", "TE"):
            drop_q.add((bi, qi))
            continue
        a = q["Answers"]
        if kind == "Matrix":
            n, lists = len(q["Rows"]), [(q, "Rows"), (q, "RowsID"), (a, "SelectedByPosition"), (a, "SelectedText")]
        else:  # FORM: Answers.Text is a list of {row label: value}
            n = len(q["Rows"])
            gone = {q["Rows"][r] for r in rows}
            a["Text"] = [d for d in (a.get("Text") or []) if not (isinstance(d, dict) and set(d) <= gone)]
            lists = [(q, "Rows"), (q, "RowsID")]
        if len(rows) >= n:
            drop_q.add((bi, qi))
            continue
        for holder, key in lists:
            if isinstance(holder.get(key), list) and len(holder[key]) == n:
                holder[key] = [v for i, v in enumerate(holder[key]) if i not in rows]
    out = []
    for bi, block in enumerate(blocks):
        had = any(q.get("QuestionType") != "DB" for q in block.get("Questions", []))
        block["Questions"] = [q for qi, q in enumerate(block.get("Questions", [])) if (bi, qi) not in drop_q]
        if had and not any(q.get("QuestionType") != "DB" for q in block["Questions"]):
            continue  # everything answered in this block was removed; drop its descriptive text too
        out.append(block)
    return out


def _set_position(q: Dict[str, Any], item: Item, position: int) -> bool:
    """Write answer ``position`` (1-based) for an item; True if it changed."""
    a = q["Answers"]
    if item.qtype == "MC":
        changed = int(a["SelectedByPosition"]) != position
        a["SelectedByPosition"], a["SelectedText"] = position, q["Options"][position - 1]
    elif item.qtype == "MCmulti":
        changed = [int(p) for p in a["SelectedByPosition"]] != [position]
        a["SelectedByPosition"], a["SelectedText"] = [position], [q["Options"][position - 1]]
    else:
        changed = int(a["SelectedByPosition"][item.row]) != position
        a["SelectedByPosition"][item.row], a["SelectedText"][item.row] = position, q["Columns"][position - 1]
    return changed


def _randomize(blocks: List[Dict[str, Any]], items: Sequence[Item], uniforms: Sequence[float]) -> int:
    """Uniform draw over each item's valid answers (the original answer included)."""
    changed = 0
    for it, u in zip(items, uniforms):
        q = blocks[it.block]["Questions"][it.question]
        k = len(q["Options"] if it.qtype in ("MC", "MCmulti") else q["Columns"])
        changed += _set_position(q, it, 1 + min(int(u * k), k - 1))
    return changed


def _flip(blocks: List[Dict[str, Any]], items: Sequence[Item]) -> int:
    changed = 0
    for it in items:
        q = blocks[it.block]["Questions"][it.question]
        p = int(q["Answers"]["SelectedByPosition"][it.row])
        changed += _set_position(q, it, len(q["Columns"]) + 1 - p)
    return changed


def _insert_irrelevant(blocks: List[Dict[str, Any]], count: int, rng: np.random.Generator) -> int:
    """Scatter ``count`` synthetic answered items uniformly over the slots between questions
    (not inside the Demographics block, which stays first and intact)."""
    items = irrelevant_bank()
    if count > len(items):
        raise ValueError(f"irrelevant bank has {len(items)} items, asked for {count}")
    chosen = [items[i] for i in rng.permutation(len(items))[:count]]
    for q in chosen:
        p = 1 + int(rng.integers(len(q["Options"])))
        q["Answers"] = {"SelectedByPosition": p, "SelectedText": q["Options"][p - 1]}
    slots = [(bi, qi) for bi, b in enumerate(blocks) if bi > 0 for qi in range(1, len(b.get("Questions", [])) + 1)]
    picks = sorted((slots[i] + (j,) for j, i in enumerate(rng.integers(len(slots), size=count))), reverse=True)
    for bi, qi, j in picks:  # from the back so earlier slots keep their index
        blocks[bi]["Questions"].insert(qi, chosen[j])
    return count


def _block_units(blocks: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Blocks grouped so that a descriptive-only intro stays in front of the block it introduces."""
    units: List[List[Dict[str, Any]]] = []
    pending: List[Dict[str, Any]] = []
    for b in blocks:
        pending.append(b)
        if any(q.get("QuestionType") != "DB" for q in b.get("Questions", [])):
            units.append(pending)
            pending = []
    if pending:
        units.append(pending)
    return units


def _derangement_like(rng: np.random.Generator, n: int) -> np.ndarray:
    """A random permutation that is not the identity (for n >= 2)."""
    while True:
        perm = rng.permutation(n)
        if n < 2 or not np.array_equal(perm, np.arange(n)):
            return perm


def perturb_blocks(blocks: Sequence[Dict[str, Any]], name: str, seed: int, pid: int
                   ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Perturbed deep copy of the persona blocks, plus an info dict for the run record."""
    spec = PERTURBATIONS[name]
    out = copy.deepcopy(list(blocks))
    items = list_items(out)
    closed = [it for it in items if it.closed]
    rng = stream(spec.kind, seed, pid)
    info: Dict[str, Any] = {"perturbation": spec.name, "kind": spec.kind, "severity": spec.severity, "seed": seed,
                            "n_items": len(items), "n_closed": len(closed)}
    if spec.kind == "remove":
        order = rng.permutation(len(items))[: _n(spec.severity, len(items))]
        out = _remove_items(out, [items[i] for i in order])
        info.update(n_selected=len(order), n_changed=len(order))
    elif spec.kind == "random":
        order = rng.permutation(len(closed))
        uniforms = rng.random(len(closed))            # one draw per rank, so severities are nested
        k = _n(spec.severity, len(closed))
        info.update(n_selected=k, n_changed=int(_randomize(out, [closed[i] for i in order[:k]], uniforms[:k])))
    elif spec.kind == "flip":
        pool = [it for it in closed if it.flippable]
        k = min(_n(spec.severity, len(closed)), len(pool))
        order = rng.permutation(len(pool))[:k]
        info.update(n_selected=k, n_flippable=len(pool), n_changed=int(_flip(out, [pool[i] for i in order])))
    elif spec.kind == "irrelevant":
        info.update(n_selected=int(spec.severity), n_changed=_insert_irrelevant(out, int(spec.severity), rng))
    elif spec.kind == "reorder_blocks":
        units = _block_units(out)
        out = [b for i in _derangement_like(rng, len(units)) for b in units[i]]
        info.update(n_selected=len(units), n_changed=len(units))
    elif spec.kind == "reorder_items":
        moved = 0
        for b in out:  # answered questions swap places among themselves; descriptive text stays put
            qs = b.get("Questions", [])
            slots = [i for i, q in enumerate(qs) if q.get("QuestionType") != "DB"]
            perm = _derangement_like(rng, len(slots))
            answered = [qs[i] for i in slots]
            for slot, j in zip(slots, perm):
                qs[slot] = answered[j]
            moved += int(np.sum(perm != np.arange(len(slots))))
        info.update(n_selected=moved, n_changed=moved)
    else:  # pragma: no cover
        raise ValueError(spec.kind)
    return out, info
