#!/usr/bin/env python3
"""Draw the stratified persona samples used by the robustness and mechanistic runs.

    python scripts/make_samples.py            # rewrites configs/samples/*.txt (deterministic)

Strata: age (4) x sex (2) x education (3) x party (3). Personas are sorted by stratum, in
random order within a stratum, and sampled systematically, which allocates proportionally.
The samples are nested: robust100 and mech150 are drawn the same way from robust300.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from twin import data  # noqa: E402

SEED = 20261124
EDU = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}      # high school or less / some college / degree
PARTY = {1: 0, 2: 1, 3: 2, 4: 2}                # Republican / Democrat / independent or other


def strata(w13: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"age": w13["QID13"].astype(int), "sex": w13["QID12"].astype(int),
                         "edu": w13["QID14"].astype(int).map(EDU), "party": w13["QID20"].astype(int).map(PARTY)})


def systematic(frame: pd.DataFrame, n: int, rng: np.random.Generator) -> List[int]:
    df = frame.assign(_u=rng.random(len(frame))).sort_values(["age", "sex", "edu", "party", "_u"])
    step = len(df) / n
    picks = np.floor(rng.random() * step + step * np.arange(n)).astype(int)
    return sorted(int(p) for p in df.index[picks])


def main() -> int:
    frame = strata(data.load_wave13_responses()).sort_index()
    rng = np.random.default_rng(SEED)
    robust300 = systematic(frame, 300, rng)
    samples = {"robust300": robust300,
               "robust100": systematic(frame.loc[robust300], 100, rng),
               "mech150": systematic(frame.loc[robust300], 150, rng)}
    for name, pids in samples.items():
        path = REPO / "configs" / "samples" / f"{name}.txt"
        path.write_text(f"# {name}: stratified by age x sex x education x party, seed {SEED} "
                        "(scripts/make_samples.py)\n" + "\n".join(map(str, pids)) + "\n", encoding="utf-8")
        gap = max((frame[c].value_counts(normalize=True) - frame.loc[pids, c].value_counts(normalize=True)).abs().max()
                  for c in frame.columns)
        print(f"{name}: {len(pids)} personas, largest marginal gap to the full sample {gap:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
