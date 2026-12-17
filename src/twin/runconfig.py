"""Run configuration: model + run YAML merging, decoding presets, persona selection, chunking.

A *resolved* config is ``{"model": {...}, "run": {...}}``; ``scripts/submit.py`` writes it
to ``$RUN_DIR/config.yaml`` and ``scripts/run_predict.py`` reads it back, so a job never
depends on the repository's current files.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import yaml

from . import perturb
from .client import GenerationConfig

CODE_ROOT = Path(__file__).resolve().parents[2]      # repo root, or $RUN_DIR/code inside a job

DECODING_PRESETS: Dict[str, Dict[str, Any]] = {
    # Used for all accuracy and robustness runs: the Qwen3.5 model card's thinking settings for general
    # tasks. The longest of 150 pilot responses was 17.2K tokens.
    "thinking": {"enable_thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                 "presence_penalty": 1.5, "max_tokens": 24000, "seed": None},
    # The card's "precise coding" settings, used by the first pilots only; 9B loops with them.
    "thinking_t06": {"enable_thinking": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                     "max_tokens": 24000, "seed": None},
    # Paper setting (temperature 0, no reasoning); secondary mode and the mechanistic readout.
    "nonthinking": {"enable_thinking": False, "temperature": 0.0, "top_p": 1.0, "top_k": None,
                    "max_tokens": 8192, "seed": None},
}

# Measured with the Qwen3.5 tokenizer over all 2,058 personas: full prompts have 37,213-39,015
# tokens, and irrelevant_40 adds up to 2,301. A repair request adds the previous answer
# (about 3,600) and the list of failed questions (up to about 3,200).
MAX_PROMPT_TOKENS = 41_400
REPAIR_TOKENS = 7_000

RUN_DEFAULTS: Dict[str, Any] = {
    "conditions": ["full"],           # persona modes and/or perturbations (twin.perturb)
    "perturb_seeds": [1],             # a perturbation without "-s<seed>" runs once per seed
    "decodings": ["thinking"],
    "personas": {"select": "all"},
    "question_ids": None,
    "include_reasoning": False,
    "workers": 16,
    "max_attempts": 2,
    "repair": True,
}


# --------------------------------------------------------------------------- yaml helpers


def load_yaml(path: os.PathLike) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    return data


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive dict merge; values in ``override`` win; lists are replaced."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_overrides(cfg: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Apply ``key.path=value`` overrides (value parsed as YAML, so ``gpus=h200:1`` stays a
    string while ``n=50`` becomes an int and ``[a,b]`` a list)."""
    out = copy.deepcopy(cfg)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.path=value")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw) if raw != "" else None
        # PyYAML (YAML 1.1) reads 12:00:00 as the integer 43200; keep such values as strings.
        if isinstance(value, (int, float)) and not isinstance(value, bool) and \
                not re.fullmatch(r"\s*[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?\s*", raw):
            value = raw.strip()
        node = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = value
    return out


def config_hash(cfg: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- resolution


def resolve_decoding(spec: Any) -> Dict[str, Any]:
    """A preset name, or a mapping with an optional ``preset`` key plus overrides, to a full
    decoding dict with a ``name``."""
    if isinstance(spec, str):
        if spec not in DECODING_PRESETS:
            raise KeyError(f"unknown decoding preset {spec!r}; known: {sorted(DECODING_PRESETS)}")
        return {"name": spec, **DECODING_PRESETS[spec]}
    if isinstance(spec, dict):
        preset = spec.get("preset")
        base = dict(DECODING_PRESETS[preset]) if preset else {}
        base.update({k: v for k, v in spec.items() if k not in ("preset", "name")})
        name = spec.get("name") or preset or "custom"
        missing = {"enable_thinking", "temperature", "max_tokens"} - set(base)
        if missing:
            raise KeyError(f"decoding {name!r} lacks {sorted(missing)}")
        return {"name": name, **base}
    raise TypeError(f"decoding spec must be a name or mapping, got {type(spec).__name__}")


def resolve_model(model_cfg: Dict[str, Any], fallback: Optional[str] = None) -> Dict[str, Any]:
    """Apply a named fallback (``fallbacks.<name>``) on top of the model config."""
    cfg = copy.deepcopy(model_cfg)
    fallbacks = cfg.pop("fallbacks", {}) or {}
    if fallback:
        if fallback not in fallbacks:
            raise KeyError(f"model {cfg.get('key')!r} has no fallback {fallback!r}; known: {sorted(fallbacks)}")
        cfg = deep_merge(cfg, fallbacks[fallback])
        cfg["fallback"] = fallback
    for req in ("key", "hf_id", "served_name", "tp", "max_model_len", "slurm"):
        if req not in cfg:
            raise KeyError(f"model config lacks {req!r}")
    return cfg


def build_config(model_path: os.PathLike, run_path: os.PathLike, overrides: Sequence[str] = (),
                 fallback: Optional[str] = None) -> Dict[str, Any]:
    """Resolved ``{"model", "run"}`` config from the two YAML files plus overrides.

    Precedence, low to high: defaults, model file, fallback, run file, overrides. The model file
    sets the request concurrency (``workers``, ``workers_control``) because it depends on how
    many requests fit in that GPU's cache; an explicit ``run.workers`` applies to every condition."""
    run_yaml = load_yaml(run_path)
    model = resolve_model(load_yaml(model_path), fallback)
    concurrency = {k: model.pop(k) for k in ("workers", "workers_control") if k in model}
    explicit = set(run_yaml) | {o.split("=", 1)[0].strip().removeprefix("run.") for o in overrides
                                if o.split("=", 1)[0].strip().startswith("run.")}
    if "workers" in explicit and "workers_control" not in explicit:
        concurrency.pop("workers_control", None)
    cfg = {"model": model, "run": deep_merge(deep_merge(RUN_DEFAULTS, concurrency), run_yaml)}
    cfg = apply_overrides(cfg, overrides)
    cfg["run"]["decodings"] = [resolve_decoding(d) for d in cfg["run"]["decodings"]]
    cfg["run"]["conditions"] = expand_conditions(cfg["run"]["conditions"], cfg["run"]["perturb_seeds"])
    if cfg["run"]["question_ids"] is None and "mech" not in cfg["run"]:
        need = MAX_PROMPT_TOKENS + REPAIR_TOKENS + max(d["max_tokens"] for d in cfg["run"]["decodings"])
        if cfg["model"]["max_model_len"] < need:
            raise ValueError(f"max_model_len {cfg['model']['max_model_len']} is too small: the longest prompt, a repair "
                             f"turn and max_tokens need {need} tokens")
    cfg["run"].setdefault("name", Path(run_path).stem)
    return cfg


def workers_for(run: Dict[str, Any], condition: str) -> int:
    """Concurrent requests for a condition; control prompts are short, so more of them fit."""
    if condition in ("none", "demographics") and run.get("workers_control"):
        return int(run["workers_control"])
    return int(run.get("workers", RUN_DEFAULTS["workers"]))


def expand_conditions(conditions: Sequence[str], seeds: Sequence[int]) -> List[str]:
    """Validate conditions and expand ``remove_10`` to ``remove_10-s1``, ``remove_10-s2``, ..."""
    out: List[str] = []
    for c in conditions:
        if c in perturb.PERTURBATIONS:
            out.extend(perturb.condition_name(c, int(s)) for s in seeds)
        elif c in ("full", "demographics", "none") or perturb.parse_condition(c):
            out.append(c)
        else:
            raise ValueError(f"unknown condition {c!r}")
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate conditions: {out}")
    return out


def generation_config(model_cfg: Dict[str, Any], decoding: Dict[str, Any]) -> GenerationConfig:
    d = {k: v for k, v in decoding.items() if k != "name"}
    return GenerationConfig(model=model_cfg["served_name"], **d)


# --------------------------------------------------------------------------- personas


def select_pids(spec: Dict[str, Any], all_pids: Sequence[int]) -> List[int]:
    """Persona ids for a run. ``spec``: {select: all} | {select: random, n, seed} |
    {select: list, pids: [...]} | {select: file, path} (one pid per line; a relative path is
    resolved against the repo root, which is the code snapshot inside a job)."""
    pids = sorted(int(p) for p in all_pids)
    kind = (spec or {}).get("select", "all")
    if kind == "all":
        return pids
    if kind == "random":
        n = int(spec["n"])
        rng = np.random.default_rng(int(spec.get("seed", 0)))
        return sorted(int(p) for p in rng.choice(pids, size=min(n, len(pids)), replace=False))
    if kind == "list":
        wanted = {int(p) for p in spec["pids"]}
        return [p for p in pids if p in wanted]
    if kind == "file":
        path = Path(spec["path"])
        with open(path if path.is_absolute() else CODE_ROOT / path, encoding="utf-8") as f:
            wanted = {int(line.strip()) for line in f if line.strip() and not line.startswith("#")}
        missing = wanted - set(pids)
        if missing:
            raise ValueError(f"{path}: unknown pids {sorted(missing)[:5]}")
        return [p for p in pids if p in wanted]
    raise ValueError(f"unknown persona selection {kind!r}")


def chunk(items: Sequence[Any], index: int, count: int) -> List[Any]:
    """Contiguous chunk ``index`` (0-based) of ``count`` near-equal chunks."""
    if count < 1 or not (0 <= index < count):
        raise ValueError(f"bad chunk {index}/{count}")
    n = len(items)
    start = (n * index) // count
    end = (n * (index + 1)) // count
    return list(items[start:end])


def parse_chunk(spec: Optional[str]):
    """'i/n' -> (i, n) or None."""
    if not spec:
        return None
    i, n = spec.split("/")
    return int(i), int(n)
