"""Single-question prompts for the mechanistic runs, and the four persona conditions.

Each prompt holds one single-choice holdout question (``build_prompt`` with one question id),
rendered with the chat template in non-thinking mode and followed by a fixed assistant prefix
that ends right before the option number. The next token is the answer, so logits over
the option digits are read at one fixed position, and one greedy token is the generated answer.

Conditions: ``own`` persona; ``none``; ``contrast`` (another participant who saw the same
question variant and answered far away on the scale); ``random`` (one other participant,
the same for all six tasks).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .. import data, prompts, score

TASKS: Dict[str, Tuple[str, ...]] = {
    "framing problem": ("QID157", "QID158"),
    "Allais": ("QID192", "QID193"),
    "outcome bias": ("QID161", "QID162"),
    "less is more": ("QID171", "QID172", "QID173"),
    "myside": ("QID194", "QID195"),
    "denominator neglect": ("QID196",),
}
TASK_NAMES = list(TASKS)
CONDITIONS = ("own", "none", "contrast", "random")
REGIONS = ("persona", "question", "answer")

ANSWER_PREFIX = ('{\n    "Q1": {\n    "Question Type": "Single Choice",\n    "Answers": {\n'
                 '        "SelectedByPosition": ')


@dataclass(frozen=True)
class Item:
    """One persona x task: which question variant it saw and what the participant answered."""
    pid: int
    task: str
    qid: str
    n_options: int
    human: int           # wave 1-3 answer, 1-based


def stream(*key: Any) -> np.random.Generator:
    digest = hashlib.sha256("|".join(["twin-mech", *map(str, key)]).encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def items_from_holdout(pid: int, holdout_blocks: Sequence[Dict[str, Any]]) -> Dict[str, Item]:
    qs = {q["QuestionID"]: q for q in data.iter_questions(holdout_blocks, include_descriptive=False)}
    out: Dict[str, Item] = {}
    for task, qids in TASKS.items():
        present = [q for q in qids if q in qs]
        if len(present) != 1:
            raise ValueError(f"pid {pid}: expected one variant of {task!r}, found {present}")
        q = qs[present[0]]
        out[task] = Item(pid, task, present[0], len(q["Options"]), int(q["Answers"]["SelectedByPosition"]))
    return out


def pick_contrast(item: Item, pool: Iterable[Item], rng: np.random.Generator) -> int:
    """pid of a participant with the same question variant whose answer is at least half the
    scale away (for two options: the other option); among those, uniform."""
    same = sorted((x for x in pool if x.qid == item.qid and x.pid != item.pid), key=lambda x: x.pid)
    need = int(np.ceil((item.n_options - 1) / 2))
    far = [x for x in same if abs(x.human - item.human) >= need]
    if not far:
        best = max(abs(x.human - item.human) for x in same)
        far = [x for x in same if abs(x.human - item.human) == best]
    return far[int(rng.integers(len(far)))].pid


@dataclass
class MechData:
    """Items of all participants, plus holdout/persona JSON for the prompts actually needed."""
    pids: List[int]
    items: Dict[int, Dict[str, Item]]
    contrast: Dict[Tuple[int, str], int]
    random_pid: Dict[int, int]
    holdout: Dict[int, List[Dict[str, Any]]] = field(repr=False, default_factory=dict)
    persona_raw: Dict[int, str] = field(repr=False, default_factory=dict)
    max_blocks: Optional[int] = None      # smoke tests: keep only the first N persona blocks

    def persona_blocks(self, pid: int) -> List[Dict[str, Any]]:
        blocks = data.parse_blocks(self.persona_raw[pid])
        return blocks[: self.max_blocks] if self.max_blocks else blocks

    def source_pid(self, pid: int, task: str, condition: str) -> Optional[int]:
        return {"own": pid, "none": None, "contrast": self.contrast[(pid, task)],
                "random": self.random_pid[pid]}[condition]

    def prompt(self, pid: int, task: str, condition: str) -> prompts.Prompt:
        src = self.source_pid(pid, task, condition)
        return prompts.build_prompt(self.persona_blocks(src) if src is not None else None, self.holdout[pid],
                                    persona_mode="none" if src is None else "full",
                                    question_ids=[self.items[pid][task].qid],
                                    meta={"pid": pid, "task": task, "condition": condition, "source_pid": src})


def load(pids: Sequence[int], seed: int, max_blocks: Optional[int] = None) -> MechData:
    wanted = set(int(p) for p in pids)
    items: Dict[int, Dict[str, Item]] = {}
    holdout: Dict[int, List[Dict[str, Any]]] = {}
    for row in data.iter_wave_split(["pid", "wave4_Q_wave1_3_A"]):
        pid, blocks = int(row["pid"]), data.parse_blocks(row["wave4_Q_wave1_3_A"])
        items[pid] = items_from_holdout(pid, blocks)
        if pid in wanted:
            holdout[pid] = blocks
    by_task = {t: [items[p][t] for p in sorted(items)] for t in TASK_NAMES}
    contrast = {(p, t): pick_contrast(items[p][t], by_task[t], stream("contrast", seed, p, t))
                for p in sorted(wanted) for t in TASK_NAMES}
    everyone = sorted(items)
    random_pid = {}
    for p in sorted(wanted):
        others = [q for q in everyone if q != p]
        random_pid[p] = others[int(stream("random", seed, p).integers(len(others)))]
    need = wanted | set(contrast.values()) | set(random_pid.values())
    raw = {int(r["pid"]): r["wave1_3_persona_json"] for r in data.iter_wave_split(["pid", "wave1_3_persona_json"], pids=need)}
    return MechData(sorted(wanted), items, contrast, random_pid, holdout, raw, max_blocks)


# --------------------------------------------------------------------------- rendering


@dataclass
class Encoded:
    ids: List[int]
    regions: Dict[str, Tuple[int, int]]      # region -> token span [start, end); persona may be empty

    @property
    def final(self) -> int:
        return len(self.ids) - 1


def chat_text(tokenizer, prompt: prompts.Prompt) -> str:
    return tokenizer.apply_chat_template(prompt.messages(), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) + ANSWER_PREFIX


def char_regions(text: str) -> Dict[str, Tuple[int, int]]:
    """Character spans of persona, question and answer prefix in the rendered chat."""
    q_start = text.rindex(prompts.GENERAL_LLM_INSTRUCTION) + len(prompts.GENERAL_LLM_INSTRUCTION)
    q_end = text.rindex("\n### Format Instructions:")
    a_start = len(text) - len(ANSWER_PREFIX)
    if not text.endswith(ANSWER_PREFIX) or not q_start < q_end < a_start:
        raise ValueError("unexpected prompt layout")
    persona = (0, 0)
    if prompts.COMBINED_PROMPT_HEADER in text:
        persona = (text.index(prompts.COMBINED_PROMPT_HEADER) + len(prompts.COMBINED_PROMPT_HEADER),
                   text.rindex(prompts.COMBINED_PROMPT_SEPARATOR))
    return {"persona": persona, "question": (q_start, q_end), "answer": (a_start, len(text))}


def encode(tokenizer, prompt: prompts.Prompt) -> Encoded:
    text = chat_text(tokenizer, prompt)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = np.array([s for s, _ in enc["offset_mapping"]])
    regions = {}
    for name, (a, b) in char_regions(text).items():
        idx = np.flatnonzero((starts >= a) & (starts < b))
        regions[name] = (int(idx[0]), int(idx[-1]) + 1) if len(idx) else (0, 0)
    if regions["answer"][1] != len(starts):
        raise ValueError("answer prefix is not the end of the prompt")
    return Encoded(list(enc["input_ids"]), regions)


def option_token_ids(tokenizer, n: int) -> List[int]:
    """Token id of each option number 1..n right after the answer prefix; every number must be
    exactly one token and must not merge with the prefix."""
    base = tokenizer(ANSWER_PREFIX, add_special_tokens=False)["input_ids"]
    out = []
    for k in range(1, n + 1):
        ids = tokenizer(ANSWER_PREFIX + str(k), add_special_tokens=False)["input_ids"]
        if ids[: len(base)] != base or len(ids) != len(base) + 1:
            raise ValueError(f"option {k} is not a single token after the answer prefix: {ids[len(base) - 1:]}")
        out.append(ids[-1])
    return out


def scaled_accuracy(qid: str, predicted: int, human: int) -> float:
    lo, hi = score.column_ranges()[qid]
    return 1.0 - abs(predicted - human) / (hi - lo)
