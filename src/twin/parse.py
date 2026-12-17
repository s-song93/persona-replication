"""Parse and validate model answers; repair prompt; answers -> catalog CSV columns.

The model is asked for a JSON object ``{"Q1": {"Question Type": ..., "Answers": {...}}, ...}``.
:func:`parse_response` extracts that object from the raw completion (fenced or bare,
reasoning tags stripped), maps every ``Qn`` to its question, validates and coerces the
answer into the dataset's canonical ``Answers`` shape, and reports one error per
question that could not be recovered.  Validation is stricter than the authors'
post-processor (which only checked JSON types): positions must be within range,
matrix/slider lists must have the right length, and numeric text entries must parse.

:func:`answers_to_columns` converts canonical answers into the catalog CSV columns
that :mod:`twin.score` consumes (same expansion rules as the dataset's CSVs).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import pandas as pd

from .data import question_columns, strip_html

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_LEADING_INT_RE = re.compile(r"^\s*(\d+)\s*(?:[-.:)]|$)")
_KEY_RE = re.compile(r"^\s*[Qq]\s*[_\-]?\s*(\d+)\s*$")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


# --------------------------------------------------------------------------- results


@dataclass
class QuestionError:
    key: str
    question_id: str
    message: str

    def __str__(self) -> str:
        return f"{self.key} ({self.question_id}): {self.message}"


@dataclass
class ParsedResponse:
    answers: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # QuestionID -> canonical Answers
    errors: List[QuestionError] = field(default_factory=list)
    raw: Optional[Dict[str, Any]] = None
    key_to_qid: Dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def error_keys(self) -> List[str]:
        return [e.key for e in self.errors]

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "answers": self.answers,
                "errors": [{"key": e.key, "question_id": e.question_id, "message": e.message} for e in self.errors]}


# --------------------------------------------------------------------------- JSON extraction


def _try_json(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    fixed = _TRAILING_COMMA_RE.sub(r"\1", s)
    fixed = fixed.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        return None


_QID_KEY_RE = re.compile(r"^\s*QID\d+", re.IGNORECASE)


def _looks_like_answers(obj: Any) -> bool:
    return isinstance(obj, dict) and any(_KEY_RE.match(str(k)) or _QID_KEY_RE.match(str(k)) for k in obj)


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """Find the answer object in a completion. Order: fenced blocks, then the widest
    ``{...}`` span, then raw_decode from each ``{``. Returns None if nothing parses."""
    if not text:
        return None
    text = _THINK_RE.sub("", text)
    candidates: List[Any] = []
    for m in _FENCE_RE.finditer(text):
        obj = _try_json(m.group(1).strip())
        if isinstance(obj, dict):
            candidates.append(obj)
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        obj = _try_json(text[first:last + 1])
        if isinstance(obj, dict):
            candidates.append(obj)
    if not candidates:
        decoder = json.JSONDecoder()
        pos = text.find("{")
        while pos != -1 and len(candidates) == 0:
            try:
                obj, _ = decoder.raw_decode(_TRAILING_COMMA_RE.sub(r"\1", text[pos:]))
                if isinstance(obj, dict):
                    candidates.append(obj)
            except json.JSONDecodeError:
                pass
            pos = text.find("{", pos + 1)
    for obj in candidates:
        if _looks_like_answers(obj):
            return obj
        # one level of nesting, e.g. {"answers": {"Q1": ...}}
        for v in obj.values():
            if _looks_like_answers(v):
                return v
    return candidates[0] if candidates else None


# --------------------------------------------------------------------------- coercion helpers


def _to_int(x: Any) -> Optional[int]:
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return int(x) if math.isfinite(x) and float(x).is_integer() else None
    if isinstance(x, str):
        s = x.strip()
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        if re.fullmatch(r"-?\d+\.0+", s):
            return int(float(s))
        m = _LEADING_INT_RE.match(s)
        if m:
            return int(m.group(1))
    return None


def _to_number(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, str):
        s = x.replace(",", "").replace("$", "").replace("%", "").strip()
        m = _NUMBER_RE.search(s)
        if m:
            return float(m.group(0))
    return None


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", strip_html(s)).strip().lower()


def _match_option(text: Any, options: Sequence[str]) -> Optional[int]:
    """1-based position of ``text`` among ``options`` (exact after normalisation, or
    the "N - text" form, or a unique prefix/containment match)."""
    if text is None:
        return None
    t = _norm(text)
    if not t:
        return None
    normed = [_norm(o) for o in options]
    if t in normed:
        return normed.index(t) + 1
    m = re.match(r"^(\d+)\s*[-=:.)]\s*(.*)$", t)
    if m:
        pos = int(m.group(1))
        if 1 <= pos <= len(options) and (not m.group(2) or m.group(2) == normed[pos - 1]):
            return pos
    hits = [i for i, o in enumerate(normed) if o and (o.startswith(t) or t.startswith(o))]
    if len(hits) == 1:
        return hits[0] + 1
    return None


def _as_list(x: Any) -> Optional[list]:
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _fmt_number(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


# --------------------------------------------------------------------------- per-type validation


def _answers_payload(item: Any) -> Optional[Dict[str, Any]]:
    """The ``Answers`` dict of one response item (tolerates a bare answers dict)."""
    if not isinstance(item, dict):
        return None
    ans = item.get("Answers")
    if ans is None:
        ans = item.get("answers")
    if isinstance(ans, dict):
        return ans
    if any(k in item for k in ("SelectedByPosition", "SelectedText", "Values", "Text")):
        return item
    return None


def validate_answer(question: Dict[str, Any], item: Any) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate one response item for ``question``. Returns (canonical Answers, None)
    or (None, error message)."""
    if item is None:
        return None, "answer is null"
    ans = _answers_payload(item)
    if ans is None:
        return None, "no 'Answers' object"
    qtype = question.get("QuestionType")
    settings = question.get("Settings", {}) or {}
    selector = settings.get("Selector", "")

    if qtype == "MC":
        options = question.get("Options", [])
        n = len(options)
        if selector in ("MAVR", "MAHR"):
            raw_pos = _as_list(ans.get("SelectedByPosition"))
            positions: List[int] = []
            if raw_pos is not None:
                for p in raw_pos:
                    pi = _to_int(p)
                    if pi is None:
                        pi = _match_option(p, options)
                    if pi is None or not (1 <= pi <= n):
                        return None, f"position {p!r} not in 1-{n}"
                    positions.append(pi)
            else:
                for t in _as_list(ans.get("SelectedText")) or []:
                    pi = _match_option(t, options)
                    if pi is None:
                        return None, f"selected text {t!r} is not an option"
                    positions.append(pi)
            if not positions:
                return None, "no selection"
            positions = sorted(set(positions))
            return {"SelectedByPosition": positions, "SelectedText": [options[p - 1] for p in positions]}, None
        # single choice
        raw = ans.get("SelectedByPosition")
        if isinstance(raw, list):
            raw = raw[0] if len(raw) == 1 else None
        pos = _to_int(raw)
        if pos is None:
            pos = _match_option(ans.get("SelectedText"), options)
            if pos is None and raw is not None:
                pos = _match_option(raw, options)
        if pos is None:
            return None, "no valid SelectedByPosition (or matching SelectedText)"
        if not (1 <= pos <= n):
            return None, f"position {pos} not in 1-{n}"
        return {"SelectedByPosition": pos, "SelectedText": options[pos - 1]}, None

    if qtype == "Matrix":
        rows = question.get("Rows", [])
        columns = question.get("Columns", [])
        n_rows, n_cols = len(rows), len(columns)
        raw_pos = _as_list(ans.get("SelectedByPosition"))
        raw_txt = _as_list(ans.get("SelectedText"))
        positions = []
        if raw_pos is not None and len(raw_pos) == n_rows:
            for i, p in enumerate(raw_pos):
                pi = _to_int(p)
                if pi is None:
                    pi = _match_option(p, columns)
                if pi is None and raw_txt is not None and i < len(raw_txt):
                    pi = _match_option(raw_txt[i], columns)
                if pi is None or not (1 <= pi <= n_cols):
                    return None, f"row {i + 1}: position {p!r} not in 1-{n_cols}"
                positions.append(pi)
        elif raw_txt is not None and len(raw_txt) == n_rows:
            for i, t in enumerate(raw_txt):
                pi = _match_option(t, columns)
                if pi is None:
                    return None, f"row {i + 1}: selected text {t!r} is not a column"
                positions.append(pi)
        else:
            got = len(raw_pos) if raw_pos is not None else (len(raw_txt) if raw_txt is not None else 0)
            return None, f"expected {n_rows} positions (one per row), got {got}"
        return {"SelectedByPosition": positions, "SelectedText": [columns[p - 1] for p in positions]}, None

    if qtype == "Slider":
        statements = question.get("Statements") or [""]
        n = len(statements)
        rng = question.get("Range") or {}
        raw_vals = _as_list(ans.get("Values"))
        if raw_vals is None:
            raw_vals = _as_list(ans.get("Value"))
        if raw_vals is None or len(raw_vals) != n:
            got = 0 if raw_vals is None else len(raw_vals)
            return None, f"expected {n} value(s), got {got}"
        values: List[str] = []
        for i, v in enumerate(raw_vals):
            num = _to_number(v)
            if num is None:
                return None, f"value {i + 1}: {v!r} is not a number"
            lo, hi = rng.get("Min"), rng.get("Max")
            if lo is not None and hi is not None and not (float(lo) <= num <= float(hi)):
                return None, f"value {i + 1}: {num:g} outside {lo}-{hi}"
            values.append(_fmt_number(num))
        return {"Values": values}, None

    if qtype == "TE":
        if selector == "FORM":
            rows = question.get("Rows", [])
            raw_text = ans.get("Text")
            lookup: Dict[str, Any] = {}
            if isinstance(raw_text, dict):
                lookup.update(raw_text)
            elif isinstance(raw_text, list):
                for it in raw_text:
                    if isinstance(it, dict):
                        lookup.update(it)
                    else:
                        return None, "form answers must be a list of {row: text} objects"
            else:
                return None, "form answers must be a list of {row: text} objects"
            text_list = [{row: str(lookup.get(row, ""))} for row in rows]
            return {"Text": text_list}, None
        raw_text = ans.get("Text")
        if raw_text is None:
            raw_text = ans.get("Value", ans.get("Values"))
        if isinstance(raw_text, list) and len(raw_text) == 1:
            raw_text = raw_text[0]
        if raw_text is None or isinstance(raw_text, (list, dict)):
            return None, "no 'Text' value"
        text = str(raw_text).strip()
        if settings.get("ContentType") == "ValidNumber" and _to_number(text) is None:
            return None, f"text {text!r} is not a number"
        return {"Text": text}, None

    return None, f"unsupported question type {qtype!r}"


# --------------------------------------------------------------------------- response parsing


def _normalize_keys(raw: Dict[str, Any], qid_to_key: Dict[str, str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        ks = str(k)
        m = _KEY_RE.match(ks)
        if m:
            out.setdefault(f"Q{int(m.group(1))}", v)
        elif ks.strip() in qid_to_key:
            out.setdefault(qid_to_key[ks.strip()], v)
        elif isinstance(v, dict) and str(v.get("QuestionID", "")).strip() in qid_to_key:
            out.setdefault(qid_to_key[str(v["QuestionID"]).strip()], v)
    if not out:  # one level of wrapping, e.g. {"answers": {...}} or {"responses": {...}}
        for v in raw.values():
            if isinstance(v, dict):
                nested = _normalize_keys(v, qid_to_key)
                if nested:
                    return nested
    return out


def parse_response(text: str, questions: Union[Sequence[Dict[str, Any]], Any]) -> ParsedResponse:
    """Parse a completion against the prompt's question list.

    ``questions``: a :class:`twin.prompts.Prompt` or its ``questions`` list (non-DB
    question dicts in prompt order; Q1 is the first).
    """
    qlist = list(getattr(questions, "questions", questions))
    keys = [f"Q{i + 1}" for i in range(len(qlist))]
    key_to_qid = {k: q["QuestionID"] for k, q in zip(keys, qlist)}
    qid_to_key = {v: k for k, v in key_to_qid.items()}
    result = ParsedResponse(key_to_qid=key_to_qid)

    raw = extract_json(text or "")
    if raw is None:
        result.errors = [QuestionError(k, key_to_qid[k], "no JSON object found in the response") for k in keys]
        return result
    result.raw = raw
    items = _normalize_keys(raw, qid_to_key)
    for k, q in zip(keys, qlist):
        if k not in items:
            result.errors.append(QuestionError(k, q["QuestionID"], "missing"))
            continue
        canonical, err = validate_answer(q, items[k])
        if err is not None:
            result.errors.append(QuestionError(k, q["QuestionID"], err))
        else:
            result.answers[q["QuestionID"]] = canonical
    return result


def merge_repair(original: ParsedResponse, repaired: ParsedResponse) -> ParsedResponse:
    """Fold a repair-round parse into the original parse: repaired keys replace their
    errors; keys the repair did not fix keep the error reported by the repair round."""
    answers = dict(original.answers)
    failed = {e.key for e in original.errors}
    errors: List[QuestionError] = []
    repaired_errors = {e.key: e for e in repaired.errors}
    for e in original.errors:
        qid = e.question_id
        if qid in repaired.answers:
            answers[qid] = repaired.answers[qid]
        else:
            errors.append(repaired_errors.get(e.key, e))
    return ParsedResponse(answers=answers, errors=errors, raw=original.raw, key_to_qid=original.key_to_qid)


# --------------------------------------------------------------------------- repair prompt


_TYPE_LABEL = {"MC": "Single Choice", "Matrix": "Matrix", "Slider": "Slider", "TE": "Text Entry"}


def _expected_format(question: Dict[str, Any]) -> str:
    qtype = question.get("QuestionType")
    sel = (question.get("Settings", {}) or {}).get("Selector", "")
    if qtype == "MC" and sel in ("MAVR", "MAHR"):
        return f'{{"SelectedByPosition": [<positions 1-{len(question.get("Options", []))}>], "SelectedText": [<option texts>]}}'
    if qtype == "MC":
        return f'{{"SelectedByPosition": <integer 1-{len(question.get("Options", []))}>, "SelectedText": "<option text>"}}'
    if qtype == "Matrix":
        return (f'{{"SelectedByPosition": [<{len(question.get("Rows", []))} integers, one per row, each 1-'
                f'{len(question.get("Columns", []))}>], "SelectedText": [<the {len(question.get("Rows", []))} column texts>]}}')
    if qtype == "Slider":
        rng = question.get("Range") or {}
        n = len(question.get("Statements") or [""])
        return f'{{"Values": [<{n} number(s) as strings, each between {rng.get("Min", 0)} and {rng.get("Max", 100)}>]}}'
    if qtype == "TE" and sel == "FORM":
        return '{"Text": [{"<row label>": "<text>"}, ...]}'
    if qtype == "TE" and (question.get("Settings", {}) or {}).get("ContentType") == "ValidNumber":
        return '{"Text": "<a single number>"}'
    return '{"Text": "<text>"}'


def repair_prompt(parsed: ParsedResponse, questions: Union[Sequence[Dict[str, Any]], Any]) -> str:
    """User message asking for corrected answers to the failed questions only."""
    qlist = list(getattr(questions, "questions", questions))
    by_key = {f"Q{i + 1}": q for i, q in enumerate(qlist)}
    lines = ["Your previous response could not be processed for the following question(s):", ""]
    for e in parsed.errors:
        q = by_key.get(e.key)
        if q is None:
            continue
        sel = (q.get("Settings", {}) or {}).get("Selector", "")
        label = "Multiple Choice" if sel in ("MAVR", "MAHR") else _TYPE_LABEL.get(q.get("QuestionType"), q.get("QuestionType"))
        lines.append(f'- {e.key} ({label}): {e.message}. Expected "Answers" format: {_expected_format(q)}')
    keys = ", ".join(f'"{e.key}"' for e in parsed.errors)
    lines += ["",
              f"Please reply with a single valid JSON object containing ONLY the key(s) {keys}, each with the same "
              '{"Question Type": ..., "Answers": {...}} structure as before, answering as the same persona. '
              "Do not repeat the other questions and do not add any text outside the JSON object."]
    return "\n".join(lines)


# --------------------------------------------------------------------------- answers -> CSV columns


def answers_to_columns(answers: Dict[str, Dict[str, Any]],
                       question_index: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Canonical answers (QuestionID -> Answers) to catalog CSV column values.

    ``question_index``: QuestionID -> question dict (a prompt's ``question_index()``
    or :func:`twin.data.holdout_question_index`). Columns of unanswered questions are
    absent (NaN once in a frame)."""
    out: Dict[str, Any] = {}
    for qid, ans in answers.items():
        q = question_index.get(qid)
        if q is None or ans is None:
            continue
        cols = question_columns(q)
        qtype = q.get("QuestionType")
        settings = q.get("Settings", {}) or {}
        sel = settings.get("Selector", "")
        if qtype == "MC":
            if sel in ("MAVR", "MAHR"):
                chosen = set(ans.get("SelectedByPosition") or [])
                for i, c in enumerate(cols, 1):
                    if i in chosen:
                        out[c] = 1
            else:
                out[cols[0]] = ans.get("SelectedByPosition")
        elif qtype == "Matrix":
            for c, p in zip(cols, ans.get("SelectedByPosition") or []):
                out[c] = p
        elif qtype == "Slider":
            for c, v in zip(cols, ans.get("Values") or []):
                num = _to_number(v)
                if num is not None:
                    out[c] = num
        elif qtype == "TE":
            if sel == "FORM":
                lookup: Dict[str, Any] = {}
                for it in ans.get("Text") or []:
                    if isinstance(it, dict):
                        lookup.update(it)
                for c, row in zip(cols, q.get("Rows", [])):
                    if row in lookup:
                        out[c] = lookup[row]
            else:
                text = ans.get("Text")
                if settings.get("ContentType") == "ValidNumber":
                    num = _to_number(text)
                    if num is not None:
                        out[cols[0]] = num
                elif text is not None:
                    out[cols[0]] = text
    return out


def predictions_frame(records: Iterable[Tuple[int, Dict[str, Dict[str, Any]]]],
                      question_index: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """(pid, answers) records -> DataFrame of catalog columns indexed by pid."""
    rows = {}
    for pid, answers in records:
        rows[int(pid)] = answers_to_columns(answers, question_index)
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "pid"
    return df.sort_index()
