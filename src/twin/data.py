"""Dataset paths, loaders, and the persona JSON -> text renderer.

All file access goes through :func:`data_dir` (env ``TWIN_DATA_DIR``) and
:func:`results_dir` (env ``TWIN_RESULTS_DIR``) so the same code runs locally
and on the cluster.

The renderer (:func:`format_question_text`, :func:`render_persona_text`) is a
verbatim port of ``text_simulation/convert_persona_to_text.py`` from the
dataset authors' repository (tianyipeng-lab/Digital-Twin-Simulation).  It must
reproduce the dataset's ``wave1_3_persona_text`` byte for byte
(``tests/test_renderer_roundtrip.py``), so that perturbed and unperturbed
prompts differ only by the perturbation.

Adapted from tianyipeng-lab/Digital-Twin-Simulation (Apache License 2.0) and changed for this
project; see NOTICE.
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------- paths


def data_dir() -> Path:
    """Root of the Twin-2K-500 dataset copy."""
    return Path(os.environ.get("TWIN_DATA_DIR", REPO_ROOT / "Twin-2K-500")).expanduser()


def results_dir() -> Path:
    """Root for run outputs: runs/<name>/ and summary/<name>/."""
    return Path(os.environ.get("TWIN_RESULTS_DIR", REPO_ROOT / "results")).expanduser()


def catalog_path() -> Path:
    return data_dir() / "question_catalog_and_human_response_csv" / "question_catalog.json"


def wave13_csv_path() -> Path:
    return data_dir() / "question_catalog_and_human_response_csv" / "wave1_3_response.csv"


def wave4_csv_path() -> Path:
    return data_dir() / "question_catalog_and_human_response_csv" / "wave4_response.csv"


def wave_split_files() -> List[str]:
    files = sorted(glob.glob(str(data_dir() / "wave_split" / "chunks" / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no wave_split parquet files under {data_dir()}")
    return files


def formatted_mapping_path() -> Path:
    return data_dir() / "LLM_simulation_results" / "wave4_formatted_to_catalog_mapping.json"


def gpt41mini_formatted_csv_path() -> Path:
    return (
        data_dir()
        / "LLM_simulation_results"
        / "GPT4.1-mini-simulation-llm-vs-human"
        / "responses_llm_imputed_formatted.csv"
    )


# --------------------------------------------------------------------------- loaders


def load_catalog() -> List[Dict[str, Any]]:
    with open(catalog_path(), encoding="utf-8") as f:
        return json.load(f)


HOLDOUT_SOURCE = "wave4_Q_wave1_3_A"


def holdout_question_index(catalog: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    """QuestionID -> catalog entry for the 85 holdout (wave 4) questions."""
    cat = catalog if catalog is not None else load_catalog()
    return {q["QuestionID"]: q for q in cat if q.get("source") == HOLDOUT_SOURCE}


def load_wave13_responses() -> pd.DataFrame:
    """Numeric wave 1-3 responses (2058 x 760), indexed by pid. Columns stay as read
    (object dtype where the CSV holds text); the scorer coerces what it needs."""
    return pd.read_csv(wave13_csv_path(), low_memory=False).set_index("pid")


def load_wave4_responses() -> pd.DataFrame:
    """Numeric wave 4 responses (2058 x 126), indexed by pid."""
    return pd.read_csv(wave4_csv_path(), low_memory=False).set_index("pid")


def load_formatted_mapping() -> Dict[str, str]:
    """formatted column name (authors' LLM-simulation CSVs) -> catalog CSV column."""
    with open(formatted_mapping_path(), encoding="utf-8") as f:
        entries = json.load(f)
    return {e["formatted_column"]: e["catalog_csv_column"] for e in entries}


def load_formatted_csv(path: os.PathLike) -> pd.DataFrame:
    """Load one of the authors' ``responses_*_formatted.csv`` files and rename its
    columns to catalog CSV columns; indexed by pid. Row 1 of those files is a
    description row and is skipped (as in the original scorer)."""
    mapping = load_formatted_mapping()
    df = pd.read_csv(path, skiprows=[1], low_memory=False)
    df = df.rename(columns=mapping).rename(columns={"TWIN_ID": "pid"})
    df["pid"] = pd.to_numeric(df["pid"], errors="coerce")
    df = df.dropna(subset=["pid"]).astype({"pid": int}).set_index("pid")
    keep = [c for c in df.columns if c in set(mapping.values())]
    return df[keep]


def load_gpt41mini_predictions() -> pd.DataFrame:
    """The published GPT-4.1-mini (text persona, default setup) predictions, as
    catalog columns indexed by pid."""
    return load_formatted_csv(gpt41mini_formatted_csv_path())


WAVE_SPLIT_COLUMNS = (
    "pid",
    "wave1_3_persona_text",
    "wave1_3_persona_json",
    "wave4_Q_wave1_3_A",
    "wave4_Q_wave4_A",
)


def iter_wave_split(columns: Optional[Sequence[str]] = None,
                    pids: Optional[Iterable[int]] = None) -> Iterator[Dict[str, Any]]:
    """Yield wave_split rows as dicts, 32 rows at a time (memory-friendly).

    JSON columns are returned as raw strings; use :func:`parse_blocks`.
    """
    import pyarrow.parquet as pq

    cols = list(columns) if columns is not None else list(WAVE_SPLIT_COLUMNS)
    if "pid" not in cols:
        cols = ["pid"] + cols
    wanted = set(int(p) for p in pids) if pids is not None else None
    for path in wave_split_files():
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=cols):
            for row in batch.to_pylist():
                if wanted is None or int(row["pid"]) in wanted:
                    yield row


def load_wave_split(columns: Optional[Sequence[str]] = None,
                    pids: Optional[Iterable[int]] = None) -> pd.DataFrame:
    """All requested wave_split rows as a DataFrame indexed by pid."""
    rows = list(iter_wave_split(columns, pids))
    return pd.DataFrame(rows).set_index("pid")


def parse_blocks(raw: Any) -> List[Dict[str, Any]]:
    """Parse a persona / holdout JSON column value into a list of blocks."""
    if isinstance(raw, (list, dict)):
        data = raw
    else:
        content = str(raw).strip()
        if content.startswith('"') and content.endswith('"'):
            content = content[1:-1].replace('\\"', '"')
        data = json.loads(content)
    if isinstance(data, dict) and "Elements" in data:
        data = data["Elements"]
    if not isinstance(data, list):
        raise ValueError("persona JSON is neither a list of blocks nor a dict with 'Elements'")
    return data


def iter_questions(blocks: Sequence[Dict[str, Any]],
                   include_descriptive: bool = True) -> Iterator[Dict[str, Any]]:
    """Walk blocks (and nested Branch elements) and yield question dicts in order."""
    for element in blocks:
        etype = element.get("ElementType", "Block")
        if etype == "Block":
            for q in element.get("Questions", []):
                if not include_descriptive and q.get("QuestionType") == "DB":
                    continue
                yield q
        elif etype == "Branch":
            yield from iter_questions(element.get("Elements", []), include_descriptive)


# --------------------------------------------------------------------------- renderer (verbatim port)


def strip_html(text: Any) -> str:
    """Strip HTML tags from text and normalize whitespace. Handles non-string inputs."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = text.replace("&nbsp;", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _format_question_text_Matrix(question: dict, with_answers: bool = False) -> str:
    columns = question.get("Columns", [])
    answers = question.get("Answers", {}) or {}
    out: List[str] = []
    out.append("Question Type: Matrix\n")
    if columns:
        out.append("Options:\n")
        for i, column_text in enumerate(columns, 1):
            out.append(f"  {i} = {strip_html(column_text)}\n")

        rows = question.get("Rows", [])
        selected_texts = answers.get("SelectedText", [])
        selected_positions = answers.get("SelectedByPosition", [])

        for i, row_text_content in enumerate(rows):
            row_display_id = str(i + 1)
            out.append(f"{row_display_id}. {strip_html(row_text_content)}\n")

            answer_detail = "[No Answer Provided]"
            if i < len(selected_positions) and i < len(selected_texts):
                answer_detail = f"{selected_positions[i]} - {strip_html(selected_texts[i])}"
            if with_answers:
                out.append(f"Answer: {answer_detail}\n")
            else:
                out.append("Answer: [Masked]\n")
        out.append("\n")
    return "".join(out)


def _format_question_text_MC(question: dict, with_answers: bool = False) -> str:
    options = question.get("Options", [])
    answers = question.get("Answers", {}) or {}
    out: List[str] = []
    selector = question.get("Settings", {}).get("Selector")
    if selector == "MAVR" or selector == "MAHR":
        out.append("Question Type: Multiple Choice\n")
    elif selector == "SAVR" or selector == "SAHR":
        out.append("Question Type: Single Choice\n")
    if options:
        out.append("Options:\n")
        for i, option_text in enumerate(options, 1):
            out.append(f"  {i} - {strip_html(option_text)}\n")

        selected_positions = answers.get("SelectedByPosition", [])
        selected_texts = answers.get("SelectedText", [])
        if with_answers:
            if selected_positions is not None:
                if selector == "SAVR" or selector == "SAHR":
                    selected_positions = [selected_positions]
                    selected_texts = [selected_texts]
                for i, selected_position in enumerate(selected_positions):
                    if i < len(selected_texts):
                        out.append(f"Answer: {selected_position} - {strip_html(selected_texts[i])}\n")
            else:
                out.append("Answer: [No Answer Provided]\n")
        else:
            out.append("Answer: [Masked]\n")

    out.append("\n")
    return "".join(out)


def _format_question_text_TE(question: dict, with_answers: bool = False) -> str:
    settings = question.get("Settings", {})
    answers = question.get("Answers", {}) or {}
    out: List[str] = []

    selector = settings.get("Selector")
    if selector == "FORM":
        out.append("Question Type: Text Entry (Form)\n")
    else:
        out.append("Question Type: Text Entry\n")

    if selector == "FORM":
        form_rows = question.get("Rows", [])
        form_answers_text = answers.get("Text", [])  # list of {row_label: value}

        answer_lookup: Dict[str, Any] = {}
        for ans_item in form_answers_text or []:
            if isinstance(ans_item, dict):
                answer_lookup.update(ans_item)

        for row_label in form_rows:
            clean_row_label = strip_html(row_label)
            answer_value = strip_html(str(answer_lookup.get(row_label, "[No Answer Provided]")))
            if with_answers:
                out.append(f"{clean_row_label}: {answer_value}\n")
            else:
                out.append(f"{clean_row_label}: [Masked]\n")

    elif selector == "SL" or selector == "ML":
        text_answer = answers.get("Text")
        if with_answers:
            if text_answer is not None:
                out.append(f"Answer: {strip_html(str(text_answer))}\n")
            else:
                out.append("Answer: [No Answer Provided]\n")
        else:
            out.append("Answer: [Masked]\n")
    out.append("\n")
    return "".join(out)


def _format_question_text_Slider(question: dict, with_answers: bool = False) -> str:
    answers = question.get("Answers", {}) or {}
    out: List[str] = []
    values = answers.get("Values")
    out.append("Question Type: Slider\n")
    if values:
        statements = question.get("Statements")
        for i, value_item in enumerate(values):
            statement_text_content = statements[i]
            stmt_display_id = str(i + 1)
            if statement_text_content == "":
                statement_text_content = "[No Statement Needed]"
            out.append(f"{stmt_display_id}. {strip_html(statement_text_content)}\n")
            if with_answers:
                out.append(f"Answer: {strip_html(str(value_item))}\n")
            else:
                out.append("Answer: [Masked]\n")
    else:
        out.append("Answer: [No Answer Provided]\n")
    out.append("\n")
    return "".join(out)


def _format_question_text_DB(question: dict, with_answers: bool = False) -> str:
    return "[Descriptive Information]\n\n"


def format_question_text(question: dict, with_answers: bool = False) -> str:
    """One question (and, if ``with_answers``, its answers) in the dataset's text format.

    With ``with_answers=False`` every answer slot reads ``[Masked]`` (the prompt
    format used by the authors' simulation pipeline).  Note: a Slider question
    without ``Answers.Values`` renders as ``Answer: [No Answer Provided]`` even
    when masking; :mod:`twin.prompts` keeps the original answers on the question
    dicts it formats, so holdout sliders are rendered with their statements.
    """
    question_text = strip_html(question.get("QuestionText", ""))
    if question_text is None:
        question_text = ""

    qtype = question.get("QuestionType")
    if qtype == "Matrix":
        body = _format_question_text_Matrix(question, with_answers)
    elif qtype == "MC":
        body = _format_question_text_MC(question, with_answers)
    elif qtype == "TE":
        body = _format_question_text_TE(question, with_answers)
    elif qtype == "Slider":
        body = _format_question_text_Slider(question, with_answers)
    elif qtype == "DB":
        body = _format_question_text_DB(question, with_answers)
    else:
        raise ValueError(f"Unhandled question type: {qtype}")
    return question_text + "\n" + body


def render_persona_text(blocks: Sequence[Dict[str, Any]], demographic_only: bool = False) -> str:
    """Render persona blocks to the dataset's ``wave1_3_persona_text`` format.

    ``demographic_only`` renders the first block only (the authors' "demographic"
    variant: Demographics is always the first block).
    """
    lines: List[str] = []
    _extract(blocks, lines, demographic_only)
    return "".join(lines)


def _extract(elements: Sequence[Dict[str, Any]], lines: List[str], demographic_only: bool) -> None:
    for element in elements:
        etype = element.get("ElementType", "Block")
        if etype == "Block":
            if demographic_only and lines:
                continue
            for q in element.get("Questions", []):
                lines.append(format_question_text(q, with_answers=True))
        elif etype == "Branch":
            _extract(element.get("Elements", []), lines, demographic_only)


# --------------------------------------------------------------------------- CSV column expansion


def question_columns(question: Dict[str, Any]) -> List[str]:
    """CSV column names a question expands to (port of the catalog generator's
    ``get_csv_columns``); identical to the catalog's ``csv_columns``."""
    qid = question.get("QuestionID", "")
    qtype = question.get("QuestionType", "")
    settings = question.get("Settings", {}) or {}

    if question.get("is_descriptive") or qtype == "DB":
        return []

    if qtype == "MC":
        if settings.get("Selector", "") in ("MAVR", "MAHR"):
            return [f"{qid}_{i + 1}" for i in range(len(question.get("Options", [])))]
        return [qid]

    if qtype == "Matrix":
        if "StatementsID" in question:
            ids = question["StatementsID"]
        elif "RowsID" in question:
            ids = question["RowsID"]
        elif "Statements" in question:
            ids = [str(i + 1) for i in range(len(question["Statements"]))]
        elif "Rows" in question:
            ids = [str(i + 1) for i in range(len(question["Rows"]))]
        else:
            return [qid]
        return [f"{qid}_{rid}" for rid in ids]

    if qtype == "Slider":
        if "StatementsID" in question:
            ids = question["StatementsID"]
        elif "Statements" in question:
            stmts = question["Statements"]
            if len(stmts) > 1:
                ids = [str(i + 1) for i in range(len(stmts))]
            else:
                return [qid]
        else:
            return [qid]
        return [f"{qid}_{sid}" for sid in ids]

    if qtype == "TE":
        if settings.get("Selector", "") == "FORM":
            if "RowsID" in question:
                ids = question["RowsID"]
            elif "Rows" in question:
                ids = [str(i + 1) for i in range(len(question["Rows"]))]
            else:
                return [f"{qid}_TEXT"]
            return [f"{qid}_{rid}" for rid in ids]
        return [f"{qid}_TEXT"]

    return [qid]
