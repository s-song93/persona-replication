"""The renderer must reproduce ``wave1_3_persona_text`` byte for byte for every persona,
and column expansion must match the catalog."""
from twin import data
from .conftest import requires_data


@requires_data
def test_renderer_roundtrip_all_personas():
    n = 0
    mismatches = []
    for row in data.iter_wave_split(["pid", "wave1_3_persona_text", "wave1_3_persona_json"]):
        n += 1
        blocks = data.parse_blocks(row["wave1_3_persona_json"])
        if data.render_persona_text(blocks) != row["wave1_3_persona_text"]:
            mismatches.append(row["pid"])
    assert n == 2058
    assert mismatches == []


@requires_data
def test_demographics_only_is_first_block(persona_row):
    blocks = data.parse_blocks(persona_row["wave1_3_persona_json"])
    demo = data.render_persona_text(blocks, demographic_only=True)
    first_block_only = data.render_persona_text(blocks[:1])
    assert demo == first_block_only
    assert persona_row["wave1_3_persona_text"].startswith(demo)
    assert blocks[0]["BlockName"].strip() == "Demographics"


@requires_data
def test_question_columns_match_catalog():
    cat = data.load_catalog()
    for entry in cat:
        assert data.question_columns(entry) == entry["csv_columns"], entry["QuestionID"]
    holdout = data.holdout_question_index(cat)
    assert len(holdout) == 85


def test_strip_html():
    assert data.strip_html("<b>Hi</b>&nbsp; there  \n you") == "Hi there you"
    assert data.strip_html(None) == ""
    assert data.strip_html(0.0) == "0.0"


def test_format_masked_matrix():
    q = {"QuestionID": "X", "QuestionText": "T", "QuestionType": "Matrix",
         "Rows": ["r1", "r2"], "Columns": ["a", "b"], "Settings": {"Selector": "Likert"},
         "Answers": {"SelectedByPosition": [1, 2], "SelectedText": ["a", "b"]}}
    masked = data.format_question_text(q, with_answers=False)
    assert masked == "T\nQuestion Type: Matrix\nOptions:\n  1 = a\n  2 = b\n1. r1\nAnswer: [Masked]\n2. r2\nAnswer: [Masked]\n\n"
    shown = data.format_question_text(q, with_answers=True)
    assert "Answer: 1 - a\n" in shown and "Answer: 2 - b\n" in shown
