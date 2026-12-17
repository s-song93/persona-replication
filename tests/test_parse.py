import json

import numpy as np
import pandas as pd

from twin import data, parse, prompts
from .conftest import requires_data

MC = {"QuestionID": "QID158", "QuestionText": "Disease", "QuestionType": "MC",
      "Options": ["I strongly favor program A", "I favor program A", "I slightly favor program A",
                  "I slightly favor program B", "I favor program B", "I strongly favor program B"],
      "Settings": {"Selector": "SAHR"}}
MATRIX = {"QuestionID": "QID287", "QuestionText": "Support?", "QuestionType": "Matrix",
          "Rows": ["Carbon tax", "Medicare for all", "Vouchers"],
          "Columns": ["Strongly oppose", "Somewhat oppose", "Neither", "Somewhat support", "Strongly support"],
          "RowsID": ["1", "2", "10"], "Settings": {"Selector": "Likert", "SubSelector": "SingleAnswer"}}
SLIDER = {"QuestionID": "QID156", "QuestionText": "Jack", "QuestionType": "Slider", "Statements": [""],
          "Range": {"Min": 0, "Max": 100, "Ticks": 10}, "Settings": {"Selector": "HSLIDER"}}
TE = {"QuestionID": "QID164", "QuestionText": "How many", "QuestionType": "TE",
      "Settings": {"Selector": "SL", "ContentType": "ValidNumber"}}
QUESTIONS = [MC, MATRIX, SLIDER, TE]
INDEX = {q["QuestionID"]: q for q in QUESTIONS}

GOOD = {
    "Q1": {"Question Type": "Single Choice", "Answers": {"SelectedByPosition": 3, "SelectedText": "I slightly favor program A"}},
    "Q2": {"Question Type": "Matrix", "Answers": {"SelectedByPosition": [1, 4, 5],
                                                  "SelectedText": ["Strongly oppose", "Somewhat support", "Strongly support"]}},
    "Q3": {"Question Type": "Slider", "Answers": {"Values": ["55"]}},
    "Q4": {"Question Type": "Text Entry", "Answers": {"Text": "50"}},
}


def test_parse_fenced_and_bare():
    fenced = "Here you go:\n```json\n" + json.dumps(GOOD) + "\n```\nDone."
    r = parse.parse_response(fenced, QUESTIONS)
    assert r.ok and r.answers["QID158"]["SelectedByPosition"] == 3
    assert r.answers["QID287"]["SelectedByPosition"] == [1, 4, 5]
    assert r.answers["QID156"] == {"Values": ["55"]}
    assert r.answers["QID164"] == {"Text": "50"}
    bare = "<think>reasoning...</think>Sure. " + json.dumps(GOOD)[:-1] + ",}"  # trailing comma
    r2 = parse.parse_response(bare, QUESTIONS)
    assert r2.ok and r2.answers == r.answers


def test_lenient_coercions():
    resp = {
        "Q1": {"Answers": {"SelectedByPosition": "3", "SelectedText": ""}},
        "q2": {"Answers": {"SelectedText": ["Strongly oppose", "4 - Somewhat support", "strongly support"]}},
        "Q 3": {"Answers": {"Values": 42.0}},
        "Q4": {"Answers": {"Text": "$1,200 feet"}},
    }
    r = parse.parse_response(json.dumps(resp), QUESTIONS)
    assert r.ok, r.errors
    assert r.answers["QID158"]["SelectedByPosition"] == 3
    assert r.answers["QID287"]["SelectedByPosition"] == [1, 4, 5]
    assert r.answers["QID156"] == {"Values": ["42"]}
    assert r.answers["QID164"] == {"Text": "$1,200 feet"}
    cols = parse.answers_to_columns(r.answers, INDEX)
    assert cols == {"QID158": 3, "QID287_1": 1, "QID287_2": 4, "QID287_10": 5, "QID156": 42.0, "QID164_TEXT": 1200.0}
    # single choice given only as option text
    r3 = parse.parse_response(json.dumps({"Q1": {"Answers": {"SelectedText": "I favor program B"}}}), [MC])
    assert r3.ok and r3.answers["QID158"]["SelectedByPosition"] == 5


def test_strict_errors_and_repair():
    resp = {
        "Q1": {"Answers": {"SelectedByPosition": 9, "SelectedText": "x"}},
        "Q2": {"Answers": {"SelectedByPosition": [1, 2], "SelectedText": ["a", "b"]}},
        "Q3": {"Answers": {"Values": ["150"]}},
        # Q4 missing
    }
    r = parse.parse_response(json.dumps(resp), QUESTIONS)
    assert not r.ok
    assert r.error_keys == ["Q1", "Q2", "Q3", "Q4"]
    msgs = {e.key: e.message for e in r.errors}
    assert "not in 1-6" in msgs["Q1"] and "expected 3 positions" in msgs["Q2"]
    assert "outside 0-100" in msgs["Q3"] and msgs["Q4"] == "missing"
    rp = parse.repair_prompt(r, QUESTIONS)
    assert '"Q1", "Q2", "Q3", "Q4"' in rp and "Q2 (Matrix)" in rp and "ONLY" in rp
    repaired = parse.parse_response(json.dumps({
        "Q1": {"Answers": {"SelectedByPosition": 2, "SelectedText": "I favor program A"}},
        "Q2": {"Answers": {"SelectedByPosition": [2, 2, 2], "SelectedText": ["Somewhat oppose"] * 3}},
        "Q3": {"Answers": {"Values": ["abc"]}},
        "Q4": {"Answers": {"Text": "forty"}},
    }), QUESTIONS)
    merged = parse.merge_repair(r, repaired)
    assert merged.answers["QID158"]["SelectedByPosition"] == 2
    assert merged.answers["QID287"]["SelectedByPosition"] == [2, 2, 2]
    assert merged.error_keys == ["Q3", "Q4"]
    assert "not a number" in {e.key: e.message for e in merged.errors}["Q3"]


def test_no_json():
    r = parse.parse_response("I cannot answer this.", QUESTIONS)
    assert not r.ok and len(r.errors) == 4 and r.raw is None
    assert parse.extract_json("") is None


def test_keys_by_question_id_and_nesting():
    resp = {"answers": {"QID158": {"Answers": {"SelectedByPosition": 1, "SelectedText": "I strongly favor program A"}}}}
    r = parse.parse_response(json.dumps(resp), [MC])
    assert r.ok and r.answers["QID158"]["SelectedByPosition"] == 1


def test_predictions_frame():
    recs = [(2, {"QID158": {"SelectedByPosition": 2, "SelectedText": "x"}}),
            (1, {"QID156": {"Values": ["10"]}})]
    df = parse.predictions_frame(recs, INDEX)
    assert list(df.index) == [1, 2]
    assert df.loc[2, "QID158"] == 2 and np.isnan(df.loc[2, "QID156"]) and df.loc[1, "QID156"] == 10.0


@requires_data
def test_ground_truth_answers_round_trip_to_csv(persona_row, truth_frames):
    """Feeding a persona's own wave 1-3 answers through the parser reproduces its CSV row."""
    w13, _ = truth_frames
    holdout = data.parse_blocks(persona_row["wave4_Q_wave1_3_A"])
    p = prompts.build_prompt(None, holdout, persona_mode="none")
    fake = {}
    for n, q in enumerate(data.iter_questions(holdout, include_descriptive=False), 1):
        fake[f"Q{n}"] = {"Question Type": "XX", "Answers": q["Answers"]}
    r = parse.parse_response(json.dumps(fake), p)
    assert r.ok, r.errors[:5]
    cols = parse.answers_to_columns(r.answers, p.question_index())
    row = w13.loc[int(persona_row["pid"])]
    checked = 0
    for c, v in cols.items():
        truth = pd.to_numeric(row.get(c), errors="coerce")
        if isinstance(v, str):  # free text columns are stored as text in the CSV
            assert str(row.get(c)) == v or pd.isna(truth), c
            continue
        assert not pd.isna(truth), c
        assert float(truth) == float(v), c
        checked += 1
    assert checked >= 80
