from twin import data, prompts
from .conftest import requires_data


def _answer_slots(q):
    t = q["QuestionType"]
    sel = (q.get("Settings") or {}).get("Selector", "")
    if t == "MC":
        return 1
    if t == "Matrix":
        return len(q.get("Rows", []))
    if t == "Slider":
        return len(q.get("Statements") or [""])
    if t == "TE":
        return len(q.get("Rows", [])) if sel == "FORM" else 1
    return 0


@requires_data
def test_full_prompt_structure(persona_row):
    persona = data.parse_blocks(persona_row["wave1_3_persona_json"])
    holdout = data.parse_blocks(persona_row["wave4_Q_wave1_3_A"])
    p = prompts.build_prompt(persona, holdout)
    non_db = [q for q in data.iter_questions(holdout, include_descriptive=False)]
    n = len(non_db)
    assert p.system == prompts.SYSTEM_PROMPT
    assert p.n_questions == n == len(p.questions)
    assert p.question_ids == [q["QuestionID"] for q in non_db]
    assert p.user.startswith(prompts.COMBINED_PROMPT_HEADER + persona_row["wave1_3_persona_text"] + prompts.COMBINED_PROMPT_SEPARATOR)
    section = p.user.split(prompts.COMBINED_PROMPT_SEPARATOR, 1)[1]
    assert section.startswith(prompts.GENERAL_LLM_INSTRUCTION)
    assert section.endswith(prompts.FORMAT_INSTRUCTIONS)
    body = section[len(prompts.GENERAL_LLM_INSTRUCTION):-len(prompts.FORMAT_INSTRUCTIONS)]
    assert "Q1:\n" in body and f"Q{n}:\n" in body and f"Q{n + 1}:\n" not in body
    assert body.count("[Masked]") == sum(_answer_slots(q) for q in non_db)
    assert "[No Answer Provided]" not in body
    assert body.count("[Descriptive Information]") == sum(1 for q in data.iter_questions(holdout) if q["QuestionType"] == "DB")
    # no respondent answer leaks into the question section
    for q in non_db:
        ans = q.get("Answers", {})
        if q["QuestionType"] == "TE" and isinstance(ans.get("Text"), str) and ans["Text"]:
            assert f"Answer: {ans['Text']}\n" not in body


@requires_data
def test_question_section_independent_of_answers(persona_row):
    persona = data.parse_blocks(persona_row["wave1_3_persona_json"])
    a = prompts.build_prompt(persona, data.parse_blocks(persona_row["wave4_Q_wave1_3_A"]))
    b = prompts.build_prompt(persona, data.parse_blocks(persona_row["wave4_Q_wave4_A"]))
    assert a.user == b.user and a.question_ids == b.question_ids


@requires_data
def test_persona_modes(persona_row):
    persona = data.parse_blocks(persona_row["wave1_3_persona_json"])
    holdout = data.parse_blocks(persona_row["wave4_Q_wave1_3_A"])
    full = prompts.build_prompt(persona, holdout, persona_mode="full")
    demo = prompts.build_prompt(persona, holdout, persona_mode="demographics")
    none = prompts.build_prompt(None, holdout, persona_mode="none")
    demo_text = data.render_persona_text(persona, demographic_only=True)
    assert demo.user == prompts.COMBINED_PROMPT_HEADER + demo_text + prompts.COMBINED_PROMPT_SEPARATOR + full.user.split(prompts.COMBINED_PROMPT_SEPARATOR, 1)[1]
    assert "Which part of the United States do you currently live in?" in demo.user
    assert "Is talkative" not in demo.user
    assert none.system == prompts.SYSTEM_PROMPT_NO_PERSONA
    assert none.user == prompts.NO_PERSONA_HEADER + full.user.split(prompts.COMBINED_PROMPT_SEPARATOR, 1)[1]
    assert "Persona Profile" not in none.user
    assert full.question_ids == demo.question_ids == none.question_ids
    custom = prompts.build_prompt(None, holdout, persona_text="X\n\n")
    assert custom.user.startswith(prompts.COMBINED_PROMPT_HEADER + "X\n\n" + prompts.COMBINED_PROMPT_SEPARATOR)


@requires_data
def test_question_subset_and_reasoning(persona_row):
    persona = data.parse_blocks(persona_row["wave1_3_persona_json"])
    holdout = data.parse_blocks(persona_row["wave4_Q_wave1_3_A"])
    non_db = [q for q in data.iter_questions(holdout, include_descriptive=False)]
    mc = next(q for q in non_db if q["QuestionType"] == "MC" and not q["QuestionID"].startswith("QID9_"))
    single = prompts.build_prompt(persona, holdout, question_ids=[mc["QuestionID"]])
    assert single.question_ids == [mc["QuestionID"]]
    body = single.user.split(prompts.COMBINED_PROMPT_SEPARATOR, 1)[1]
    assert body.endswith(prompts.FORMAT_INSTRUCTIONS)
    body = body[len(prompts.GENERAL_LLM_INSTRUCTION):-len(prompts.FORMAT_INSTRUCTIONS)]
    assert "Q1:\n" in body and "Q2:\n" not in body
    assert "[Descriptive Information]" not in body
    assert body.count("[Masked]") == 1
    pricing = prompts.build_prompt(persona, holdout, question_ids=["QID9_1"])
    assert pricing.question_ids == ["QID9_1"]
    assert "[Descriptive Information]" in pricing.user  # the pricing intro block text
    reasoning = prompts.build_prompt(persona, holdout, include_reasoning=True)
    assert '"Reasoning": "Concise reasoning for the answer"' in reasoning.user
    assert '"Reasoning"' not in single.user
    try:
        prompts.build_prompt(persona, holdout, question_ids=["QID_NOPE"])
    except KeyError:
        pass
    else:
        raise AssertionError("unknown question id should raise")


def test_messages_and_index():
    q = {"QuestionID": "QID1", "QuestionText": "T", "QuestionType": "MC", "Options": ["a", "b"],
         "Settings": {"Selector": "SAVR"}, "Answers": {"SelectedByPosition": 1, "SelectedText": "a"}}
    holdout = [{"ElementType": "Block", "BlockName": "B", "Questions": [q]}]
    p = prompts.build_prompt(None, holdout, persona_mode="none")
    msgs = p.messages()
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert p.question_index()["QID1"]["Options"] == ["a", "b"]
    assert "Answers" not in p.questions[0]
    assert "Answer: [Masked]" in p.user and "Answer: 1 - a" not in p.user
