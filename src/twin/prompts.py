"""Prompt construction, faithful to the dataset authors' text-simulation pipeline.

The baseline prompt (``persona_mode="full"``, all holdout questions) is byte-identical
to what ``create_text_simulation_input.py`` + ``convert_question_json_to_text.py``
produced in the authors' repository, given the same persona text and holdout JSON:

    system:  SYSTEM_PROMPT (from text_simulation/configs/openai_config.yaml)
    user:    "## Persona Profile (This individual's past survey responses):\\n"
             + persona text
             + "\\n\\n---\\n## New Survey Question & Instructions (Please respond as the persona described above):\\n"
             + GENERAL_LLM_INSTRUCTION + "Q1:\\n" + question 1 (answers masked) + ... + FORMAT_INSTRUCTIONS

Extensions for this project:
* ``question_ids`` restricts the prompt to a subset (single-question prompts for the
  mechanistic runs); numbering restarts at Q1 within the subset.
* ``persona_mode`` in {"full", "demographics", "none"}: the demographics-only control
  renders the first (Demographics) block only; "none" drops the persona section and
  uses ``SYSTEM_PROMPT_NO_PERSONA``.
* ``persona_text`` lets callers pass an already rendered (e.g. perturbed) persona.

Adapted from tianyipeng-lab/Digital-Twin-Simulation (Apache License 2.0) and changed for this
project; see NOTICE.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .data import format_question_text, iter_questions, render_persona_text

PERSONA_MODES = ("full", "demographics", "none")

# --------------------------------------------------------------------------- verbatim strings

SYSTEM_PROMPT = (
    "You are an AI assistant. Your task is to answer the 'New Survey Question' as if you are the person "
    "described in the 'Persona Profile' (which consists of their past survey responses). \n"
    "Adhere to the persona by being consistent with their previous answers and stated characteristics. \n"
    "Follow all instructions provided for the new question carefully regarding the format of your answer.\n"
)

# Our no-persona control: same instructions minus the persona.
SYSTEM_PROMPT_NO_PERSONA = (
    "You are an AI assistant. Your task is to answer the 'New Survey Question' as if you were a person "
    "taking this survey. \n"
    "Follow all instructions provided for the new question carefully regarding the format of your answer.\n"
)

COMBINED_PROMPT_HEADER = "## Persona Profile (This individual's past survey responses):\n"
COMBINED_PROMPT_SEPARATOR = (
    "\n\n---\n## New Survey Question & Instructions (Please respond as the persona described above):\n"
)
NO_PERSONA_HEADER = "## New Survey Question & Instructions:\n"

GENERAL_LLM_INSTRUCTION = """Please answer the following questions as if you were taking this survey. The expected output is a JSON object and the format is provided in the end.
---

"""

_FORMAT_EXAMPLES = """
The question type can be one of the following:
1. Matrix
For Matrix questions, the answers should include two lists, one for the selected positions and one for the selected texts.
For example,

Would you support or oppose...
Question Type: Matrix
Options:
1 = Strongly oppose
2 = Somewhat oppose
3 = Neither oppose nor support
4 = Somewhat support
5 = Strongly support
1. Placing a tax on carbon emissions?
Answer: [Masked]
2. Ensuring 40% of all new clean energy infrastructure development spending goes to low-income communities?
Answer: [Masked]
3. Federal investments to ensure a carbon-pollution free electricity sector by 2035?
Answer: [Masked]
4. A 'Medicare for All' system in which all Americans would get healthcare from a government-run plan?
Answer: [Masked]
5. A 'public option', which would allow Americans to buy into a government-run healthcare plan if they choose to do so?
Answer: [Masked]
6. Immigration reforms that would provide a path to U.S. citizenship for undocumented immigrants currently in the United States?
Answer: [Masked]
7. A law that requires companies to provide paid family leave for parents?
Answer: [Masked]
8. A 2% tax on the assets of individuals with a net worth of more than $50 million?
Answer: [Masked]
9. Increasing deportations for those in the US illegally?
Answer: [Masked]
10. Offering seniors healthcare vouchers to purchase private healthcare plans in place of traditional medicare coverage?
Answer: [Masked]

Examples Answers:
{
    "Answers": {
        "SelectedByPosition": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5],
        "SelectedText": ["Strongly oppose", "Somewhat oppose", "Neither oppose nor support", "Somewhat support", "Strongly support", "Strongly oppose", "Somewhat oppose", "Neither oppose nor support", "Somewhat support", "Strongly support"]
    }
}

2. Single Choice
For Single Choice questions, the answers should include the selected position and the selected text.
For example,

Imagine that the U.S. is preparing for the outbreak of an unusual disease, which is expected to kill 600 people. Two alternative programs to combat the disease have been proposed. Assume that the exact scientific estimate of the consequences of the programs are as follows: If Program A is adopted, 400 people will die. If Program B is adopted, there is 1/3 probability that nobody people will die, and 2/3 probability that 600 people be die. Which of the two programs would you favor?
Question Type: Single Choice
Options:
1 - I strongly favor program A
2 - I favor program A
3 - I slightly favor program A
4 - I slightly favor program B
5 - I favor program B
6 - I strongly favor program B
Answer: [Masked]

Examples Answers:
{
    "Answers": {
        "SelectedByPosition": 1,
        "SelectedText": "I strongly favor program A"
    }
}

3. Slider
For Slider questions, the answers should simply include the a list of answers.
For example,

A panel of psychologist have interviewed and administered personality tests to 30 engineers and 70 lawyers, all successful in their respective fields. On the basis of this information, thumbnail descriptions of the 30 engineers and 70 lawyers have been written. Below is one description, chosen at random from the 100 available descriptions. Jack is a 45-year-old man. He is married and has four children. He is generally conservative, careful, and ambitious. He shows no interest in political and social issues and spends most of his free time on his many hobbies which include home carpentry, sailing, and mathematical puzzles. The probability that Jack is one of the 30 engineers in the sample of 100 is ___%. Please indicate the probability on a scale from 0 to 100.
Question Type: Slider
1. [No Statement Needed]
Answer: [Masked]

Examples Answers:
{
    "Answers": {
        "Values": ["55"],
    }
}

4. Text Entry
For Text Entry questions, the answers should simply include the text.
For example,

Question Type: Text Entry
Answer: [Masked]

Examples Answers:
{
    "Answers": {
        "Text": "70"
    }
}
"""

FORMAT_INSTRUCTIONS_WITH_REASONING = """
### Format Instructions:
In order to facilitate the postprocessing, you should generate string that can be parsed into a valid JSON object with the following format:
{
    "Q1": {
    "Question Type": "XX",
    "Reasoning": "Concise reasoning for the answer",
    "Answers": {
        see below
    }
    },
    "Q2": {
    "Question Type": "XX",
    "Reasoning": "Concise reasoning for the answer",
    "Answers": {
        see below
    }
    },
    ....
}
""" + _FORMAT_EXAMPLES

FORMAT_INSTRUCTIONS = """
### Format Instructions:
In order to facilitate the postprocessing, you should generate string that can be parsed into a valid JSON object with the following format:
{
    "Q1": {
    "Question Type": "XX",
    "Answers": {
        see below
    }
    },
    "Q2": {
    "Question Type": "XX",
    "Answers": {
        see below
    }
    },
    ....
}
""" + _FORMAT_EXAMPLES


def format_instructions(include_reasoning: bool = False) -> str:
    return FORMAT_INSTRUCTIONS_WITH_REASONING if include_reasoning else FORMAT_INSTRUCTIONS


# --------------------------------------------------------------------------- question preparation


def question_for_prompt(question: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of a question with the respondent's answers removed.

    Slider questions keep placeholder ``Values`` (one per statement) because the
    renderer only lists the statements when ``Values`` is non-empty; with
    ``with_answers=False`` every slot is printed as ``[Masked]`` anyway.
    """
    q = copy.deepcopy(question)
    answers = q.pop("Answers", None)
    q.pop("Original_Answers", None)
    q.pop("LLM_Reasoning", None)
    if q.get("QuestionType") == "Slider":
        statements = q.get("Statements") or [""]
        q["Statements"] = statements
        q["Answers"] = {"Values": [""] * len(statements)}
    return q


def select_questions(holdout_blocks: Sequence[Dict[str, Any]],
                     question_ids: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Questions (incl. descriptive ones) in prompt order.

    With ``question_ids`` only those questions are kept, plus the descriptive
    (DB) items of any block that contributes a selected question.
    """
    if question_ids is None:
        return list(iter_questions(holdout_blocks, include_descriptive=True))
    wanted = set(question_ids)
    out: List[Dict[str, Any]] = []
    for block in holdout_blocks:
        qs = block.get("Questions", []) if block.get("ElementType", "Block") == "Block" else \
            list(iter_questions(block.get("Elements", []), include_descriptive=True))
        if not any(q.get("QuestionID") in wanted for q in qs if q.get("QuestionType") != "DB"):
            continue
        for q in qs:
            if q.get("QuestionType") == "DB" or q.get("QuestionID") in wanted:
                out.append(q)
    found = {q["QuestionID"] for q in out if q.get("QuestionType") != "DB"}
    missing = wanted - found
    if missing:
        raise KeyError(f"holdout questions not found: {sorted(missing)}")
    return out


# --------------------------------------------------------------------------- prompt


@dataclass
class Prompt:
    system: str
    user: str
    question_ids: List[str]            # Q1..Qn -> QuestionID
    questions: List[Dict[str, Any]]    # non-DB question dicts (answers stripped), prompt order
    persona_mode: str = "full"
    include_reasoning: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_questions(self) -> int:
        return len(self.question_ids)

    def key(self, n: int) -> str:
        return f"Q{n}"

    def messages(self) -> List[Dict[str, str]]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.user}]

    def question_index(self) -> Dict[str, Dict[str, Any]]:
        return {q["QuestionID"]: q for q in self.questions}


def build_question_section(questions: Sequence[Dict[str, Any]], include_reasoning: bool = False):
    """``GENERAL_LLM_INSTRUCTION`` + numbered masked questions + format instructions.

    Returns (text, question_ids, prepared non-DB questions)."""
    parts: List[str] = [GENERAL_LLM_INSTRUCTION]
    qids: List[str] = []
    prepared: List[Dict[str, Any]] = []
    count = 0
    for q in questions:
        pq = question_for_prompt(q)
        if pq.get("QuestionType") == "DB":
            parts.append(format_question_text(pq, with_answers=False))
        else:
            count += 1
            parts.append(f"Q{count}:\n" + format_question_text(pq, with_answers=False))
            qids.append(pq["QuestionID"])
            prepared.append(pq)
    parts.append(format_instructions(include_reasoning))
    return "".join(parts), qids, prepared


def build_prompt(persona_blocks: Optional[Sequence[Dict[str, Any]]],
                 holdout_blocks: Sequence[Dict[str, Any]],
                 persona_mode: str = "full",
                 question_ids: Optional[Iterable[str]] = None,
                 include_reasoning: bool = False,
                 persona_text: Optional[str] = None,
                 meta: Optional[Dict[str, Any]] = None) -> Prompt:
    """Build the system/user prompt for one persona.

    persona_blocks: parsed ``wave1_3_persona_json`` (may be None for persona_mode="none"
                    or when ``persona_text`` is given).
    holdout_blocks: parsed ``wave4_Q_wave1_3_A`` (answers are ignored).
    """
    if persona_mode not in PERSONA_MODES:
        raise ValueError(f"persona_mode must be one of {PERSONA_MODES}, got {persona_mode!r}")
    questions = select_questions(holdout_blocks, question_ids)
    section, qids, prepared = build_question_section(questions, include_reasoning)

    if persona_mode == "none":
        system = SYSTEM_PROMPT_NO_PERSONA
        user = NO_PERSONA_HEADER + section
    else:
        if persona_text is None:
            if persona_blocks is None:
                raise ValueError("persona_blocks or persona_text is required for this persona_mode")
            persona_text = render_persona_text(persona_blocks, demographic_only=(persona_mode == "demographics"))
        system = SYSTEM_PROMPT
        user = COMBINED_PROMPT_HEADER + persona_text + COMBINED_PROMPT_SEPARATOR + section

    return Prompt(system=system, user=user, question_ids=qids, questions=prepared,
                  persona_mode=persona_mode, include_reasoning=include_reasoning, meta=dict(meta or {}))
