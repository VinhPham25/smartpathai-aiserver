import json
from collections import Counter
from itertools import count
from types import SimpleNamespace

import helpers
from tests.test_mcq_shuffle import FakeSession

MCQ_OPTIONS = ["A) Mitochondria", "B) Ribosome", "C) Golgi apparatus", "D) Lysosome"]


def _fake_llm(prompts, unique=True):
    """Answer each prompt with JSON of the type it asks for, recording the prompts."""
    n = count()

    def invoke(msgs):
        prompt = msgs[0].content
        prompts.append(prompt)
        i = next(n) if unique else 0
        # Check open-ended first: its prompt says "not yes/no or multiple choice"
        if "written response" in prompt:
            body = {"type": "open_ended", "question": f"Explain {i}", "correct_answer": "An explanation", "options": []}
        elif "true/false" in prompt:
            answer = "T" if "MUST be TRUE" in prompt else "F"
            body = {"type": "tf", "question": f"Statement {i}", "correct_answer": answer, "options": []}
        else:
            body = {"type": "mcq", "question": f"Which organelle {i}?", "correct_answer": "A", "options": MCQ_OPTIONS}
        return SimpleNamespace(content=json.dumps({**body, "explanation": "Because."}))

    return SimpleNamespace(invoke=invoke)


def _generate(monkeypatch, n, question_type=None, unique=True):
    prompts = []
    monkeypatch.setattr(helpers, "get_driver", lambda: SimpleNamespace(session=FakeSession, close=lambda: None))
    monkeypatch.setattr(helpers, "get_single_node_context", lambda *a, **k: {
        "context": "ctx", "node_name": "Cell", "node_identifier": "Cell",
        "node_type": "Concept", "confidence_score": 0.5, "concept_id": "c1",
    })
    monkeypatch.setattr(helpers, "update_topic_exposure", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(helpers, "ChatOpenAI", lambda **k: _fake_llm(prompts, unique))
    return helpers.generate_langchain_questions("g1", num_questions=n, question_type=question_type), prompts


def test_mixed_mode_uses_every_type_evenly(monkeypatch):
    # Before the fix, every question copied question 1's type
    questions, _ = _generate(monkeypatch, 6)
    assert Counter(q["format"] for q in questions) == {"mcq": 2, "tf": 2, "open_ended": 2}


def test_requested_type_is_respected(monkeypatch):
    for kind in ("mcq", "tf", "open_ended"):
        questions, _ = _generate(monkeypatch, 4, question_type=kind)
        assert {q["format"] for q in questions} == {kind}


def test_repeated_questions_are_skipped(monkeypatch):
    questions, prompts = _generate(monkeypatch, 5, question_type="mcq", unique=False)
    assert len(questions) == 1  # every reply repeats the first question
    assert len(prompts) > 1  # it kept trying with other attempts


def test_true_false_asks_for_both_answers(monkeypatch):
    questions, prompts = _generate(monkeypatch, 40, question_type="tf")
    answers = Counter(q["correct_answer"] for q in questions)
    # 40 coin flips all landing the same way: 2 * 0.5**40 ≈ 2e-12
    assert answers["T"] > 0 and answers["F"] > 0
    assert any("MUST be FALSE" in p for p in prompts)
