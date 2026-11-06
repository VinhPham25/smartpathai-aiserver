import json
import re
from types import SimpleNamespace

import helpers

OPTIONS = ["A) Mitochondria", "B) Ribosome", "C) Golgi apparatus", "D) Lysosome"]
FAKE_MCQ = json.dumps({
    "type": "mcq",
    "question": "Which organelle produces ATP?",
    "correct_answer": "A",
    "explanation": "Mitochondria run cellular respiration.",
    "options": OPTIONS,
})


class FakeSession:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def run(self, *a, **k):
        return [{"node_identifier": "Mitochondria"}]


def _generate(monkeypatch, n):
    """Run generate_langchain_questions with Neo4j and the LLM faked out."""
    monkeypatch.setattr(helpers, "get_driver", lambda: SimpleNamespace(session=FakeSession, close=lambda: None))
    monkeypatch.setattr(helpers, "get_single_node_context", lambda *a, **k: {
        "context": "ctx", "node_name": "Mitochondria", "node_identifier": "Mitochondria",
        "node_type": "Concept", "confidence_score": 0.5, "concept_id": "c1",
    })
    # Vary the wording each call: the generator now skips repeated questions
    counter = iter(range(10_000))
    monkeypatch.setattr(helpers, "ChatOpenAI", lambda **k: SimpleNamespace(
        invoke=lambda msgs: SimpleNamespace(content=FAKE_MCQ.replace("produces ATP?", f"produces ATP ({next(counter)})?"))))
    return helpers.generate_langchain_questions("g1", num_questions=n, question_type="mcq")


def test_answer_letter_points_to_original_correct_choice(monkeypatch):
    questions = _generate(monkeypatch, 15)
    assert len(questions) == 15
    letters = set()
    for q in questions:
        choices = dict(re.findall(r"^([A-D])\) (.+)$", q["text"], re.M))
        assert sorted(choices) == ["A", "B", "C", "D"]
        assert sorted(choices.values()) == sorted(o[3:] for o in OPTIONS)
        assert choices[q["correct_answer"]] == "Mitochondria"
        letters.add(q["correct_answer"])
    # 15 questions all landing on one letter by chance: 4 * (1/4)^15 ≈ 4e-9
    assert len(letters) > 1


def test_correct_letter_is_not_always_a():
    letters = {helpers.shuffle_mcq_options(OPTIONS, "A")[1] for _ in range(200)}
    assert letters == {"A", "B", "C", "D"}


def test_malformed_options_left_alone():
    assert helpers.shuffle_mcq_options(OPTIONS[:3], "A") == (OPTIONS[:3], "A")
    assert helpers.shuffle_mcq_options(OPTIONS, "E") == (OPTIONS, "E")
    unlabeled = ["Mitochondria", "Ribosome", "Golgi", "Lysosome"]
    assert helpers.shuffle_mcq_options(unlabeled, "A") == (unlabeled, "A")
