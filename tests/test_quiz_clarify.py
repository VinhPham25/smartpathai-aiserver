from helpers import QUIZ_CLARIFY_FALLBACK, quiz_clarify_response, reveals_answer


class _FakeCompletions:
    def __init__(self, reply):
        self.reply = reply

    def create(self, **_):
        message = type("M", (), {"content": self.reply})
        choice = type("C", (), {"message": message})
        return type("R", (), {"choices": [choice]})


def test_reveals_answer_catches_choice_text():
    question = "What is cellular respiration primarily responsible for producing?\nA) ATP\nB) Glucose"
    # Choices are part of the question text, so the answer always appears there; only the stem counts
    assert reveals_answer("Its main product is ATP.", question, "A) ATP")
    assert reveals_answer("This differs from the basic unit, the cell itself.", "What is the basic unit of life?", "A) Cell")
    assert reveals_answer("Made of many cells.", "What is the basic unit of life?", "Cell")


def test_reveals_answer_ignores_safe_cases():
    assert not reveals_answer("Tissue is a group of structures working together.", "What is the basic unit of life?", "A) Cell")
    assert not reveals_answer("That statement is true in some cases.", "True or false: ...", "True")
    # Answer wording already in the question isn't a leak
    assert not reveals_answer("ATP is a molecule.", "Which process makes ATP?", "ATP")
    # Whole words only
    assert not reveals_answer("Cellular respiration happens in stages.", "What is the basic unit of life?", "A) Cell")


def test_quiz_clarify_response_blocks_leaky_reply(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    import helpers

    monkeypatch.setattr(helpers.openai, "chat", type("Chat", (), {"completions": _FakeCompletions("The answer is ATP.")}))
    assert quiz_clarify_response("What does respiration produce?\nA) ATP\nB) Glucose", "Which is right?", "A) ATP") == QUIZ_CLARIFY_FALLBACK

    monkeypatch.setattr(helpers.openai, "chat", type("Chat", (), {"completions": _FakeCompletions("Glucose is a sugar.")}))
    assert quiz_clarify_response("What does respiration produce?\nA) ATP\nB) Glucose", "What is glucose?", "A) ATP") == "Glucose is a sugar."
