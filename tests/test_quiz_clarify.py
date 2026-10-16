from helpers import QUIZ_CLARIFY_FALLBACK, quiz_clarify_response, requests_quiz_answer, reveals_answer


class _FakeCompletions:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def create(self, **_):
        self.calls.append(_)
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
    assert not reveals_answer("The question concerns a historical claim.", "True or false: ...", "True")
    # Answer wording already in the question isn't a leak
    assert not reveals_answer("ATP is a molecule.", "Which process makes ATP?", "ATP")
    # Whole words only
    assert not reveals_answer("Cellular respiration happens in stages.", "What is the basic unit of life?", "A) Cell")


def test_reveals_answer_blocks_true_false_and_choice_letter():
    assert reveals_answer("The statement is true.", "True or False: ...", "True")
    assert reveals_answer("The answer is A.", "What stores energy?\nA) ATP\nB) Glucose", "A) ATP")


def test_requests_quiz_answer_blocks_selection_requests():
    assert requests_quiz_answer("Which option is correct?")
    assert requests_quiz_answer("Which is right?")
    assert requests_quiz_answer("Is this statement true?")
    assert requests_quiz_answer("Is A correct?")
    assert not requests_quiz_answer("Where is Guadalcanal?")


def test_quiz_clarify_response_blocks_leaky_reply(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    import helpers

    monkeypatch.setattr(helpers.openai, "chat", type("Chat", (), {"completions": _FakeCompletions("The answer is ATP.")}))
    assert quiz_clarify_response("What does respiration produce?\nA) ATP\nB) Glucose", "Which is right?", "A) ATP") == QUIZ_CLARIFY_FALLBACK

    completions = _FakeCompletions("Glucose is a sugar.")
    monkeypatch.setattr(helpers.openai, "chat", type("Chat", (), {"completions": completions}))
    assert quiz_clarify_response("What does respiration produce?\nA) ATP\nB) Glucose", "What is glucose?", "A) ATP") == "Glucose is a sugar."
    assert "ATP" not in str(completions.calls[0]["messages"])

    assert quiz_clarify_response("True or False: ...", "Is this true?", "True") == QUIZ_CLARIFY_FALLBACK
