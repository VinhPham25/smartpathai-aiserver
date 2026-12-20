"""Unhandled errors must not leak exception text (hosts, provider messages) to the caller."""
import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test")

import pytest
from fastapi.testclient import TestClient

import api

SECRET = "bolt://internal-neo4j.example:7687 auth failed for user admin"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("AI_SERVICE_TOKEN", raising=False)
    return TestClient(api.app)


def _assert_generic(response):
    assert response.status_code == 500
    body = response.json()
    assert body["status"] == "error"
    assert "internal-neo4j" not in response.text and "admin" not in response.text
    assert "type" not in body  # exception class names are not returned either


@pytest.mark.parametrize("path", ["/generate-conversation-response", "/chat"])
def test_chat_endpoints_do_not_leak_exception_text(client, monkeypatch, path):
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:1")
    monkeypatch.setenv("NEO4J_USERNAME", "u")
    monkeypatch.setenv("NEO4J_PASSWORD", "p")

    class Boom:
        def __init__(self, *a, **k):
            raise RuntimeError(SECRET)

    monkeypatch.setattr(api, "Neo4jHandler", Boom, raising=False)
    monkeypatch.setattr(api, "chat_generate_conversation_response", lambda *a, **k: (_ for _ in ()).throw(RuntimeError(SECRET)))
    _assert_generic(client.post(path, params={"user_input": "hi", "graph_id": "g"}))


def test_process_pdf_does_not_leak_exception_text(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(api, "generate_cypher_queries", boom, raising=False)
    monkeypatch.setattr(api, "parse_pdf", boom, raising=False)
    response = client.post("/process-pdf", files={"file": ("x.pdf", b"%PDF-1.4 not really", "application/pdf")})
    assert "internal-neo4j" not in response.text
    assert "type" not in response.json()


# --- every other handler that turns an unexpected exception into a 500 ---------------------

GENERIC = {
    "/view-graph": "Failed to load the graph.",
    "/graph-subject": "Failed to get the graph subject.",
    "/search-graph": "Graph search failed.",
    "/semantic-search-graph": "Semantic search failed.",
    "/generate-embeddings": "Failed to generate embeddings.",
    "/generate-questions": "Failed to generate questions.",
    "/questions/g1": "Failed to generate questions.",
    "/list-graphs": "Failed to list graphs.",
    "/delete-graph": "Failed to delete the graph.",
}
ROUTES = [
    ("GET", "/view-graph", {"graph_id": "g1"}),
    ("GET", "/graph-subject", {"graph_id": "g1"}),
    ("GET", "/search-graph", {"graph_id": "g1", "query": "q"}),
    ("GET", "/semantic-search-graph", {"graph_id": "g1", "query": "q"}),
    ("POST", "/generate-embeddings", {"graph_id": "g1"}),
    ("GET", "/generate-questions", {"graph_id": "g1"}),
    ("POST", "/questions/g1", {}),
    ("GET", "/list-graphs", {}),
    ("DELETE", "/delete-graph", {"graph_id": "g1"}),
]


@pytest.mark.parametrize("method,path,params", ROUTES)
def test_graph_endpoints_return_fixed_message_on_unexpected_error(client, monkeypatch, method, path, params):
    # Point Neo4j at a closed local port so every one of these fails fast inside its try block and
    # nothing ever leaves this machine. The values are set (not deleted) on purpose: handlers call
    # load_dotenv(), which fills in anything missing from a developer's real .env, but never
    # overrides a variable that is already set.
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")
    monkeypatch.setenv("NEO4J_USERNAME", "test")
    monkeypatch.setenv("NEO4J_PASSWORD", "test")
    if path == "/graph-subject":  # swallows missing credentials itself, so fail the lookup directly
        import helpers

        def boom(*a, **k):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(helpers, "get_graph_subject", boom)
    response = client.request(method, path, params=params)
    assert response.status_code == 500, response.text
    assert response.json() == {"detail": GENERIC[path]}
    assert "internal-neo4j" not in response.text and "127.0.0.1" not in response.text


def test_verify_answer_returns_fixed_message(client, monkeypatch):
    async def boom(*a, **k):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(api, "verify_user_answer", boom)
    response = client.post("/verify-answer", json={
        "userId": "u", "conceptId": "c", "isRetry": False,
        "question": "q", "userAnswer": "a", "correctAnswer": "b",
    })
    assert response.status_code in (422, 500)
    assert "internal-neo4j" not in response.text
    if response.status_code == 500:
        assert response.json() == {"detail": "Failed to verify the answer."}


def test_clarify_quiz_returns_fixed_message(client, monkeypatch):
    monkeypatch.setenv("QUIZ_CLARIFY_SERVICE_TOKEN", "t0k")

    def boom(*a, **k):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(api, "quiz_clarify_response", boom)
    response = client.post(
        "/clarify-quiz-question",
        headers={"X-Quiz-Clarify-Token": "t0k"},
        json={"question": "q", "student_question": "why", "correct_answer": "a"},
    )
    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to answer the quiz question."}
