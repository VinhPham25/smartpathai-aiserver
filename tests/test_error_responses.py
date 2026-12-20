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
