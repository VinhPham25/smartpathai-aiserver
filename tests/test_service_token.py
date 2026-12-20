"""AI_SERVICE_TOKEN gating and removal of the debug endpoint."""
import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test")

import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def client():
    return TestClient(api.app)


def test_open_when_token_not_configured(client, monkeypatch):
    monkeypatch.delenv("AI_SERVICE_TOKEN", raising=False)
    assert client.get("/list-graphs").status_code != 401


def test_rejects_missing_or_wrong_token(client, monkeypatch):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "s3cret")
    assert client.get("/list-graphs").status_code == 401
    assert client.get("/list-graphs", headers={"X-Service-Token": "wrong"}).status_code == 401
    assert client.delete("/delete-graph", params={"graph_id": "g"}).status_code == 401


def test_accepts_correct_token(client, monkeypatch):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "s3cret")
    response = client.get("/list-graphs", headers={"X-Service-Token": "s3cret"})
    assert response.status_code != 401


def test_health_stays_open(client, monkeypatch):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "s3cret")
    assert client.get("/health").status_code in (200, 503)  # 503 only if the sandbox is unavailable


def test_cors_preflight_not_blocked_by_token(client, monkeypatch):
    monkeypatch.setenv("AI_SERVICE_TOKEN", "s3cret")
    r = client.options("/process-pdf", headers={
        "Origin": "https://smart-path-ai-roan.vercel.app", "Access-Control-Request-Method": "POST"})
    assert r.status_code == 200


def test_debug_key_endpoint_is_gone(client, monkeypatch):
    monkeypatch.delenv("AI_SERVICE_TOKEN", raising=False)
    assert client.get("/debug-key").status_code == 404
