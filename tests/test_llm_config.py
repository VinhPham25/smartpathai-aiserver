"""Provider configuration: defaults must match the original OpenAI setup, and switching to
another OpenAI-compatible provider must drop OpenAI-only request options."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest

import llm_config

ENV_KEYS = [
    "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_FAST_MODEL", "LLM_SEND_OPENAI_PARAMS",
    "LLM_STRUCTURED_OUTPUT", "PRACTICE_EXAM_MODEL", "OPENAI_API_KEY", "OPENAI_API_BASE_URL",
    "EMBEDDING_API_KEY", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_defaults_match_original_openai_behaviour(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-old")
    assert llm_config.api_key() == "sk-old"
    assert llm_config.base_url() == "https://api.openai.com/v1/"
    assert llm_config.model() == "gpt-6-luna"
    assert llm_config.exam_model() == "gpt-6-luna"
    assert llm_config.fast_model() == "gpt-4o-mini"
    assert llm_config.is_openai()
    assert llm_config.embedding_model() == "text-embedding-3-small"
    params = {"model": "m", "reasoning_effort": "none", "max_completion_tokens": 5}
    assert llm_config.chat_params(**params) == params
    assert llm_config.chat_model_kwargs("high", True) == {"reasoning_effort": "high", "use_responses_api": True}
    assert llm_config.structured_output_kwargs() == {"method": "json_schema", "strict": True}


def test_legacy_openai_base_url_still_honoured(monkeypatch):
    monkeypatch.setenv("OPENAI_API_BASE_URL", "http://proxy.local:8000/v1")
    assert llm_config.base_url() == "http://proxy.local:8000/v1/"
    assert llm_config.embedding_base_url() == "http://proxy.local:8000/v1/"


@pytest.mark.parametrize("url", ["https://openrouter.ai/api/v1", "https://api.mistral.ai/v1"])
def test_other_providers_drop_openai_only_options(monkeypatch, url):
    monkeypatch.setenv("LLM_BASE_URL", url)
    monkeypatch.setenv("LLM_API_KEY", "sk-new")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    assert not llm_config.is_openai()
    assert llm_config.api_key() == "sk-new"
    assert llm_config.exam_model() == "some/model"
    assert llm_config.fast_model() == "some/model"  # never an OpenAI-only name
    assert llm_config.chat_params(model="m", reasoning_effort="none", max_completion_tokens=7, temperature=0.2) == {
        "model": "m", "max_tokens": 7, "temperature": 0.2}
    assert llm_config.chat_model_kwargs("high", True) == {}


def test_chat_provider_switch_does_not_move_embeddings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-or")
    assert llm_config.embedding_api_key() == "sk-openai"
    assert llm_config.embedding_base_url() == "https://api.openai.com/v1/"
    assert llm_config.embedding_model() == "text-embedding-3-small"


def test_explicit_embedding_settings(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "sk-emb")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://api.mistral.ai/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "mistral-embed")
    assert (llm_config.embedding_api_key(), llm_config.embedding_base_url(), llm_config.embedding_model()) == (
        "sk-emb", "https://api.mistral.ai/v1/", "mistral-embed")


def test_overrides(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.example.com/v1")
    monkeypatch.setenv("LLM_SEND_OPENAI_PARAMS", "true")
    assert llm_config.is_openai()
    monkeypatch.setenv("LLM_SEND_OPENAI_PARAMS", "false")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    assert not llm_config.is_openai()
    monkeypatch.setenv("LLM_STRUCTURED_OUTPUT", "function_calling")
    assert llm_config.structured_output_kwargs() == {"method": "function_calling", "strict": None}


def test_blank_values_are_ignored(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "   ")
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-old")
    assert llm_config.model() == "gpt-6-luna"
    assert llm_config.api_key() == "sk-old"


# --- What actually goes over the wire -------------------------------------------------

class _Capture(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        _Capture.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if self.path.endswith("/embeddings"):
            payload = {"object": "list", "model": body["model"], "usage": {"prompt_tokens": 1, "total_tokens": 1},
                       "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}]}
        else:
            payload = {"id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "m"),
                       "choices": [{"index": 0, "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": "{\"ok\": true}"}}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_provider():
    _Capture.requests = []
    server = HTTPServer(("127.0.0.1", 0), _Capture)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def test_wire_format_for_a_non_openai_provider(monkeypatch, fake_provider):
    monkeypatch.setenv("LLM_BASE_URL", fake_provider)
    monkeypatch.setenv("LLM_API_KEY", "sk-llm")
    monkeypatch.setenv("LLM_MODEL", "mistral-small-latest")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-embed")
    monkeypatch.setenv("EMBEDDING_BASE_URL", fake_provider)
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")
    monkeypatch.setenv("NEO4J_USERNAME", "x")
    monkeypatch.setenv("NEO4J_PASSWORD", "x")
    import importlib
    import helpers
    importlib.reload(helpers)

    helpers.openai.chat.completions.create(**llm_config.chat_params(
        model=llm_config.model(), reasoning_effort="none", max_completion_tokens=50,
        messages=[{"role": "user", "content": "hi"}]))
    chat = _Capture.requests[-1]
    assert chat["path"] == "/v1/chat/completions" and chat["auth"] == "Bearer sk-llm"
    assert chat["body"]["model"] == "mistral-small-latest"
    assert "reasoning_effort" not in chat["body"] and "max_completion_tokens" not in chat["body"]
    assert chat["body"]["max_tokens"] == 50

    assert helpers.generate_embedding("hello") == [0.1, 0.2]
    emb = _Capture.requests[-1]
    assert emb["path"] == "/v1/embeddings" and emb["auth"] == "Bearer sk-embed"
    assert emb["body"]["model"] == "text-embedding-3-small"


def test_langchain_requests_omit_openai_only_fields(monkeypatch, fake_provider):
    monkeypatch.setenv("LLM_BASE_URL", fake_provider)
    monkeypatch.setenv("LLM_API_KEY", "sk-llm")
    monkeypatch.setenv("LLM_MODEL", "mistral-small-latest")
    import practice_exam as pe
    from pydantic import BaseModel

    class Out(BaseModel):
        ok: bool

    result = pe._llm(reasoning=True).with_structured_output(Out, **llm_config.structured_output_kwargs()).invoke("hi")
    assert result.ok is True
    sent = _Capture.requests[-1]
    assert sent["path"] == "/v1/chat/completions"  # not /responses: Responses API is OpenAI-only
    assert sent["body"]["model"] == "mistral-small-latest"
    assert "reasoning_effort" not in sent["body"] and "reasoning" not in sent["body"]
