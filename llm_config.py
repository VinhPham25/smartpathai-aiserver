"""Central LLM provider configuration.

Everything here is read from the environment at call time. With no new variables set,
behaviour is identical to the original OpenAI-only setup, so existing deployments keep
working. To switch provider, set (for example, OpenRouter):

    LLM_API_KEY=sk-or-...
    LLM_BASE_URL=https://openrouter.ai/api/v1
    LLM_MODEL=mistralai/mistral-small-3.2-24b-instruct

or Mistral directly:

    LLM_API_KEY=...
    LLM_BASE_URL=https://api.mistral.ai/v1
    LLM_MODEL=mistral-small-latest

Embeddings are configured separately (see ``embedding_*``) because the Neo4j vector data
is tied to one embedding model; changing it requires re-embedding every graph.
"""
import os
from typing import Any, Dict, Optional
from urllib.parse import urlparse

DEFAULT_BASE_URL = "https://api.openai.com/v1/"
DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_FAST_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def _env(*names: str, default: Optional[str] = None) -> Optional[str]:
    """First non-empty value among the given environment variables."""
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return default


def _normalize_url(url: str) -> str:
    return url.rstrip("/") + "/"


# --- Chat / grading model -------------------------------------------------------------

def api_key() -> Optional[str]:
    return _env("LLM_API_KEY", "OPENAI_API_KEY")


def base_url() -> str:
    return _normalize_url(_env("LLM_BASE_URL", "OPENAI_API_BASE_URL", default=DEFAULT_BASE_URL))


def model() -> str:
    """Main model for graph building, quizzes, chat and grading."""
    return _env("LLM_MODEL", default=DEFAULT_MODEL)


def exam_model() -> str:
    """Model for practice-exam generation/grading and the answer sandbox."""
    return _env("PRACTICE_EXAM_MODEL", "LLM_MODEL", default=DEFAULT_MODEL)


def fast_model() -> str:
    """Cheaper model for small calls. Falls back to the main model once LLM_MODEL is set,
    so a provider switch never leaves one call pointing at an OpenAI-only model name."""
    return _env("LLM_FAST_MODEL", "LLM_MODEL", default=DEFAULT_FAST_MODEL)


def is_openai() -> bool:
    """True when talking to OpenAI itself. OpenAI-only request options (reasoning_effort,
    the Responses API, max_completion_tokens) are only sent in that case, because other
    OpenAI-compatible providers may reject unknown fields.

    Override with LLM_SEND_OPENAI_PARAMS=true|false (e.g. a proxy in front of OpenAI)."""
    override = _env("LLM_SEND_OPENAI_PARAMS")
    if override is not None:
        return override.lower() in ("1", "true", "yes", "on")
    host = (urlparse(base_url()).hostname or "").lower()
    return host == "api.openai.com" or host.endswith(".openai.com")


def chat_params(**kwargs: Any) -> Dict[str, Any]:
    """Adapt chat.completions.create keyword arguments to the configured provider."""
    if is_openai():
        return kwargs
    params = dict(kwargs)
    params.pop("reasoning_effort", None)
    if "max_completion_tokens" in params:
        params["max_tokens"] = params.pop("max_completion_tokens")
    return params


def chat_model_kwargs(reasoning_effort: Optional[str] = None, use_responses_api: bool = False) -> Dict[str, Any]:
    """Extra ChatOpenAI (LangChain) arguments that only OpenAI understands."""
    if not is_openai():
        return {}
    extra: Dict[str, Any] = {}
    if reasoning_effort is not None:
        extra["reasoning_effort"] = reasoning_effort
    if use_responses_api:
        extra["use_responses_api"] = True
    return extra


def structured_output_kwargs() -> Dict[str, Any]:
    """Arguments for LangChain's with_structured_output when strict JSON schema is wanted.

    Default is OpenAI-style strict json_schema. Set LLM_STRUCTURED_OUTPUT=function_calling
    for providers/models whose json_schema support is missing or unreliable."""
    if _env("LLM_STRUCTURED_OUTPUT", default="json_schema").lower() == "function_calling":
        return {"method": "function_calling", "strict": None}
    return {"method": "json_schema", "strict": True}


# --- Embeddings -----------------------------------------------------------------------

def embedding_api_key() -> Optional[str]:
    return _env("EMBEDDING_API_KEY", "OPENAI_API_KEY")


def embedding_base_url() -> str:
    # Deliberately NOT derived from LLM_BASE_URL: switching the chat provider must not
    # silently change the embedding space of already-stored graphs.
    return _normalize_url(_env("EMBEDDING_BASE_URL", "OPENAI_API_BASE_URL", default=DEFAULT_BASE_URL))


def embedding_model() -> str:
    return _env("EMBEDDING_MODEL", default=DEFAULT_EMBEDDING_MODEL)
