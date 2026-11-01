"""Offline tests for the deterministic parts of scripts/eval_practice_exam.py."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import openai
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from eval_practice_exam import build_graph, check_key, cosine, embed, load_cases, question_text, structure_score  # noqa: E402
from practice_exam import graph_material  # noqa: E402


def _record(questions):
    return {"ok": True, "exam": {"sections": [{"questions": questions}]}}


def _q(*parts, error=None):
    return {"stem": "", "error": error,
            "parts": [{"label": "", "type": t, "points": p, "prompt": "x", "answer": "y"} for t, p in parts]}


def test_every_fixture_builds_a_graph_the_pipeline_accepts():
    cases = load_cases(None, ["easy", "hard"])
    assert len(cases) == 10
    for case in cases:
        nodes, relationships = graph_material(case["graph"])
        assert len(nodes) >= 8 and len(relationships) == len(nodes) - 1
        assert case["exam_text"].strip()


def test_build_graph_marks_the_center_and_links_parents():
    graph = build_graph({"center": "C", "concepts": [
        {"name": "A", "parent": "C", "description": "a"},
        {"name": "B", "parent": "A", "description": "b"}]})
    assert graph["nodes"][0]["properties"]["isCenter"] is True
    assert graph["relationships"] == [{"source": "n0", "target": "n1", "type": "INCLUDES"},
                                      {"source": "n1", "target": "n2", "type": "INCLUDES"}]


def test_structure_perfect_match():
    expected = [[["M", 2]], [["F", 3], ["F", 4]]]
    record = _record([_q(("mcq", 2)), _q(("numeric", 3), ("long_answer", 4))])
    score = structure_score(record, expected)
    assert score["question_count_ok"] and score["total_points_ok"]
    assert score["type_accuracy"] == score["points_accuracy"] == 1.0
    assert score["mismatches"] == []


def test_structure_reports_wrong_type_points_and_failed_questions():
    expected = [[["T", 2]], [["S", 4]], [["F", 5]]]
    record = _record([_q(("mcq", 2)), _q(("multi_select", 3)), _q(error="Could not generate")])
    score = structure_score(record, expected)
    assert score["type_accuracy"] == pytest.approx(1 / 3)   # only the select-all type is right
    assert score["points_accuracy"] == pytest.approx(1 / 3)  # only Q1's points are right
    assert any("Q3: missing or failed" in m for m in score["mismatches"])


def test_tf_and_binary_count_as_the_same_type():
    score = structure_score(_record([_q(("binary", 2))]), [[["T", 2]]])
    assert score["type_accuracy"] == 1.0


def test_question_text_includes_stem_parts_and_choices():
    q = {"stem": "Shared setup", "parts": [{"label": "(a)", "prompt": "Pick one", "choices": ["1", "2"]}]}
    text = question_text(q)
    assert "Shared setup" in text and "(a) Pick one" in text and "b) 2" in text


def test_cosine():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)


def test_check_key_keeps_prior_givens_without_exposing_solutions(monkeypatch):
    question = {"stem": "Consider the following polynomial.", "parts": [
        {"id": "q1-a", "label": "(a)", "prompt": "For f(x)=x^3-2x, find the derivative.",
         "answer": "SENTINEL_PRIOR_KEY", "explanation": "SENTINEL_PRIOR_SOLUTION"},
        {"id": "q1-b", "label": "(b)", "prompt": "Using (a), evaluate the derivative at x=2.",
         "answer": "SENTINEL_TARGET_KEY", "depends_on": ["q1-a"]},
        {"id": "q1-c", "label": "(c)", "prompt": "SENTINEL_LATER_PROMPT", "answer": "99"},
    ]}
    verify = Mock(return_value=SimpleNamespace(status="match", computed="10", detail=""))
    monkeypatch.setattr("answer_sandbox.verify_answer", verify)

    result = check_key(question, question["parts"][1])

    text, key = verify.call_args.args
    assert question["stem"] in text
    assert question["parts"][0]["prompt"] in text
    assert question["parts"][1]["prompt"] in text
    assert text.index("(a)") < text.index("(b)")
    assert "SENTINEL" not in text
    assert key == "SENTINEL_TARGET_KEY"
    assert result["status"] == "match"


@pytest.mark.parametrize("base_url", [None, "https://review-proxy.invalid/v1/"])
def test_embeddings_use_project_endpoint_and_preserve_order(monkeypatch, base_url):
    monkeypatch.setenv("OPENAI_API_KEY", "review-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unrelated-default.invalid/v1/")
    if base_url is None:
        monkeypatch.delenv("OPENAI_API_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_BASE_URL", base_url)
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={
            "object": "list", "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": i, "embedding": vector}
                     for i, vector in enumerate([[1.0, 0.0], [0.0, 1.0]])],
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        })

    real_client = openai.OpenAI

    def client(**kwargs):
        return real_client(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr(openai, "OpenAI", client)
    monkeypatch.setattr(openai, "embeddings", SimpleNamespace(create=Mock(
        side_effect=AssertionError("Use the configured client instead of the module default"))))

    assert embed(["question", ""]) == [[1.0, 0.0], [0.0, 1.0]]
    assert len(requests) == 1
    assert str(requests[0].url) == (base_url or "https://api.openai.com/v1/") + "embeddings"
    assert requests[0].headers["authorization"] == "Bearer review-placeholder"
