"""Offline tests for the deterministic parts of scripts/eval_practice_exam.py."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from eval_practice_exam import build_graph, cosine, load_cases, question_text, structure_score  # noqa: E402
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
