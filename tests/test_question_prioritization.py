from unittest.mock import MagicMock
from helpers import get_single_node_context

def test_lowest_confidence_selected_first():
    # Simulate three concepts returned by Neo4j
    nodes = [
        {"nodeInfo": {
            "topicID": "concept_b",
            "node_id": "node_b",
            "name": "Concept B",
            "node_labels": ["Topic"],
        }},
        {"nodeInfo": {
            "topicID": "concept_c",
            "node_id": "node_c",
            "name": "Concept C",
            "node_labels": ["Topic"],
        }},
        {"nodeInfo": {
            "topicID": "concept_a",
            "node_id": "node_a",
            "name": "Concept A",
            "node_labels": ["Topic"],
        }},
    ]

    # Mock the database session; no real Neo4j connection
    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "concept_a": 0.2,
        "concept_b": 0.4,
        "concept_c": 0.8,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    assert result is not None
    assert result["concept_id"] == "concept_a"
    assert result["confidence_score"] == 0.2


def test_unassessed_selected_before_high_confidence():
    nodes = [
        {"nodeInfo": {
            "topicID": "concept_high",
            "node_id": "node_high",
            "name": "High Confidence Concept",
            "node_labels": ["Topic"],
        }},
        {"nodeInfo": {
            "topicID": "concept_new",
            "node_id": "node_new",
            "name": "Unassessed Concept",
            "node_labels": ["Topic"],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "concept_high": 0.9,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    assert result is not None
    assert result["concept_id"] == "concept_new"
    assert result["confidence_score"] is None

def test_no_confidence_data_uses_richness():
    nodes = [
        {"nodeInfo": {
            "topicID": "concept_simple",
            "node_id": "node_simple",
            "name": "Simple Concept",
            "node_labels": ["Topic"],
            "definitions": [],
            "examples": [],
            "subtopics": [],
        }},
        {"nodeInfo": {
            "topicID": "concept_rich",
            "node_id": "node_rich",
            "name": "Rich Concept",
            "node_labels": ["Topic"],
            "definitions": ["Definition 1", "Definition 2"],
            "examples": ["Example 1"],
            "subtopics": ["Subtopic 1"],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict={},
    )

    assert result is not None
    assert result["concept_id"] == "concept_rich"
    assert result["confidence_score"] is None

def test_used_concepts_are_excluded():
    nodes = [
        {"nodeInfo": {
            "topicID": "concept_a",
            "node_id": "node_a",
            "name": "Concept A",
            "node_labels": ["Topic"],
        }},
        {"nodeInfo": {
            "topicID": "concept_b",
            "node_id": "node_b",
            "name": "Concept B",
            "node_labels": ["Topic"],
        }},
    ]

    session = MagicMock()

    def mock_run(query, parameters):
        used_nodes = parameters["used_nodes"]
        return [
            record for record in nodes
            if record["nodeInfo"]["name"] not in used_nodes
        ]

    session.run.side_effect = mock_run

    confidence_dict = {
        "concept_a": 0.2,
        "concept_b": 0.4,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes={"Concept A"},
        confidence_dict=confidence_dict,
    )

    assert result is not None
    assert result["concept_id"] == "concept_b"

def test_confidence_threshold_includes_half():
    nodes = [
        {"nodeInfo": {
            "topicID": "concept_high",
            "node_id": "node_high",
            "name": "High Confidence",
            "node_labels": ["Topic"],
        }},
        {"nodeInfo": {
            "topicID": "concept_half",
            "node_id": "node_half",
            "name": "Threshold Confidence",
            "node_labels": ["Topic"],
        }},
        {"nodeInfo": {
            "topicID": "concept_unassessed",
            "node_id": "node_unassessed",
            "name": "Unassessed",
            "node_labels": ["Topic"],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "concept_high": 0.8,
        "concept_half": 0.5,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    assert result is not None
    assert result["concept_id"] == "concept_half"
    assert result["confidence_score"] == 0.5

def test_non_topic_node_uses_node_id():
    nodes = [
        {"nodeInfo": {
            "topicID": None,
            "node_id": "definition_1",
            "text": "A definition of a concept",
            "node_labels": ["Definition"],
        }},
        {"nodeInfo": {
            "topicID": "topic_1",
            "node_id": "node_topic_1",
            "name": "Topic One",
            "node_labels": ["Topic"],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "definition_1": 0.1,
        "topic_1": 0.8,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    assert result is not None
    assert result["concept_id"] == "definition_1"
    assert result["node_type"] == "Definition"
    assert result["confidence_score"] == 0.1

def test_no_eligible_concepts_returns_none():
    session = MagicMock()

    # Simulate Neo4j returning no eligible concepts
    session.run.return_value = []

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes={"Concept A", "Concept B"},
        confidence_dict={
            "concept_a": 0.2,
            "concept_b": 0.8,
        },
    )

    assert result is None