from unittest.mock import MagicMock
from helpers import get_single_node_context

def test_weak_prerequisite_selected_first():
    # Recursion has low confidence and depends on Functions
    nodes = [
        {"nodeInfo": {
            "topicID": "recursion",
            "node_id": "node_recursion",
            "name": "Recursion",
            "node_labels": ["Topic"],
            "prerequisites": ["functions"],
        }},
        {"nodeInfo": {
            "topicID": "functions",
            "node_id": "node_functions",
            "name": "Functions",
            "node_labels": ["Topic"],
            "prerequisites": [],
        }},
    ]

    # Simulate Neo4j returning these nodes
    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "recursion": 0.20,
        "functions": 0.40,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    # Functions should be selected before Recursion
    assert result is not None
    assert result["concept_id"] == "functions"
    assert result["confidence_score"] == 0.40

def test_strong_prerequisite_is_skipped():
    nodes = [
        {"nodeInfo": {
            "topicID": "recursion",
            "node_id": "node_recursion",
            "name": "Recursion",
            "node_labels": ["Topic"],
            "prerequisites": ["functions"],
        }},
        {"nodeInfo": {
            "topicID": "functions",
            "node_id": "node_functions",
            "name": "Functions",
            "node_labels": ["Topic"],
            "prerequisites": [],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "recursion": 0.20,
        "functions": 0.90,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    # Recursion should remain the priority
    assert result is not None
    assert result["concept_id"] == "recursion"
    assert result["confidence_score"] == 0.20

def test_prerequisites_not_triggered_at_30_percent():
    nodes = [
        {"nodeInfo": {
            "topicID": "recursion",
            "node_id": "node_recursion",
            "name": "Recursion",
            "node_labels": ["Topic"],
            "prerequisites": ["functions"],
        }},
        {"nodeInfo": {
            "topicID": "functions",
            "node_id": "node_functions",
            "name": "Functions",
            "node_labels": ["Topic"],
            "prerequisites": [],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "recursion": 0.30,
        "functions": 0.40,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    # Exactly 30% should not trigger prerequisite prioritization
    assert result is not None
    assert result["concept_id"] == "recursion"
    assert result["confidence_score"] == 0.30

def test_no_prerequisites_falls_back_to_original():
    nodes = [
        {"nodeInfo": {
            "topicID": "recursion",
            "node_id": "node_recursion",
            "name": "Recursion",
            "node_labels": ["Topic"],
            "prerequisites": [],
        }},
        {"nodeInfo": {
            "topicID": "functions",
            "node_id": "node_functions",
            "name": "Functions",
            "node_labels": ["Topic"],
            "prerequisites": [],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "recursion": 0.20,
        "functions": 0.40,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    # No prerequisites exist, so select the weakest original concept
    assert result is not None
    assert result["concept_id"] == "recursion"
    assert result["confidence_score"] == 0.20

def test_used_prerequisite_is_skipped():
    # Functions is a prerequisite, but it has already been used
    nodes = [
        {"nodeInfo": {
            "topicID": "recursion",
            "node_id": "node_recursion",
            "name": "Recursion",
            "node_labels": ["Topic"],
            "prerequisites": ["functions"],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "recursion": 0.20,
        "functions": 0.40,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes={"Functions"},
        confidence_dict=confidence_dict,
    )

    # Functions is excluded, so Recursion should be selected
    assert result is not None
    assert result["concept_id"] == "recursion"
    assert result["confidence_score"] == 0.20
def test_weakest_of_multiple_prerequisites_selected():
    nodes = [
        {"nodeInfo": {
            "topicID": "recursion",
            "node_id": "node_recursion",
            "name": "Recursion",
            "node_labels": ["Topic"],
            "prerequisites": ["functions", "variables"],
        }},
        {"nodeInfo": {
            "topicID": "functions",
            "node_id": "node_functions",
            "name": "Functions",
            "node_labels": ["Topic"],
            "prerequisites": [],
        }},
        {"nodeInfo": {
            "topicID": "variables",
            "node_id": "node_variables",
            "name": "Variables",
            "node_labels": ["Topic"],
            "prerequisites": [],
        }},
    ]

    session = MagicMock()
    session.run.return_value = nodes

    confidence_dict = {
        "recursion": 0.20,
        "functions": 0.40,
        "variables": 0.35,
    }

    result = get_single_node_context(
        session=session,
        graph_id="test_graph",
        used_nodes=set(),
        confidence_dict=confidence_dict,
    )

    # Variables is the weakest prerequisite
    assert result is not None
    assert result["concept_id"] == "variables"
    assert result["confidence_score"] == 0.35