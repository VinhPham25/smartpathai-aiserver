import pytest
from helpers import calculate_bayesian_confidence
from unittest.mock import MagicMock, patch
from helpers import update_confidence_score

def test_correct_answer():
    result = calculate_bayesian_confidence(0.2, True)

    assert result == pytest.approx(0.5764705882)

def test_incorrect_answer():
    result = calculate_bayesian_confidence(0.2, False)

    assert result == pytest.approx(0.1272727273)

def test_confidence_boundaries():
    assert calculate_bayesian_confidence(0.0, False) == pytest.approx(0.1)
    assert calculate_bayesian_confidence(1.0, True) == pytest.approx(1.0)

@pytest.mark.asyncio
async def test_bayesian_confidence_saved_to_database():
    mock_driver = MagicMock()
    mock_session = mock_driver.session.return_value.__enter__.return_value

    # Simulate an existing concept with 20% confidence
    mock_session.run.return_value.single.return_value = {
        "score": 0.2,
        "lastPracticedAt": 1000000000000,
    }

    # Replace the real database connection with our mock
    with patch("helpers.get_driver", return_value=mock_driver):
        await update_confidence_score(
            user_id="user1",
            concept_id="topic1",
            is_correct=True,
            is_retry=False,
        )

    # Inspect the confidence score saved to Neo4j
    save_query_call = mock_session.run.call_args
    saved_parameters = save_query_call.args[1]

    assert saved_parameters["new_score"] == pytest.approx(0.5764705882)

@pytest.mark.asyncio
async def test_new_topic_initializes_at_20_percent():
    mock_driver = MagicMock()
    mock_session = mock_driver.session.return_value.__enter__.return_value

    # Simulate the score returned after creating a new concept
    mock_session.run.return_value.single.return_value = {
        "score": 0.2,
        "lastPracticedAt": 1000000000000,
    }

    with patch("helpers.get_driver", return_value=mock_driver):
        await update_confidence_score(
            user_id="user1",
            concept_id="topic1",
            is_correct=True,
            is_retry=False,
        )

    # Check the query used to initialize the concept
    create_query = mock_session.run.call_args_list[0].args[0]

    assert "ON CREATE SET r.confidenceScore = 0.2" in create_query

@pytest.mark.asyncio
async def test_new_element_initializes_at_20_percent():
    mock_driver = MagicMock()
    mock_session = mock_driver.session.return_value.__enter__.return_value

    mock_session.run.return_value.single.return_value = {
        "score": 0.2,
        "lastPracticedAt": 1000000000000,
    }

    with patch("helpers.get_driver", return_value=mock_driver):
        await update_confidence_score(
            user_id="user1",
            concept_id="4:uuid:123",
            is_correct=True,
            is_retry=False,
        )

    create_query = mock_session.run.call_args_list[0].args[0]

    assert "ON CREATE SET r.confidenceScore = 0.2" in create_query
    assert "elementId(n) = $concept_id" in create_query

@pytest.mark.asyncio
async def test_new_element_initializes_at_20_percent():
    mock_driver = MagicMock()
    mock_session = mock_driver.session.return_value.__enter__.return_value

    mock_session.run.return_value.single.return_value = {
        "score": 0.2,
        "lastPracticedAt": 1000000000000,
    }

    with patch("helpers.get_driver", return_value=mock_driver):
        await update_confidence_score(
            user_id="user1",
            concept_id="4:uuid:123",
            is_correct=True,
            is_retry=False,
        )

    create_query = mock_session.run.call_args_list[0].args[0]

    assert "ON CREATE SET r.confidenceScore = 0.2" in create_query
    assert "elementId(n) = $concept_id" in create_query