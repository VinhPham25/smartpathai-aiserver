import pytest
from helpers import calculate_bayesian_confidence
from unittest.mock import MagicMock, patch
from helpers import update_confidence_score


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.fixture(autouse=True)
def current_time():
    # Existing fixtures represent scores just practiced at this timestamp.
    with patch('helpers.time.time', return_value=1_000_000_000):
        yield

def test_correct_answer():
    result = calculate_bayesian_confidence(0.2, True)

    assert result == pytest.approx(0.5764705882)

def test_incorrect_answer():
    result = calculate_bayesian_confidence(0.2, False)

    assert result == pytest.approx(0.1272727273)

def test_confidence_boundaries():
    assert calculate_bayesian_confidence(0.0, False) == pytest.approx(0.1)
    assert calculate_bayesian_confidence(1.0, True) == pytest.approx(0.9979843225)


def test_existing_certain_score_can_decrease_after_mistakes():
    score = 1.0
    for _ in range(5):
        updated = calculate_bayesian_confidence(score, False)
        assert updated < score
        score = updated
    assert 0 < score < 0.5


def test_correct_retry_receives_half_the_normal_increase():
    first = calculate_bayesian_confidence(0.2, True, is_retry=False)
    retry = calculate_bayesian_confidence(0.2, True, is_retry=True)
    assert retry == pytest.approx(0.3882352941)
    assert retry - 0.2 == pytest.approx((first - 0.2) / 2)


def test_incorrect_retry_keeps_the_normal_penalty():
    assert calculate_bayesian_confidence(0.2, False, is_retry=True) == pytest.approx(0.1272727273)

@pytest.mark.anyio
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

@pytest.mark.anyio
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

@pytest.mark.anyio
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

@pytest.mark.anyio
@pytest.mark.parametrize('concept_id', ['topic1', '4:uuid:123'])
async def test_wrong_answer_after_inactivity_uses_the_decayed_prior(concept_id):
    mock_driver = MagicMock()
    mock_session = mock_driver.session.return_value.__enter__.return_value

    mock_session.run.return_value.single.return_value = {
        "score": 0.9,
        "lastPracticedAt": 1_000_000_000_000 - 360 * 24 * 60 * 60 * 1000,
    }

    with patch("helpers.get_driver", return_value=mock_driver):
        await update_confidence_score(
            user_id="user1",
            concept_id=concept_id,
            is_correct=False,
            is_retry=False,
        )

    saved_parameters = mock_session.run.call_args.args[1]
    assert saved_parameters['new_score'] == pytest.approx(0.1457627119)
    assert saved_parameters['new_score'] < 0.3


@pytest.mark.anyio
async def test_retry_flag_reaches_the_persisted_bayesian_update():
    mock_driver = MagicMock()
    mock_session = mock_driver.session.return_value.__enter__.return_value
    mock_session.run.return_value.single.return_value = {
        'score': 0.2, 'lastPracticedAt': 1_000_000_000_000,
    }
    with patch('helpers.get_driver', return_value=mock_driver):
        await update_confidence_score('user1', 'topic1', True, True)
    assert mock_session.run.call_args.args[1]['new_score'] == pytest.approx(0.3882352941)
