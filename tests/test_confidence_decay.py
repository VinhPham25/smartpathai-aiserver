import pytest
from helpers import (
    calculate_decayed_confidence,
    get_user_progress,
    update_confidence_score,
)
from unittest.mock import MagicMock, patch

@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_no_confidence_decay_when_just_practiced():
    current_time_ms = 1_000_000_000_000

    result = calculate_decayed_confidence(
        confidence_score=0.9,
        last_practiced_at=current_time_ms,
        current_time_ms=current_time_ms,
    )

    assert result == 0.9

def test_confidence_decay_after_30_days():
    current_time_ms = 1_000_000_000_000
    milliseconds_per_day = 24 * 60 * 60 * 1000

    last_practiced_at = current_time_ms - (30 * milliseconds_per_day)

    result = calculate_decayed_confidence(
        confidence_score=0.9,
        last_practiced_at=last_practiced_at,
        current_time_ms=current_time_ms,
    )

    assert result == 0.85

def test_confidence_decay_after_90_days():
    current_time_ms = 1_000_000_000_000
    milliseconds_per_day = 24 * 60 * 60 * 1000

    last_practiced_at = current_time_ms - (90 * milliseconds_per_day)

    result = calculate_decayed_confidence(
        confidence_score=0.9,
        last_practiced_at=last_practiced_at,
        current_time_ms=current_time_ms,
    )

    assert result == pytest.approx(0.75)

def test_confidence_decay_never_below_zero():
    current_time_ms = 1_000_000_000_000
    milliseconds_per_day = 24 * 60 * 60 * 1000

    last_practiced_at = current_time_ms - (90 * milliseconds_per_day)

    result = calculate_decayed_confidence(
        confidence_score=0.10,
        last_practiced_at=last_practiced_at,
        current_time_ms=current_time_ms,
    )

    assert result == 0.0

def test_confidence_decay_with_missing_timestamp():
    current_time_ms = 1_000_000_000_000

    result = calculate_decayed_confidence(
        confidence_score=0.9,
        last_practiced_at=None,
        current_time_ms=current_time_ms,
    )

    assert result == 0.9

def test_confidence_decay_with_future_timestamp():
    current_time_ms = 1_000_000_000_000
    milliseconds_per_day = 24 * 60 * 60 * 1000

    last_practiced_at = current_time_ms + (30 * milliseconds_per_day)

    result = calculate_decayed_confidence(
        confidence_score=0.9,
        last_practiced_at=last_practiced_at,
        current_time_ms=current_time_ms,
    )

    assert result == 0.9

def test_get_user_progress_applies_confidence_decay():
    current_time_ms = 1_000_000_000_000
    milliseconds_per_day = 24 * 60 * 60 * 1000
    last_practiced_at = current_time_ms - (30 * milliseconds_per_day)

    mock_driver = MagicMock()
    mock_session = mock_driver.session.return_value.__enter__.return_value

    mock_session.run.return_value = [
        {
            "conceptId": "topic1",
            "score": 0.9,
            "lastPracticedAt": last_practiced_at,
        }
    ]

    with patch("helpers.get_driver", return_value=mock_driver):
        with patch("helpers.time.time", return_value=current_time_ms / 1000):
            progress = get_user_progress("user1", "graph1")

    assert progress["topic1"] == pytest.approx(0.85)


@pytest.mark.anyio
async def test_update_confidence_uses_decayed_score():
    current_time_ms = 1_000_000_000_000
    milliseconds_per_day = 24 * 60 * 60 * 1000
    last_practiced_at = current_time_ms - (30 * milliseconds_per_day)

    mock_driver = MagicMock()
    mock_session = mock_driver.session.return_value.__enter__.return_value

    mock_session.run.return_value.single.return_value = {
        "score": 0.9,
        "lastPracticedAt": last_practiced_at,
    }

    with patch("helpers.get_driver", return_value=mock_driver):
        with patch("helpers.time.time", return_value=current_time_ms / 1000):
            await update_confidence_score(
                user_id="user1",
                concept_id="topic1",
                is_correct=True,
                is_retry=False,
            )

    save_query_call = mock_session.run.call_args
    saved_parameters = save_query_call.args[1]

    assert saved_parameters["new_score"] == pytest.approx(0.9660377358)
    assert "r.updatedAt = timestamp()" in save_query_call.args[0]
