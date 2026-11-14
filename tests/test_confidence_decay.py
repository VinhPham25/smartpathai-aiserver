import pytest
from helpers import calculate_decayed_confidence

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
