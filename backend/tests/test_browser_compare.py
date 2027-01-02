"""Comparing a converted model against the live one: the arithmetic of limit 1."""
import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools import browser_compare as compare  # noqa: E402

LIVE = (0.6049066185951234, 0.9929176568984986)


def test_a_score_that_crosses_a_threshold_is_a_changed_decision():
    found = compare.differences([0.10, 0.70, 0.999], [0.10, 0.59, 0.999], *LIVE)
    assert found["changed"] == 1
    assert found["of"] == 3
    assert found["moves"] == {"REVIEW -> ALLOW": 1}


def test_a_score_that_moves_without_crossing_is_not_a_changed_decision():
    """Limit 1 is about decisions, not scores: a model may score differently and decide the same."""
    found = compare.differences([0.10, 0.70], [0.30, 0.90], *LIVE)
    assert found["changed"] == 0


def test_the_share_is_reported_with_an_interval():
    found = compare.differences([0.1] * 200, [0.1] * 199 + [0.99], *LIVE)
    assert found["percent"] == 0.5
    assert found["interval"][0] < 0.5 < found["interval"][1]


def test_a_mismatch_in_length_is_an_error_not_a_silent_truncation():
    with pytest.raises(ValueError):
        compare.differences([0.1, 0.2], [0.1], *LIVE)


def test_a_conversion_that_fails_to_score_counts_as_blocking_every_message():
    """An unscored message must never be counted as agreeing: the fail-safe is BLOCK."""
    found = compare.differences([0.1, 0.1], [None, float("nan")], *LIVE)
    assert found["changed"] == 2
    assert found["moves"] == {"ALLOW -> BLOCK": 2}
