"""The browser export: windows identical to Python, and a fail-safe decision rule.

The heavy parts -- exporting and quantizing 541 MiB of weights -- are not run here. What is tested is
the logic the browser must copy exactly, because a difference there is what breaks limit 1.
"""
import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools import browser_export as export  # noqa: E402


def test_the_window_plan_matches_the_python_detector():
    """Window 256 with 2 special tokens leaves 254, overlapping by half: 127."""
    plan = export.window_plan({"window": 256})
    assert plan == {"window": 256, "room": 254, "stride": 127}


def test_a_short_message_is_one_window():
    assert export.spans_for(10, export.window_plan({"window": 256})) == [(0, 10)]


def test_a_long_message_is_several_overlapping_windows():
    spans = export.spans_for(600, export.window_plan({"window": 256}))
    assert spans == [(0, 254), (127, 381), (254, 508), (346, 600)]
    # Every step is the half stride except the last, which is pulled back so the final window ends
    # exactly at the end of the message and nothing is cut off.
    steps = [b - a for (a, _), (b, _) in zip(spans, spans[1:])]
    assert steps[:-1] == [127] * (len(steps) - 1), steps
    assert steps[-1] <= 127
    assert spans[-1][1] == 600, "the end of the message must be covered"


def test_the_highest_window_wins_not_the_first_or_the_mean():
    assert export.combine([0.1, 0.97, 0.2]) == 0.97
    assert export.combine([0.4]) == 0.4


def test_no_window_at_all_is_a_block_not_an_allow():
    """An empty score list means something went wrong, and anything wrong shows BLOCK."""
    assert export.combine([]) == 1.0


def test_the_decision_rule_matches_the_live_one():
    assert export.decide(0.2, 0.6049066185951234, 0.9929176568984986) == "ALLOW"
    assert export.decide(0.7, 0.6049066185951234, 0.9929176568984986) == "REVIEW"
    assert export.decide(0.999, 0.6049066185951234, 0.9929176568984986) == "BLOCK"
    # Exactly on a threshold counts as reaching it, the same way the API counts it.
    assert export.decide(0.6049066185951234, 0.6049066185951234, 0.9929176568984986) == "REVIEW"


def test_a_score_that_is_not_a_number_blocks():
    for bad in (float("nan"), None, "0.1"):
        assert export.decide(bad, 0.6, 0.99) == "BLOCK", bad
