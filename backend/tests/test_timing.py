"""
Fair timing: every option meets every message equally often, and the median of the repeats is
reported, not the best of them.

No weights and no GPU here. The clock is a fake, so the test measures the method, not the machine.
"""
import itertools

import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools import timing  # noqa: E402

ROWS = [f"message {i}" for i in range(5)]
OPTIONS = ("A", "B", "C")


def test_every_option_meets_every_message_in_every_repeat():
    plan = timing.order(len(ROWS), OPTIONS, repeats=3)
    assert len(plan) == 5 * 3 * 3
    for repeat in range(3):
        for i in range(5):
            for option in OPTIONS:
                assert (repeat, option, i) in plan


def test_no_option_is_always_measured_first():
    """A was timed first last time and came out slowest: first place must rotate."""
    plan = timing.order(len(ROWS), OPTIONS, repeats=3)
    firsts = set()
    for i in range(5):
        for repeat in range(3):
            mine = [o for r, o, j in plan if j == i and r == repeat]
            firsts.add(mine[0])
    assert firsts == set(OPTIONS), f"only {firsts} ever went first"


def test_consecutive_measurements_of_one_option_are_not_adjacent():
    """Interleaved, so a slow patch of the machine cannot land on one option alone."""
    plan = timing.order(len(ROWS), OPTIONS, repeats=2)
    runs = [o for _, o, _ in plan]
    # groupby yields (key, group) pairs: unpack, or every "length" is 2 and nothing is tested.
    longest = max(len(list(group)) for _, group in itertools.groupby(runs))
    assert longest == 1, f"{longest} measurements of one option in a row"


def test_the_median_repeat_is_reported_not_the_best():
    samples = {("A", 0): [10.0, 50.0, 30.0], ("A", 1): [12.0, 52.0, 32.0]}
    found = timing.summarise(samples, ["A"], repeats=3)
    assert found["A"]["p50_per_repeat"] == [11.0, 51.0, 31.0]
    assert found["A"]["p50"] == 31.0, "the median repeat, not the fastest"


def test_a_message_that_was_not_measured_in_every_repeat_is_an_error():
    with pytest.raises(ValueError, match="repeat"):
        timing.summarise({("A", 0): [10.0, 20.0]}, ["A"], repeats=3)


def test_the_cpu_run_reports_the_median_repeat_not_the_best():
    """Same rule as the GPU run: the best repeat is the one with the quietest machine."""
    import inspect

    source = inspect.getsource(timing.cpu_main)
    assert "statistics.median" in source
    assert "min(" not in source, "a min over repeats reports the luckiest run"


def test_the_cpu_run_warms_up_on_the_longest_message():
    import inspect

    source = inspect.getsource(timing.cpu_main)
    assert "longest" in source and "max(texts, key=len)" in source
