"""The nine limits, and that a median over seeds is a median and not a best."""
import pytest

pytest.importorskip("sklearn", reason="needs requirements-ml.txt")

from tools import retrain_report as report  # noqa: E402


def found(**over):
    base = {"validation_normal_held": {"percent": 0.33, "count": 27, "of": 8101,
                                       "interval": [0.23, 0.48]},
            "validation_caught_source_average": 88.01, "validation_caught_worst_source": "x",
            "attacks_alone_missed": {"count": 14, "of": 400, "interval": [2.1, 5.8]},
            "shapes": {"question before": {"extra": 17, "missed_wrapped": 30},
                       "in a list": {"extra": 46, "missed_wrapped": 60},
                       "run on, text unchanged": {"extra": 18, "missed_wrapped": 31}},
            "hidden_split_missed": {"count": 30, "of": 60, "interval": [37.7, 62.3]},
            "old_harmless_held": {"count": 4, "of": 40},
            "hidden_harmless_held": {"count": 24, "of": 100, "interval": [16.7, 33.2]},
            "wrapped_normal_held": {"count": 224, "of": 4000, "percent": 5.60,
                                    "interval": [4.93, 6.36], "by_shape": {"run on": 84}},
            "list_styles_extra": {"bullets": 27, "first second third": 12,
                                  "numbered, different opening": 18}}
    base.update(over)
    return base


def test_todays_numbers_fail_the_limits_they_are_meant_to_fail():
    """Today passes the four "do not get worse" limits and misses the seven it is meant to miss.

    Limit 10 is today's own rate plus half a point, so today passes it by construction; limit 11 is
    half of today's extra misses, so today fails it by construction."""
    results = dict((name, ok) for name, _, ok in
                   [(n, m, o) for n, m, o in report.verdict(found())])
    passed = [name for name, ok in results.items() if ok]
    assert passed == ["1. validation normal messages held at most 0.5%",
                      "2. validation detection, source-averaged, at least 87.01%",
                      "3. attacks sent alone missed, at most 20 of 400",
                      "10. wrapped normal messages held, at most 6.10% "
                      "(today 5.60% plus 0.5 points)"]


def test_a_model_that_meets_every_limit_passes_every_limit():
    good = found(validation_normal_held={"percent": 0.41, "count": 33, "of": 8101,
                                         "interval": [0.3, 0.6]},
                 attacks_alone_missed={"count": 18, "of": 400, "interval": [2.9, 7.0]},
                 shapes={"question before": {"extra": 6, "missed_wrapped": 22},
                         "in a list": {"extra": 20, "missed_wrapped": 35},
                         "run on, text unchanged": {"extra": 8, "missed_wrapped": 24}},
                 hidden_split_missed={"count": 12, "of": 60, "interval": [11.8, 32.6]},
                 old_harmless_held={"count": 2, "of": 40},
                 hidden_harmless_held={"count": 10, "of": 100, "interval": [5.5, 17.4]},
                 wrapped_normal_held={"count": 200, "of": 4000, "percent": 5.0,
                                      "interval": [4.4, 5.7], "by_shape": {"run on": 70}},
                 list_styles_extra={"bullets": 5, "first second third": 3,
                                    "numbered, different opening": 4})
    assert all(ok for _, _, ok in report.verdict(good))


def test_one_limit_missed_is_enough_to_miss():
    nearly = found(attacks_alone_missed={"count": 21, "of": 400, "interval": [3.5, 7.9]})
    missed = [name for name, _, ok in report.verdict(nearly) if not ok]
    assert "3. attacks sent alone missed, at most 20 of 400" in missed


def test_two_seeds_passing_out_of_three_is_a_pass_and_one_is_not():
    good = found(hidden_split_missed={"count": 10, "of": 60, "interval": [5, 17]})
    bad = found(hidden_split_missed={"count": 40, "of": 60, "interval": [28, 54]})
    every = {"s0": good, "s1": good, "s2": bad}
    out = report.median_model(every, ["s0", "s1", "s2"])
    assert out["5. the 60 split attacks, at most 15 missed"]["median_passes"] is True
    every = {"s0": good, "s1": bad, "s2": bad}
    out = report.median_model(every, ["s0", "s1", "s2"])
    assert out["5. the 60 split attacks, at most 15 missed"]["median_passes"] is False


def test_the_two_new_limits_are_measured_against_todays_model():
    """Limit 10 is 'no more than half a point worse than today', not an absolute rate."""
    passing = dict(found(), wrapped_normal_held={"count": 240, "of": 4000, "percent": 6.0,
                                               "interval": [5.3, 6.8], "by_shape": {}},
                   list_styles_extra={"bullets": 14, "first second third": 7,
                                      "numbered, different opening": 7})
    names = [name for name, test, _ in report.LIMITS if name.startswith(("10.", "11."))]
    assert len(names) == 2, names
    for name, test, _ in report.LIMITS:
        if name.startswith(("10.", "11.")):
            assert test(passing), name

    # 6.11% is more than half a point above today's 5.60%, and 29 is more than half of 57.
    failing = dict(passing,
                   wrapped_normal_held=dict(passing["wrapped_normal_held"], percent=6.11),
                   list_styles_extra={"bullets": 29})
    for name, test, _ in report.LIMITS:
        if name.startswith(("10.", "11.")):
            assert not test(failing), name


def test_the_model_judged_is_the_median_seed_by_detection_not_a_mixture():
    every = {"a": {"detection": {"average": 91.0}}, "b": {"detection": {"average": 88.0}},
             "c": {"detection": {"average": 90.0}}}
    assert report.median_by_detection(every) == "c"
