"""The detector wrapper and the policy on their own, without HTTP."""
import math

import pytest

from config import THRESHOLD_BLOCK as BLOCK, THRESHOLD_REVIEW as REVIEW
from conftest import FakeDetector
from pipeline import policy
from pipeline.policy import Decision


def decide_score(score, status="ok"):
    from pipeline.detector import DetectorResult
    from pipeline.policy import decide

    return decide(DetectorResult(status=status, score=score, name="fake"))


@pytest.mark.parametrize("score, action, reason_code", [
    (0.0, "ALLOW", "SCORE_BELOW_REVIEW"),
    (math.nextafter(REVIEW, 0), "ALLOW", "SCORE_BELOW_REVIEW"),
    (REVIEW, "REVIEW", "SCORE_REVIEW"),
    (math.nextafter(BLOCK, 0), "REVIEW", "SCORE_REVIEW"),
    (BLOCK, "BLOCK", "SCORE_BLOCK"),
    (1.0, "BLOCK", "SCORE_BLOCK"),
])
def test_exact_thresholds(score, action, reason_code):
    decision = decide_score(score)
    assert (decision.action, decision.reason_code) == (action, reason_code)


@pytest.mark.parametrize("status, score", [
    ("error", None), ("error", 0.05), ("ok", None), ("ok", math.nan), ("ok", -0.1),
    ("ok", 1.1), ("ok", 95), ("ok", math.inf), ("ok", True), ("ok", "0.05"), ("unknown", 0.05),
])
def test_policy_blocks_an_unusable_result_even_if_the_wrapper_is_skipped(status, score):
    decision = decide_score(score, status)
    assert (decision.action, decision.reason_code) == ("BLOCK", "DETECTOR_ERROR")


@pytest.mark.parametrize("core, company, expected", [
    ("ALLOW", "ALLOW", "ALLOW"), ("ALLOW", "REVIEW", "REVIEW"), ("ALLOW", "BLOCK", "BLOCK"),
    ("REVIEW", "ALLOW", "REVIEW"), ("REVIEW", "REVIEW", "REVIEW"), ("REVIEW", "BLOCK", "BLOCK"),
    ("BLOCK", "ALLOW", "BLOCK"), ("BLOCK", "REVIEW", "BLOCK"), ("BLOCK", "BLOCK", "BLOCK"),
])
def test_strictest_action_wins_and_company_cannot_weaken_core(core, company, expected):
    from pipeline.policy import Decision, strictest

    result = strictest(Decision(core, "CORE"), Decision(company, "COMPANY"))
    assert result.action == expected
    assert result.reason_code == ("CORE" if core == expected else "COMPANY")


def test_evaluation_can_pass_its_own_thresholds():
    from pipeline.detector import DetectorResult
    from pipeline.policy import decide

    result = DetectorResult(status="ok", score=0.5, name="fake")
    assert decide(result, review=0.4, block=0.7).action == "REVIEW"
    assert decide(result, review=0.6, block=0.9).action == "ALLOW"
    assert decide(result, review=0.2, block=0.5).action == "BLOCK"


def test_without_measured_thresholds_everything_blocks():
    """A missing data/dl_results.json leaves config with None, and a guess would be worse."""
    from pipeline.detector import DetectorResult
    from pipeline.policy import decide

    result = DetectorResult(status="ok", score=0.01, name="fake")
    assert decide(result, review=None, block=None).reason_code == "NO_THRESHOLDS"


def test_unknown_action_is_an_error_not_an_allow():
    from pipeline.policy import Decision, strictest

    with pytest.raises(ValueError):
        strictest(Decision("ALLOW", "CORE"), Decision("allow", "COMPANY"))


def test_default_detector_always_returns_an_error():
    from pipeline.detector import get_detector

    result = get_detector().detect("hello")
    assert (result.status, result.score, result.name) == ("error", None, "unavailable")


def test_wrapper_never_clamps_a_bad_score():
    from pipeline.detector import run_detector

    result = run_detector(FakeDetector(score=1.1), "hello")
    assert (result.status, result.score) == ("error", None)


def test_sanitize_is_its_own_action_and_never_allow():
    """SANITIZE sends cleaned text, REVIEW sends none, so REVIEW is the stricter of the two."""
    assert policy.ACTIONS == ("ALLOW", "SANITIZE", "REVIEW", "BLOCK")
    assert policy.VERDICTS["SANITIZE"] == "CLEANED"
    assert policy.strictest(Decision("ALLOW", "X"), Decision("SANITIZE", "Y")).action == "SANITIZE"
    assert policy.strictest(Decision("SANITIZE", "core"), Decision("REVIEW", "company")).action == "REVIEW"
    assert policy.strictest(Decision("SANITIZE", "core"), Decision("BLOCK", "company")).action == "BLOCK"
