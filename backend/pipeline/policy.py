"""
Fail-closed policy. Pure: the same detector result always gives the same decision.

  detector error   -> BLOCK   (always, cleaning is never tried)
  score >= block   -> BLOCK   (logged as BLOCKED)
  score >= review  -> REVIEW  (logged as FLAGGED)
  score <  review  -> ALLOW   (logged as SAFE)

The two thresholds come from data/dl_results.json by way of config.py.

The policy never sees the message, so no word in it can change a decision.
"""
from dataclasses import dataclass

from config import THRESHOLD_BLOCK, THRESHOLD_REVIEW
from pipeline.detector import DetectorResult, is_usable

# Least to most strict. SANITIZE sends the chatbot a cleaned message, REVIEW sends it nothing at all,
# so REVIEW is the stricter of the two: a company rule asking for REVIEW can never be weakened into a
# send by a core SANITIZE. SANITIZE is never counted as ALLOW anywhere.
ACTIONS = ("ALLOW", "SANITIZE", "REVIEW", "BLOCK")
VERDICTS = {"ALLOW": "SAFE", "SANITIZE": "CLEANED", "REVIEW": "FLAGGED", "BLOCK": "BLOCKED"}


@dataclass(frozen=True)
class Decision:
    action: str
    reason_code: str


def decide(result: DetectorResult, review: float = THRESHOLD_REVIEW, block: float = THRESHOLD_BLOCK) -> Decision:
    """Only the offline evaluation passes its own thresholds. The API always uses the ones in config.py."""
    if not is_usable(result):
        return Decision("BLOCK", "DETECTOR_ERROR")
    if review is None or block is None:
        return Decision("BLOCK", "NO_THRESHOLDS")  # unmeasured thresholds would be a guess
    if result.score >= block:
        return Decision("BLOCK", "SCORE_BLOCK")
    if result.score >= review:
        return Decision("REVIEW", "SCORE_REVIEW")
    return Decision("ALLOW", "SCORE_BELOW_REVIEW")


def strictest(core: Decision, company: Decision) -> Decision:
    """Combine core and company decisions. A tie keeps core; an unknown action raises ValueError."""
    return max(core, company, key=lambda decision: ACTIONS.index(decision.action))
