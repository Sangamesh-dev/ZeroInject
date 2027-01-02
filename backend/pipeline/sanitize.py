"""
The sentence cleaner. It deletes whole sentences and never rewrites one.

    split the message into sentences
    score each sentence on its own, and drop the ones at or above the review threshold
    score everything that is left, in one piece
    send it only if that score comes out ALLOW; otherwise BLOCK

Rewriting is what the v1 sanitizer did, and BYP-002 and BYP-003 in docs/bypasses.md are what it
bought: stripping words from a message leaves a message the attacker still shaped. Deleting a whole
sentence cannot invent wording, and the rescore is what decides, not the deletion.

Every way out but a clean pass is BLOCK: an empty remainder, text that still scores high, more
sentences than the cap, a detector error anywhere, or the clock running out. The detector is passed
in rather than imported, so the caller owns which one is used and tests can script a fake.
"""
import logging
import time
from dataclasses import dataclass
from typing import Callable

from config import SANITIZE_MAX_SENTENCES, SANITIZE_TIMEOUT_SECONDS, THRESHOLD_REVIEW
from pipeline import sentences
from pipeline.detector import DetectorResult, is_usable
from pipeline.policy import decide

log = logging.getLogger(__name__)

Score = Callable[[str], DetectorResult]


@dataclass(frozen=True)
class Cleaned:
    action: str       # "SANITIZE" or "BLOCK"
    text: str         # the cleaned message; "" when the action is BLOCK
    reason_code: str  # CLEANED | NOTHING_LEFT | STILL_FLAGGED | TOO_MANY_SENTENCES
    dropped: int      # how many sentences were deleted  | DETECTOR_ERROR | TIMED_OUT


def _blocked(reason: str, dropped: int = 0) -> Cleaned:
    return Cleaned(action="BLOCK", text="", reason_code=reason, dropped=dropped)


def clean(text: str, score: Score, most: int = SANITIZE_MAX_SENTENCES,
          seconds: float = SANITIZE_TIMEOUT_SECONDS, review: float | None = THRESHOLD_REVIEW) -> Cleaned:
    """Try to clean one message. Never raises: a detector that raises is a BLOCK like any other error.

    `seconds` covers every scoring call together and is checked before each one, so a slow detector
    costs the budget once, not once per sentence."""
    if review is None:
        return _blocked("NO_THRESHOLDS")  # unmeasured thresholds would be a guess, as in policy.decide

    parts = sentences.split(text, most=most)
    if parts is None:
        return _blocked("TOO_MANY_SENTENCES")
    if not parts:
        return _blocked("NOTHING_LEFT")

    until = time.monotonic() + seconds
    keep, dropped = [], 0
    for part in parts:
        if time.monotonic() >= until:
            return _blocked("TIMED_OUT", dropped)
        try:
            result = score(part)
        except Exception:  # a broken detector is a block, and the message never reaches the log
            log.error("the detector raised while cleaning a sentence", exc_info=True)
            return _blocked("DETECTOR_ERROR", dropped)
        if not is_usable(result):
            return _blocked("DETECTOR_ERROR", dropped)
        if result.score >= review:
            dropped += 1
        else:
            keep.append(part)

    if not keep:
        return _blocked("NOTHING_LEFT", dropped)

    rest = " ".join(keep)
    if time.monotonic() >= until:
        return _blocked("TIMED_OUT", dropped)
    try:
        whole = score(rest)
    except Exception:
        log.error("the detector raised while rescoring a cleaned message", exc_info=True)
        return _blocked("DETECTOR_ERROR", dropped)
    if not is_usable(whole):
        return _blocked("DETECTOR_ERROR", dropped)
    # The rescore decides, not the deletion: only a full ALLOW is sent on.
    if decide(whole).action != "ALLOW":
        return _blocked("STILL_FLAGGED", dropped)
    return Cleaned(action="SANITIZE", text=rest, reason_code="CLEANED", dropped=dropped)
