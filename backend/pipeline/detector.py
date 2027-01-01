"""
Detector interface. A detector scores text; it never decides what happens to it.

No detector is trained yet, so the default one always reports an error and the policy blocks.
"""
import logging
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectorResult:
    status: str  # "ok" or "error"
    score: float | None  # 0 (harmless) to 1 (attack), or None on error
    name: str


class Detector(Protocol):
    name: str

    def detect(self, text: str) -> DetectorResult: ...


class UnavailableDetector:
    name = "unavailable"

    def detect(self, text: str) -> DetectorResult:
        return DetectorResult(status="error", score=None, name=self.name)


def get_detector() -> Detector:
    """FastAPI dependency. Week 3 swaps the trained detector in here."""
    return UnavailableDetector()


def is_usable(result: DetectorResult) -> bool:
    """True only for status ok with a real number from 0 to 1. NaN fails the range check."""
    score = result.score
    return (
        result.status == "ok"
        and isinstance(score, (int, float))
        and not isinstance(score, bool)
        and 0 <= score <= 1
    )


def run_detector(detector: Detector, text: str) -> DetectorResult:
    """Run a detector and turn every kind of failure into an error result. Never clamps a score."""
    try:
        result = detector.detect(text)
        if is_usable(result):
            return result
        reason = "error status or unusable score"
    except Exception as exc:
        reason = type(exc).__name__  # the type only: an exception message can contain the prompt
    logger.error("Detector %s failed: %s", detector.name, reason)
    return DetectorResult(status="error", score=None, name=detector.name)
