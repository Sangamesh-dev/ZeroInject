"""
Detector interface. A detector scores text; it never decides what happens to it.

The trained detector is DeBERTa-v3-small, run `deberta-2-seed0` from week 3, which `main.py` loads
once at startup through `pipeline.trained.build_detector` and installs here with `set_detector`.
Until that happens, and whenever the weights, their hash, the tokenizer or the thresholds are
missing or wrong, the default stays `UnavailableDetector`: it reports an error and the policy blocks.
There is no fallback to another model.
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


_detector: "Detector" = UnavailableDetector()


def set_detector(detector: "Detector") -> None:
    """Called once, by startup. Loading a model per request would cost half a second each time."""
    global _detector
    _detector = detector


def get_detector() -> Detector:
    """FastAPI dependency: the one detector built at startup. It never loads anything."""
    return _detector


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
