"""
The trained detector: DeBERTa-v3-small, the median seed chosen in week 3 part 2.

Everything here fails closed. If the weights, their hash, the tokenizer or the thresholds are
missing or wrong, the caller gets UnavailableDetector and every request is blocked. There is no
second model to fall back to, by design: a quietly different detector would make every number in
the README a lie.

torch is imported only inside load_model, so the API and its tests run without it.
"""
import concurrent.futures
import hashlib
import json
import logging
from pathlib import Path

from pipeline.detector import DetectorResult, UnavailableDetector

logger = logging.getLogger(__name__)

AT_ONCE = 2  # scorings at the same time; each one holds a CPU core for about 30 ms a message
TIMEOUT_SECONDS = 5.0
WARM_UP = "where is my parcel?"


def read_thresholds(results: Path, run: str) -> dict | None:
    """The thresholds the comparison chose, read from data/dl_results.json. Never retyped here."""
    try:
        saved = json.loads(Path(results).read_text("utf-8"))
        found = saved["per_run"][run]["thresholds"]
        review, block = float(found["review"]), float(found["block"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        logger.error("No thresholds for %s: %s", run, type(exc).__name__)
        return None
    return {"review": review, "block": block}


def read_hash(results: Path, run: str) -> str | None:
    try:
        return json.loads(Path(results).read_text("utf-8"))["models"][run]["sha256"]
    except (OSError, KeyError, TypeError) as exc:
        logger.error("No weight hash for %s: %s", run, type(exc).__name__)
        return None


def load_model(path: Path, settings: dict):
    """Read the saved model on the CPU. The only place that needs torch."""
    from dl import deberta

    return deberta.load(path, device="cpu")


class TrainedDetector:
    """Scores one message at a time, with a limit on how many run at once and how long they may take."""

    def __init__(self, model, name: str, at_once: int = AT_ONCE, timeout: float = TIMEOUT_SECONDS):
        self.model, self.name, self.timeout = model, name, timeout
        # The pool is the limit: only `at_once` scorings run, the rest queue. A caller that waits
        # too long gives up and blocks. shortcut: an abandoned scoring still finishes in the
        # background and holds its slot; upgrade if queues outlive a request.
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=at_once, thread_name_prefix="detector")

    def detect(self, text: str) -> DetectorResult:
        future = self.pool.submit(self.model.score, [text])
        try:
            score = future.result(timeout=self.timeout)[0]
        except concurrent.futures.TimeoutError:
            future.cancel()
            logger.error("Detector %s: over %.2fs waiting or scoring", self.name, self.timeout)
            return DetectorResult(status="error", score=None, name=self.name)
        return DetectorResult(status="ok", score=score, name=self.name)


def build_detector(path: Path, results: Path, run: str, at_once: int = AT_ONCE,
                   timeout: float = TIMEOUT_SECONDS):
    """Check everything, then load once and warm up. Any problem gives UnavailableDetector."""
    path, results = Path(path), Path(results)
    weights, settings = path.with_suffix(".safetensors"), path.with_suffix(".json")
    tokenizer = path.with_name(path.stem + "-tokenizer")
    want = read_hash(results, run)
    thresholds = read_thresholds(results, run)

    for name, there in (("weights", weights.is_file()), ("settings", settings.is_file()),
                        ("tokenizer", tokenizer.is_dir() and any(tokenizer.iterdir())),
                        ("hash", want is not None), ("thresholds", thresholds is not None)):
        if not there:
            logger.error("Detector %s is unavailable: %s missing", run, name)
            return UnavailableDetector()

    here = hashlib.sha256(weights.read_bytes()).hexdigest()
    if here != want:
        logger.error("Detector %s is unavailable: the weights do not match the hash in %s", run, results.name)
        return UnavailableDetector()

    try:
        model = load_model(path, json.loads(settings.read_text("utf-8")).get("settings", {}))
        detector = TrainedDetector(model, run, at_once, timeout)
        warm = detector.detect(WARM_UP)  # one real scoring, so the first request is not the slow one
        if warm.status != "ok":
            raise RuntimeError("the warm-up message did not score")
    except Exception as exc:
        logger.error("Detector %s is unavailable: %s while loading", run, type(exc).__name__)
        return UnavailableDetector()
    logger.info("Detector %s ready: review %.4f, block %.4f", run, thresholds["review"], thresholds["block"])
    return detector
