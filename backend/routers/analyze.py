import time
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
import config
from models.schemas import ScreenRequest, ScreenResponse
from pipeline.detector import Detector, get_detector, run_detector
from pipeline.policy import VERDICTS, decide
from pipeline.sanitize import clean
from db.database import get_db
from db import crud

from security import require  # noqa: E402

router = APIRouter(dependencies=[Depends(require("chat", "admin"))])


def screen(detector: Detector, text: str, cleaning: bool | None = None) -> dict:
    """Score the text and apply the policy. Both endpoints use this, so they always agree.

    With the cleaner switched on, a REVIEW or BLOCK that came from a real score is given one chance
    to be cleaned. Read at call time, not bound at import, so an operator's setting and a test's
    monkeypatch both take effect."""
    result = run_detector(detector, text)
    decision = decide(result)
    screening = {
        "verdict": VERDICTS[decision.action],
        "injection_score": result.score,
        "action_taken": decision.action,
        "reason_code": decision.reason_code,
        "detector_name": result.name,
        "detector_status": result.status,
        "cleaned_input": None,
    }
    if cleaning is None:
        cleaning = config.SANITIZE_ENABLED
    # Only a decision from a real score is worth cleaning. A detector error, or missing thresholds,
    # means the score cannot be trusted at all, so the block stands and nothing is scored again.
    if cleaning and decision.action in ("REVIEW", "BLOCK") and decision.reason_code.startswith("SCORE_"):
        cleaned = clean(text, lambda part: run_detector(detector, part))
        action = cleaned.action  # SANITIZE or BLOCK, never ALLOW
        screening |= {"verdict": VERDICTS[action], "action_taken": action,
                      "reason_code": cleaned.reason_code,
                      "cleaned_input": cleaned.text if action == "SANITIZE" else None}
    return screening


# Plain def, not async: FastAPI then runs the blocking detector and database work in a thread.
@router.post("/analyze", response_model=ScreenResponse)
def analyze_input(
    request: ScreenRequest,
    db: Session = Depends(get_db),
    detector: Detector = Depends(get_detector),
):
    start_time = time.time()
    screening = screen(detector, request.input)
    elapsed_ms = int((time.time() - start_time) * 1000)

    crud.create_log(db, {
        **screening,
        "action_taken": None,  # as in v1: nothing was sent or stopped, so it is not a prevented attack
        "original_input": request.input,
        "processing_time_ms": elapsed_ms,
        "mode": "analyze",
    })
    return {**screening, "processing_time_ms": elapsed_ms}
