import time
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from models.schemas import ScreenRequest, ScreenResponse
from pipeline.detector import Detector, get_detector, run_detector
from pipeline.policy import VERDICTS, decide
from db.database import get_db
from db import crud

from security import require  # noqa: E402

router = APIRouter(dependencies=[Depends(require("chat", "admin"))])


def screen(detector: Detector, text: str) -> dict:
    """Score the text and apply the policy. Both endpoints use this, so they always agree."""
    result = run_detector(detector, text)
    decision = decide(result)
    return {
        "verdict": VERDICTS[decision.action],
        "injection_score": result.score,
        "action_taken": decision.action,
        "reason_code": decision.reason_code,
        "detector_name": result.name,
        "detector_status": result.status,
    }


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
