from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from typing import Optional, List
from db.database import get_db
from db import crud
import json

from security import require  # noqa: E402

router = APIRouter(dependencies=[Depends(require("admin"))])


@router.get("/logs")
def get_logs(
    verdict: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    logs = crud.get_logs(db, verdict=verdict, limit=limit)
    result = []
    for log in logs:
        entry = {
            "id": log.id,
            "timestamp": log.timestamp,
            "original_input": log.original_input,
            "sanitized_input": log.sanitized_input,
            # Week 5: the text actually sent to the chatbot after a clean. Null on every other row,
            # and on every v1 row, which is what tells a v1 SANITIZE from a v2 one.
            "cleaned_input": getattr(log, "cleaned_input", None),
            "verdict": log.verdict,
            "injection_score": log.injection_score,
            "was_sanitized": log.was_sanitized,
            "processing_time_ms": log.processing_time_ms,
            "mode": log.mode,
            "action_taken": getattr(log, "action_taken", None),
            "chatbot_response": getattr(log, "chatbot_response", None),
            "attack_type": getattr(log, "attack_type", None),
            "detector_name": log.detector_name,
            "detector_status": log.detector_status,
            "reason_code": log.reason_code,
            "created_at": log.created_at,
            "agent1_verdict": _safe_parse(log.agent1_verdict),
            "agent2_verdict": _safe_parse(log.agent2_verdict),
            "agent3_verdict": _safe_parse(log.agent3_verdict),
        }
        result.append(entry)
    return result


def _safe_parse(val):
    if not val:
        return None
    try:
        return json.loads(val)
    except Exception:
        return val
