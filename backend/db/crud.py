from sqlalchemy.orm import Session
from sqlalchemy import and_, func, or_
from datetime import datetime, timedelta, timezone
from db.database import AnalysisLog
from db.redact import redact
from typing import Optional
import json

from config import RETENTION_DAYS

REDACTED_FIELDS = ("original_input", "sanitized_input", "chatbot_response", "cleaned_input")


def create_log(db: Session, data: dict) -> AnalysisLog:
    """The one place a row is written: personal details go out here, and an expiry goes in."""
    data = {**data, **{name: redact(data[name]) for name in REDACTED_FIELDS if data.get(name)}}
    data.setdefault("expires_at", (datetime.now(timezone.utc) + timedelta(days=RETENTION_DAYS)).isoformat())
    log = AnalysisLog(**data)
    db.add(log)
    db.commit()
    db.refresh(log)
    return log


def get_logs(db: Session, verdict: Optional[str] = None, limit: int = 100):
    query = db.query(AnalysisLog)
    if verdict:
        query = query.filter(AnalysisLog.verdict == verdict.upper())
    return query.order_by(AnalysisLog.id.desc()).limit(limit).all()


def get_stats(db: Session) -> dict:
    total = db.query(func.count(AnalysisLog.id)).scalar() or 0
    blocked = db.query(func.count(AnalysisLog.id)).filter(AnalysisLog.verdict == "BLOCKED").scalar() or 0
    flagged = db.query(func.count(AnalysisLog.id)).filter(AnalysisLog.verdict == "FLAGGED").scalar() or 0
    safe = db.query(func.count(AnalysisLog.id)).filter(AnalysisLog.verdict == "SAFE").scalar() or 0
    avg_score = db.query(func.avg(AnalysisLog.injection_score)).scalar()
    avg_processing = db.query(func.avg(AnalysisLog.processing_time_ms)).scalar() or 0.0
    block_rate = (blocked / total * 100) if total > 0 else 0.0

    # Middleware-specific stats
    blocked_action = db.query(func.count(AnalysisLog.id)).filter(AnalysisLog.action_taken == "BLOCK").scalar() or 0
    # v1 wrote action_taken='SANITIZE' for the middle action and had no cleaned_input column, so:
    #   v2 clean:       action_taken = 'SANITIZE' AND cleaned_input IS NOT NULL  -> sanitize_count
    #   v1 leftover:    action_taken = 'SANITIZE' AND cleaned_input IS NULL      -> review_count, as before
    sanitize_action = db.query(func.count(AnalysisLog.id)).filter(
        AnalysisLog.action_taken == "SANITIZE", AnalysisLog.cleaned_input.isnot(None)).scalar() or 0
    review_action = db.query(func.count(AnalysisLog.id)).filter(or_(
        AnalysisLog.action_taken == "REVIEW",
        and_(AnalysisLog.action_taken == "SANITIZE", AnalysisLog.cleaned_input.is_(None)))).scalar() or 0
    # A block caused by a broken detector is not a prevented attack
    detector_failures = db.query(func.count(AnalysisLog.id)).filter(AnalysisLog.action_taken == "BLOCK", AnalysisLog.detector_status == "error").scalar() or 0
    attacks_prevented = blocked_action + review_action - detector_failures
    attack_rate = (attacks_prevented / total * 100) if total > 0 else 0.0

    # Extract top threat types from attack_type column
    from collections import Counter
    attack_rows = (
        db.query(AnalysisLog.attack_type)
        .filter(AnalysisLog.attack_type.isnot(None))
        .order_by(AnalysisLog.id.desc())
        .limit(500)
        .all()
    )
    threat_types = [row[0] for row in attack_rows if row[0]]
    top = [t for t, _ in Counter(threat_types).most_common(5)]

    return {
        "total_analyzed": total,
        "blocked_count": blocked,
        "flagged_count": flagged,
        "safe_count": safe,
        "block_rate_percent": round(block_rate, 2),
        "avg_injection_score": None if avg_score is None else round(float(avg_score), 3),
        "top_threat_types": top,
        "attacks_prevented": attacks_prevented,
        "review_count": review_action,
        # A cleaned message is still sent to the chatbot, so it is not counted as an attack prevented:
        # the cleaning report, not this counter, says how often an attack survived a clean.
        "sanitize_count": sanitize_action,
        "blocked_action_count": blocked_action,
        "attack_rate_percent": round(attack_rate, 2),
        "avg_processing_time_ms": round(float(avg_processing), 0),
    }


def _expired(db: Session, now: Optional[str] = None):
    """Rows that were given an expiry and have passed it. A null expiry is never touched."""
    moment = now or datetime.now(timezone.utc).isoformat()
    return db.query(AnalysisLog).filter(AnalysisLog.expires_at.isnot(None), AnalysisLog.expires_at <= moment)


def count_expired(db: Session, now: Optional[str] = None) -> int:
    return _expired(db, now).count()


def delete_expired(db: Session, now: Optional[str] = None) -> int:
    gone = _expired(db, now).delete(synchronize_session=False)
    db.commit()
    return gone
