from sqlalchemy.orm import Session
from sqlalchemy import func
from db.database import AnalysisLog
from typing import Optional
import json


def create_log(db: Session, data: dict) -> AnalysisLog:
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
    # SANITIZE is the v1 name for the middle action
    review_action = db.query(func.count(AnalysisLog.id)).filter(AnalysisLog.action_taken.in_(["REVIEW", "SANITIZE"])).scalar() or 0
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
        "blocked_action_count": blocked_action,
        "attack_rate_percent": round(attack_rate, 2),
        "avg_processing_time_ms": round(float(avg_processing), 0),
    }
