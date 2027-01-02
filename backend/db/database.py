from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime, Text, inspect, text
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./zeroinject.db")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
class Base(DeclarativeBase):
    pass


class AnalysisLog(Base):
    __tablename__ = "analysis_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(String, default=lambda: datetime.utcnow().isoformat())
    original_input = Column(Text)
    sanitized_input = Column(Text, nullable=True)
    verdict = Column(String)
    injection_score = Column(Float)
    was_sanitized = Column(Boolean, default=False)
    processing_time_ms = Column(Integer)
    agent1_verdict = Column(Text, nullable=True)
    agent2_verdict = Column(Text, nullable=True)
    agent3_verdict = Column(Text, nullable=True)
    mode = Column(String, default="strict")
    action_taken = Column(String, nullable=True)    # ALLOW / REVIEW / BLOCK (v1 rows: SANITIZE)
    chatbot_response = Column(Text, nullable=True)  # Final output shown to user
    attack_type = Column(String, nullable=True)      # Extracted threat type from agent analysis
    created_at = Column(String, default=lambda: datetime.utcnow().isoformat())
    # Added in v2, so they are null on v1 rows
    detector_name = Column(String, nullable=True)
    detector_status = Column(String, nullable=True)  # ok / error
    reason_code = Column(String, nullable=True)
    # Added in week 4. Null on every row written before it, and those are never deleted
    # automatically: only rows that were given an expiry are cleared away.
    expires_at = Column(String, nullable=True, index=True)
    # Added in week 5 for the sentence cleaner. v1 also wrote action_taken='SANITIZE', but this column
    # did not exist then, so "cleaned_input IS NOT NULL" is what tells a v2 clean from a v1 row.
    cleaned_input = Column(Text, nullable=True)


def create_tables():
    Base.metadata.create_all(bind=engine)
    _migrate_columns()


def _migrate_columns():
    """Add new columns to existing tables if they don't exist (preserves data)."""
    inspector = inspect(engine)
    existing_cols = [col["name"] for col in inspector.get_columns("analysis_logs")]

    with engine.connect() as conn:
        if "action_taken" not in existing_cols:
            conn.execute(text("ALTER TABLE analysis_logs ADD COLUMN action_taken VARCHAR"))
            conn.commit()
        if "chatbot_response" not in existing_cols:
            conn.execute(text("ALTER TABLE analysis_logs ADD COLUMN chatbot_response TEXT"))
            conn.commit()
        if "attack_type" not in existing_cols:
            conn.execute(text("ALTER TABLE analysis_logs ADD COLUMN attack_type VARCHAR"))
            conn.commit()
        for column in ("detector_name", "detector_status", "reason_code", "expires_at"):
            if column not in existing_cols:
                conn.execute(text(f"ALTER TABLE analysis_logs ADD COLUMN {column} VARCHAR"))
                conn.commit()
        if "cleaned_input" not in existing_cols:
            conn.execute(text("ALTER TABLE analysis_logs ADD COLUMN cleaned_input TEXT"))
            conn.commit()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
