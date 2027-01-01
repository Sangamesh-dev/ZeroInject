from pydantic import BaseModel, ConfigDict, Field
from typing import Optional, List

from config import MAX_INPUT_CHARS


class ScreenRequest(BaseModel):
    """The only input both endpoints accept. Anything else is a 422."""

    model_config = ConfigDict(extra="forbid")

    input: str = Field(min_length=1, max_length=MAX_INPUT_CHARS, pattern=r"\S")  # \S: not only whitespace


class ScreenResponse(BaseModel):
    verdict: str  # BLOCKED | FLAGGED | CLEANED | SAFE
    injection_score: Optional[float]  # None when the detector failed
    action_taken: str  # BLOCK | REVIEW | SANITIZE | ALLOW
    cleaned_input: str | None = None  # the text actually sent, on a SANITIZE; null otherwise
    reason_code: str
    detector_name: str
    detector_status: str  # ok | error
    processing_time_ms: int


class SecureChatResponse(ScreenResponse):
    response: str


class StatsResponse(BaseModel):
    total_analyzed: int
    blocked_count: int
    flagged_count: int
    safe_count: int
    block_rate_percent: float
    avg_injection_score: Optional[float]  # None when no row has a score
    top_threat_types: List[str]
    attacks_prevented: int = 0  # leaves out blocks caused by a detector failure
    review_count: int = 0  # v2 REVIEW plus v1 SANITIZE rows, which have no cleaned_input
    sanitize_count: int = 0  # v2 cleans only: action SANITIZE with a cleaned_input
    blocked_action_count: int = 0
    attack_rate_percent: float = 0.0
    avg_processing_time_ms: float = 0.0
