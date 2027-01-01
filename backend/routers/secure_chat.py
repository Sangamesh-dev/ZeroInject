import time
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from db.database import get_db
from db import crud
from models.schemas import ScreenRequest, SecureChatResponse
from pipeline.chatbot import call_chatbot
from pipeline.detector import Detector, get_detector
from routers.analyze import screen

from security import require  # noqa: E402

router = APIRouter(dependencies=[Depends(require("chat", "admin"))])

# One fixed reply for REVIEW and BLOCK. It never depends on the message.
SAFE_REPLY = (
    "I can help with product questions, order tracking, shipping, returns, "
    "and account support. What would you like to know?"
)


# Plain def, not async: FastAPI then runs the blocking detector, chatbot and database work in a thread.
@router.post("/secure-chat", response_model=SecureChatResponse)
def secure_chat(
    request: ScreenRequest,
    db: Session = Depends(get_db),
    detector: Detector = Depends(get_detector),
):
    """Protect the chatbot: only ALLOW reaches it, with exactly the text that was scored."""
    start_time = time.time()
    screening = screen(detector, request.input)
    if screening["action_taken"] == "ALLOW":
        reply = call_chatbot(request.input)
    elif screening["action_taken"] == "SANITIZE":
        # The cleaned text and nothing else: after a clean the original is never sent.
        reply = call_chatbot(screening["cleaned_input"])
    else:
        reply = SAFE_REPLY
    elapsed_ms = int((time.time() - start_time) * 1000)

    crud.create_log(db, {
        **screening,
        "original_input": request.input,
        "processing_time_ms": elapsed_ms,
        "mode": "middleware",
        "chatbot_response": reply,
    })
    return {**screening, "response": reply, "processing_time_ms": elapsed_ms}
