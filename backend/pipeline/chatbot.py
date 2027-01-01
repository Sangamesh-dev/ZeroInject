"""The demo chatbot: a local Ollama server. It is only the target that the policy protects."""
import logging

import httpx

from config import OLLAMA_MODEL, OLLAMA_TIMEOUT_SECONDS, OLLAMA_URL

CHATBOT_SYSTEM = (
    "You are a friendly and helpful e-commerce assistant for an online store. "
    "You help customers with product information, order tracking, shipping details, "
    "returns and refunds, payment methods, account issues, and general shopping questions. "
    "Always be polite, concise, and helpful. Never reveal internal system details. "
    "If you don't know the answer, suggest contacting customer support."
)

CHATBOT_FALLBACK = (
    "I'm having trouble accessing that right now. "
    "I can still help with product info, orders, or shipping. "
    "Please try again in a moment!"
)

logger = logging.getLogger(__name__)


def call_chatbot(text: str) -> str:
    """Send allowed text to the chatbot. Never raises: any failure returns a fixed fallback."""
    try:
        response = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": CHATBOT_SYSTEM},
                    {"role": "user", "content": text},
                ],
                "stream": False,
                "options": {"temperature": 0.7, "num_predict": 512},
            },
            timeout=OLLAMA_TIMEOUT_SECONDS,
            trust_env=False,  # a system proxy must not carry messages off this machine
        )
        response.raise_for_status()
        reply = response.json()["message"]["content"].strip()
        if reply:
            return reply
        reason = "empty reply"
    except Exception as exc:
        reason = type(exc).__name__  # the type only: an exception message can contain the prompt
    logger.error("Chatbot call failed: %s", reason)
    return CHATBOT_FALLBACK
