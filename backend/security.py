"""
Who may call what, how often, and how much they may send.

Only SHA-256 hashes of the keys are held, compared in constant time. A key never appears in a
reply, a log line or an error message. The server refuses to start unless both hashes are set.
"""
import hashlib
import hmac
import math
import logging
import os
import time
from collections import defaultdict

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

KEY_HASHES = {
    "chat": os.getenv("API_KEY_CHAT_SHA256", "").strip().lower(),
    "admin": os.getenv("API_KEY_ADMIN_SHA256", "").strip().lower(),
}
LIMITS = {
    "chat": int(os.getenv("RATE_LIMIT_CHAT", "30")),      # a minute, per key
    "admin": int(os.getenv("RATE_LIMIT_ADMIN", "60")),
    "failed": int(os.getenv("RATE_LIMIT_FAILED", "10")),  # a minute, per address
}
WINDOW_SECONDS = 60
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(32 * 1024)))

seen: dict[str, list[float]] = defaultdict(list)  # one process, one dict: restarting clears it


def check_keys_present() -> None:
    """Called by startup. A server with no keys would be an open door, so it does not start."""
    missing = [f"API_KEY_{role.upper()}_SHA256" for role, value in KEY_HASHES.items() if len(value) != 64]
    if missing:
        raise RuntimeError(f"Set {' and '.join(missing)} before starting. See python -m tools.keys.")


def role_for(key: str) -> str | None:
    """Constant-time comparison against both hashes, so timing cannot reveal a key."""
    if not key:
        return None
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    found = None
    for role, want in KEY_HASHES.items():  # both are always compared
        if len(want) == 64 and hmac.compare_digest(digest, want):
            found = role
    return found


def address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def over_limit(bucket: str, limit: int) -> int | None:
    """Count this call. Returns the seconds to wait if the bucket is now over its limit."""
    now = time.monotonic()
    hits = [t for t in seen[bucket] if now - t < WINDOW_SECONDS]
    hits.append(now)
    seen[bucket] = hits
    if len(hits) > limit:
        # When the oldest call in the window falls out, there is room again.
        return min(WINDOW_SECONDS, max(1, math.ceil(WINDOW_SECONDS - (now - hits[0]))))
    return None


def too_many(retry: int) -> HTTPException:
    return HTTPException(429, "Too many requests. Try again shortly.", headers={"Retry-After": str(retry)})


def require(*roles: str):
    """FastAPI dependency: this endpoint needs one of these roles, and counts against its limit."""

    def check(request: Request) -> str:
        role = role_for(request.headers.get("X-API-Key", ""))
        if role is None:
            retry = over_limit(f"failed:{address(request)}", LIMITS["failed"])
            if retry:
                logger.warning("Too many failed keys from %s", address(request))
                raise too_many(retry)
            raise HTTPException(401, "Invalid or missing API key.")
        if role not in roles:
            raise HTTPException(403, "This key may not use this endpoint.")
        retry = over_limit(f"key:{role}", LIMITS[role])
        if retry:
            raise too_many(retry)
        return role

    return check


class BodyLimit:
    """
    ASGI middleware: the body is capped as it is read, and it must be JSON.

    Without this the app would buffer whatever was sent before pydantic ever saw it.
    """

    def __init__(self, app, max_bytes: int = MAX_BODY_BYTES, methods=("POST", "PUT", "PATCH")):
        self.app, self.max_bytes, self.methods = app, max_bytes, methods

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in self.methods:
            return await self.app(scope, receive, send)
        headers = {k.lower(): v for k, v in scope["headers"]}
        kind = headers.get(b"content-type", b"").decode("latin-1").split(";")[0].strip().lower()
        if kind != "application/json":
            return await self.refuse(415, "Send application/json.", scope, receive, send)
        length = headers.get(b"content-length")
        if length is not None and length.isdigit() and int(length) > self.max_bytes:
            return await self.refuse(413, "Request body too large.", scope, receive, send)
        if length is not None:
            return await self.app(scope, receive, send)
        # No length given: read no more than the cap plus one byte, then hand on what was read.
        body, more = b"", True
        while more:
            message = await receive()
            if message["type"] != "http.request":
                break
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.max_bytes:
                return await self.refuse(413, "Request body too large.", scope, receive, send)
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        return await self.app(scope, replay, send)

    async def refuse(self, status, detail, scope, receive, send):
        await JSONResponse({"detail": detail}, status_code=status)(scope, receive, send)
