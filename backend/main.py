import asyncio
import logging
import os
import traceback
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from config import (DETECTOR_AT_ONCE, DETECTOR_PATH, DETECTOR_RESULTS, DETECTOR_RUN,
                    DETECTOR_TIMEOUT_SECONDS)
from db import crud, database
from db.database import create_tables
from routers import analyze, logs, stats, secure_chat
from pipeline.detector import set_detector
from pipeline.trained import build_detector
from security import BodyLimit, check_keys_present
from starlette.middleware.trustedhost import TrustedHostMiddleware
from contextlib import asynccontextmanager

load_dotenv()

logger = logging.getLogger(__name__)

def clear_expired_rows() -> None:
    """Only rows that were given an expiry and have passed it. Older rows are left alone."""
    with database.SessionLocal() as db:  # looked up now, not at import: tests swap it
        gone = crud.delete_expired(db)
    if gone:
        logger.info("Retention: deleted %d expired rows", gone)


async def clear_expired_rows_daily() -> None:
    while True:
        await asyncio.sleep(24 * 60 * 60)
        await asyncio.to_thread(clear_expired_rows)


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_keys_present()  # before anything else: no keys, no server
    create_tables()
    # One load, one warm-up, reused by every request. Missing or altered weights give the
    # unavailable detector, and then the policy blocks everything.
    set_detector(build_detector(DETECTOR_PATH, DETECTOR_RESULTS, DETECTOR_RUN,
                                DETECTOR_AT_ONCE, DETECTOR_TIMEOUT_SECONDS))
    clear_expired_rows()
    daily = asyncio.create_task(clear_expired_rows_daily())
    try:
        yield
    finally:
        daily.cancel()

app = FastAPI(title="ZeroInject Shield API", version="2.0.0-dev", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # FastAPI's default reply echoes the input back, and its list format breaks the dashboard.
    return JSONResponse({"detail": "Invalid request. Check the fields and their limits."}, status_code=422)


@app.middleware("http")
async def hide_errors(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:
        # Log the type and the stack, never the message: a database error's message contains the prompt.
        stack = "".join(traceback.format_tb(exc.__traceback__))
        logger.error("%s on %s %s\n%s", type(exc).__name__, request.method, request.url.path, stack)
        return JSONResponse({"detail": "Internal server error."}, status_code=500)


# CORS. Added after hide_errors so that it also covers the error replies above.
# Only the two frontends in this repository: the dashboard on 5173 and NovaCart on 5174.
ALLOWED_ORIGINS = [
    os.getenv("DASHBOARD_URL", "http://localhost:5173"),
    os.getenv("NOVACART_URL", "http://localhost:5174"),
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# The body cap and the JSON content type, checked before the body is buffered or routed.
app.add_middleware(BodyLimit)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

# Lifespan handles DB tables on startup



# Routers
app.include_router(analyze.router, prefix="/api")
app.include_router(logs.router, prefix="/api")
app.include_router(stats.router, prefix="/api")
app.include_router(secure_chat.router, prefix="/api")


@app.get("/api/health")
def health():
    """Open, and deliberately empty: naming the detector would tell an attacker what to evade."""
    return {"status": "ok"}
