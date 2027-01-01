import logging
import os
import traceback
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from db.database import create_tables
from routers import analyze, logs, stats, secure_chat
from dataset.loader import is_dataset_loaded
from pipeline.detector import get_detector
from starlette.middleware.trustedhost import TrustedHostMiddleware
from contextlib import asynccontextmanager

load_dotenv()

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    yield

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
frontend_url = os.getenv("FRONTEND_URL", "http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        frontend_url,
        "http://localhost:5173",
        "http://localhost:3000",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://localhost:5176",
        "http://localhost:5177",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Added last, so it runs first. Stops a website that points its own domain at 127.0.0.1 from reading the API.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

# Lifespan handles DB tables on startup



# Routers
app.include_router(analyze.router, prefix="/api")
app.include_router(logs.router, prefix="/api")
app.include_router(stats.router, prefix="/api")
app.include_router(secure_chat.router, prefix="/api")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "detector": get_detector().name,
        "dataset_loaded": is_dataset_loaded(),
    }
