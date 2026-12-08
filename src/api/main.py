
"""FastAPI application for the RAG assistant."""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
)
from src.config import settings
from src.conversation import ChatSession
from src.pipeline import RAGPipeline
from src.rag_assistant import RAGAssistant


# --------------------------------------------------
# Logging configuration
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s %(levelname)s "
        "%(name)s %(message)s"
    ),
)

logger = logging.getLogger("rag_api")


# --------------------------------------------------
# Application state
# --------------------------------------------------

assistant = None
sessions = {}
sessions_lock = Lock()


def initialize_assistant():
    """Initialize the RAG pipeline and Gemini assistant."""

    global assistant

    pipeline = RAGPipeline(
        database_path=settings.database_path,
        collection_name=settings.collection_name,
    )

    assistant = RAGAssistant(
        pipeline=pipeline,
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )

    logger.info("RAG assistant initialized successfully.")


# --------------------------------------------------
# Application lifespan
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the assistant when the API starts."""

    try:
        initialize_assistant()
    except Exception:
        logger.exception("API startup initialization failed.")

    yield


app = FastAPI(
    title="RAG Assistant API",
    description="REST API for document-based question answering.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# Request logging middleware
# --------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log request ID, status code and response latency."""

    request_id = str(uuid.uuid4())
    start_time = time.perf_counter()

    request.state.request_id = request_id

    try:
        response = await call_next(request)

    except Exception:
        logger.exception(
            "Unhandled request error request_id=%s",
            request_id,
        )

        response = JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    latency_ms = round(
        (time.perf_counter() - start_time) * 1000,
        2,
    )

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%s",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        latency_ms,
    )

    return response


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Check whether the RAG assistant is ready."""

    return {
        "status": "healthy" if assistant is not None else "not_ready"
    }


# --------------------------------------------------
# Ask endpoint
# --------------------------------------------------

@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest, request: Request):
    """Answer a question using retrieved documents and Gemini."""

    if assistant is None:
        raise HTTPException(
            status_code=503,
            detail="RAG assistant is not ready. Check API startup logs.",
        )

    conversation_id = (
        payload.conversation_id or str(uuid.uuid4())
    )

    try:
        with sessions_lock:
            session = sessions.get(conversation_id)

            if session is None:
                session = ChatSession(assistant=assistant)
                sessions[conversation_id] = session

        result = session.ask(payload.question)

        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_count": result["retrieved_count"],
            "abstained": result["abstained"],
            "conversation_id": conversation_id,
            "request_id": request.state.request_id,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "Question processing failed request_id=%s",
            request.state.request_id,
        )

        raise HTTPException(
            status_code=502,
            detail="The RAG assistant could not process the question.",
        ) from exc
