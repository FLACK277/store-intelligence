"""FastAPI entrypoint for ingestion, health, and analytics routes."""

from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.health import router as health_router
from app.ingestion import router as ingestion_router
from app.metrics import router as metrics_router
from app.funnel import router as funnel_router
from app.anomalies import router as anomalies_router
from app.models import Base, get_engine, get_session_factory
from app.phase3 import default_phase2_events_path, default_phase3_pos_path


def _configure_logging():
    """Configure structlog with JSON output for structured logging."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer()
            if sys.stderr.isatty()
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


async def _load_phase3_data(engine, session_factory):
    """Load Phase 2 events and Brigade POS transactions for Phase 3 analytics."""
    if os.environ.get("LOAD_PHASE3_DATA", "true").lower() != "true":
        return

    log = structlog.get_logger("phase3_loader")
    events_path = default_phase2_events_path()
    pos_path = default_phase3_pos_path()

    if not events_path.exists():
        await log.awarning("phase2_events_not_found", path=events_path)
    if not pos_path.exists():
        await log.awarning("phase3_pos_not_found", path=pos_path)
    if not events_path.exists() and not pos_path.exists():
        return

    from scripts.load_phase3_data import _load_events, _load_pos

    async with session_factory() as session:
        events_inserted = await _load_events(session, events_path) if events_path.exists() else 0
        pos_inserted = await _load_pos(session, pos_path) if pos_path.exists() else 0
        await session.commit()

    await log.ainfo(
        "phase3_data_loaded",
        events_inserted=events_inserted,
        events_path=str(events_path),
        pos_inserted=pos_inserted,
        pos_path=str(pos_path),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create DB tables on startup, load POS data, dispose engine on shutdown."""
    _configure_logging()
    log = structlog.get_logger("lifespan")

    engine = get_engine()
    app.state.engine = engine
    app.state.session_factory = get_session_factory(engine)
    app.state.start_time = time.time()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    await _load_phase3_data(engine, app.state.session_factory)

    await log.ainfo("startup_complete", db_url=str(engine.url))
    yield

    await engine.dispose()
    await log.ainfo("shutdown_complete")


app = FastAPI(
    title="Store Intelligence API",
    description="Retail analytics: event ingestion, metrics, funnel, anomalies",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    """Return a small API landing payload for browsers and smoke tests."""
    return {
        "service": "Store Intelligence API",
        "status_endpoint": "/health",
        "docs": "/docs",
        "dashboard": "http://localhost:8001",
        "demo_store_id": "STORE_BLR_002",
        "demo_metrics": "/stores/STORE_BLR_002/metrics",
    }


@app.middleware("http")
async def structured_logging_middleware(request: Request, call_next):
    """Log every request with trace_id, latency, and structured fields."""
    trace_id = str(uuid.uuid4())
    request.state.trace_id = trace_id
    start = time.time()

    response = await call_next(request)

    latency_ms = int((time.time() - start) * 1000)
    log = structlog.get_logger("request")

    store_id = None
    path_parts = request.url.path.strip("/").split("/")
    if "stores" in path_parts:
        idx = path_parts.index("stores")
        if idx + 1 < len(path_parts):
            store_id = path_parts[idx + 1]

    log_data = {
        "trace_id": trace_id,
        "store_id": store_id,
        "endpoint": f"{request.method} {request.url.path}",
        "method": request.method,
        "latency_ms": latency_ms,
        "status_code": response.status_code,
    }
    
    if "events/ingest" in request.url.path and request.method == "POST":
        log_data["event_count"] = getattr(request.state, "event_count", None)

    await log.ainfo("http_request", **log_data)
    return response


app.include_router(ingestion_router)
app.include_router(health_router)
app.include_router(metrics_router)
app.include_router(funnel_router)
app.include_router(anomalies_router)
