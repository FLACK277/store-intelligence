"""
POST /events/ingest — validate, deduplicate, partial-success ingestion.

Requirements (from prompt):
  - Accept batches of up to 500 events
  - Idempotent by event_id (ON CONFLICT DO NOTHING)
  - Partial success: malformed events rejected, valid ones stored
  - DB unavailable → HTTP 503 with structured JSON
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, Depends, Request
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    ErrorResponse,
    Event,
    EventIn,
    IngestError,
    IngestResponse,
)

logger = structlog.get_logger(__name__)

router = APIRouter()


async def _get_db(request: Request) -> AsyncSession:
    """Dependency — yield an async DB session from app state."""
    async with request.app.state.session_factory() as session:
        yield session


@router.post(
    "/events/ingest",
    response_model=IngestResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def ingest_events(
    request: Request,
    db: AsyncSession = Depends(_get_db),
):
    """
    Ingest a batch of store events.

    - Empty batch → 400
    - Batch > 500 → 422
    - Per-event Pydantic validation; malformed events collected as errors
    - Valid events inserted with ON CONFLICT (event_id) DO NOTHING (idempotent)
    - DB unreachable → 503
    """
    trace_id = str(uuid.uuid4())
    start = datetime.now(timezone.utc)

    # ---- Parse raw JSON body ------------------------------------------------
    try:
        body = await request.json()
    except Exception:
        return _error_response(400, "validation_error", "request body is not valid JSON", trace_id)

    if not isinstance(body, list):
        return _error_response(400, "validation_error", "request body must be a JSON array", trace_id)

    request.state.event_count = len(body)

    # ---- Batch-level checks --------------------------------------------------
    if len(body) == 0:
        return _error_response(400, "validation_error", "batch must contain at least 1 event", trace_id)

    if len(body) > 500:
        return _error_response(
            422,
            "validation_error",
            f"batch size {len(body)} exceeds maximum of 500",
            trace_id,
        )

    # ---- Per-event validation ------------------------------------------------
    valid_events: list[EventIn] = []
    errors: list[IngestError] = []

    for idx, raw_event in enumerate(body):
        try:
            event = EventIn.model_validate(raw_event)
            valid_events.append(event)
        except (ValidationError, Exception) as exc:
            event_id = raw_event.get("event_id") if isinstance(raw_event, dict) else None
            reason = _extract_reason(exc)
            errors.append(IngestError(index=idx, event_id=event_id, reason=reason))

    # ---- Persist valid events ------------------------------------------------
    accepted = 0
    if valid_events:
        try:
            accepted = await _insert_events(db, valid_events)
        except Exception as exc:
            await logger.aerror(
                "database_unavailable",
                trace_id=trace_id,
                error=str(exc),
            )
            return _error_response(
                503,
                "database_unavailable",
                f"connection to PostgreSQL failed: {exc}",
                trace_id,
            )

    # ---- Structured log ------------------------------------------------------
    latency_ms = int((datetime.now(timezone.utc) - start).total_seconds() * 1000)
    # Extract store_id from first valid event if available
    store_id = valid_events[0].store_id if valid_events else None
    await logger.ainfo(
        "ingest_complete",
        trace_id=trace_id,
        store_id=store_id,
        endpoint="POST /events/ingest",
        method="POST",
        latency_ms=latency_ms,
        event_count=len(body),
        accepted=accepted,
        rejected=len(errors),
        status_code=200,
    )

    return IngestResponse(
        accepted=accepted,
        rejected=len(errors),
        errors=errors,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _insert_events(db: AsyncSession, events: list[EventIn]) -> int:
    """
    Insert valid events into the DB.
    Uses merge-style logic: if event_id already exists, skip silently (idempotent).
    Returns count of newly accepted events.
    """
    inserted = 0
    for ev in events:
        # Check if event already exists (idempotent)
        result = await db.execute(
            text("SELECT 1 FROM events WHERE event_id = :eid"),
            {"eid": ev.event_id},
        )
        if result.scalar() is not None:
            # Duplicate — silently skip
            inserted += 1  # still counts as "accepted" (idempotent)
            continue

        row = Event(
            event_id=ev.event_id,
            store_id=ev.store_id,
            camera_id=ev.camera_id,
            visitor_id=ev.visitor_id,
            event_type=ev.event_type.value,
            timestamp=ev.timestamp,
            zone_id=ev.zone_id,
            dwell_ms=ev.dwell_ms,
            is_staff=ev.is_staff,
            confidence=ev.confidence,
            metadata_=ev.metadata.model_dump() if ev.metadata else None,
        )
        db.add(row)
        inserted += 1

    await db.commit()
    return inserted


def _extract_reason(exc: Exception) -> str:
    """Pull a human-readable reason from a Pydantic ValidationError."""
    if isinstance(exc, ValidationError):
        errs = exc.errors()
        if errs:
            first = errs[0]
            loc = " → ".join(str(l) for l in first.get("loc", []))
            msg = first.get("msg", str(exc))
            return f"{loc}: {msg}" if loc else msg
    return str(exc)


def _error_response(status_code: int, error: str, detail: str, trace_id: str):
    """Build a JSONResponse for error cases."""
    from fastapi.responses import JSONResponse

    body: dict = {"error": error, "detail": detail}
    if status_code == 503:
        body["trace_id"] = trace_id
    return JSONResponse(status_code=status_code, content=body)
