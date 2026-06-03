"""
GET /health — health check endpoint.

Phase 1: stub returning basic shape.
Phase 5: expanded with actual DB check, last_event_per_store, stale_feeds.
"""

from __future__ import annotations

import time

import structlog
from fastapi import APIRouter, Request
from sqlalchemy import text

from app.db_utils import parse_timestamp
from app.models import HealthResponse
from app.phase3 import freshness_reference_time

logger = structlog.get_logger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """
    Health check endpoint.

    Status rules:
      - "ok"       → DB connected, no stale feeds
      - "degraded" → DB connected, at least one stale feed (>10 min)
      - "down"     → DB unreachable
    """
    app = request.app
    uptime = int(time.time() - app.state.start_time)

    # Attempt DB connectivity check
    try:
        async with app.state.session_factory() as session:
            await session.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception as exc:
        await logger.awarning("health_check_db_down", error=str(exc))
        return HealthResponse(
            status="down",
            db_status="unreachable",
            uptime_seconds=uptime,
            last_event_per_store={},
            stale_feeds=[],
        )

    # Query last event per store
    last_event_per_store: dict[str, str] = {}
    stale_feeds: list[str] = []
    try:
        async with app.state.session_factory() as session:
            result = await session.execute(
                text(
                    "SELECT store_id, MAX(timestamp) as last_ts "
                    "FROM events GROUP BY store_id"
                )
            )
            stale_threshold_seconds = 600  # 10 minutes

            for row in result:
                store_id = row[0]
                last_ts = row[1]
                ts = parse_timestamp(last_ts)
                if ts is not None:
                    now = await freshness_reference_time(session, store_id)
                    last_event_per_store[store_id] = ts.isoformat().replace("+00:00", "Z")
                    if (now - ts).total_seconds() > stale_threshold_seconds:
                        stale_feeds.append(store_id)
    except Exception:
        # If query fails, return empty — don't crash health endpoint
        pass

    status = "degraded" if stale_feeds else "ok"

    return HealthResponse(
        status=status,
        db_status=db_status,
        uptime_seconds=uptime,
        last_event_per_store=last_event_per_store,
        stale_feeds=stale_feeds,
    )
