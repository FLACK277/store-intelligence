"""
Phase 3 — Anomalies API Endpoint.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select, func, distinct
from sqlalchemy.ext.asyncio import AsyncSession

from app.db_utils import parse_timestamp
from app.models import Event
from app.phase3 import analytics_day_window, attributed_purchase_visitors, freshness_reference_time

router = APIRouter()

async def _get_db(request: Request) -> AsyncSession:
    async with request.app.state.session_factory() as session:
        yield session


def get_env_int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


def get_env_float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))


@router.get("/stores/{store_id}/anomalies")
async def get_anomalies(store_id: str, db: AsyncSession = Depends(_get_db)):
    """
    GET /stores/{id}/anomalies
    """
    anomalies = []
    now = await freshness_reference_time(db, store_id)
    today_start, today_end = await analytics_day_window(db, store_id)

    QUEUE_WARN = get_env_int("QUEUE_SPIKE_WARN_THRESHOLD", 5)
    QUEUE_CRIT = get_env_int("QUEUE_SPIKE_CRITICAL_THRESHOLD", 10)
    CONV_DROP = get_env_float("CONVERSION_DROP_THRESHOLD", 0.80)
    ABANDON_WARN = get_env_float("ABANDONMENT_WARN_THRESHOLD", 0.25)
    DEAD_ZONE_MIN = get_env_int("DEAD_ZONE_MINUTES", 30)
    STALE_FEED_MIN = get_env_int("STALE_FEED_MINUTES", 10)

    # 1. BILLING_QUEUE_SPIKE
    res_queue = await db.execute(
        select(Event.metadata_, Event.timestamp)
        .where(
            Event.store_id == store_id,
            Event.event_type == "BILLING_QUEUE_JOIN",
        )
        .order_by(Event.timestamp.desc())
        .limit(1)
    )
    queue_row = res_queue.first()
    if queue_row and queue_row[0]:
        qd = queue_row[0].get("queue_depth")
        ts = parse_timestamp(queue_row[1])
        if qd is not None and ts is not None:
            qd = int(qd)
            if qd > QUEUE_WARN:
                severity = "CRITICAL" if qd > QUEUE_CRIT else "WARN"
                anomalies.append({
                    "type": "BILLING_QUEUE_SPIKE",
                    "severity": severity,
                    "detected_at": ts.isoformat().replace("+00:00", "Z"),
                    "detail": f"Queue depth {qd} — threshold {QUEUE_WARN}",
                    "suggested_action": "Open additional billing counter or redirect staff",
                })

    # 2. STALE_FEED
    res_last = await db.execute(
        select(func.max(Event.timestamp)).where(Event.store_id == store_id)
    )
    last_ts = parse_timestamp(res_last.scalar())
    if last_ts:
        diff_mins = (now - last_ts).total_seconds() / 60
        if diff_mins > STALE_FEED_MIN:
            anomalies.append({
                "type": "STALE_FEED",
                "severity": "CRITICAL",
                "detected_at": now.isoformat().replace("+00:00", "Z"),
                "detail": f"Last event was {int(diff_mins)} minutes ago",
                "suggested_action": "Check camera feeds and pipeline status",
            })

    # 3. DEAD_ZONE
    res_zones = await db.execute(
        select(distinct(Event.zone_id)).where(
            Event.store_id == store_id,
            Event.zone_id.is_not(None),
        )
    )
    for (zone_id,) in res_zones:
        res_z_last = await db.execute(
            select(func.max(Event.timestamp)).where(
                Event.store_id == store_id,
                Event.zone_id == zone_id,
                Event.event_type == "ZONE_ENTER",
            )
        )
        last_enter = parse_timestamp(res_z_last.scalar())
        if last_enter:
            z_diff_mins = (now - last_enter).total_seconds() / 60
            if z_diff_mins > DEAD_ZONE_MIN:
                anomalies.append({
                    "type": "DEAD_ZONE",
                    "severity": "INFO",
                    "detected_at": now.isoformat().replace("+00:00", "Z"),
                    "detail": f"No visits to {zone_id} zone in {int(z_diff_mins)} minutes",
                    "suggested_action": "Check zone display or consider promotional placement",
                })

    # 4. HIGH_BILLING_ABANDONMENT (today)
    res_joins = await db.execute(
        select(func.count(Event.event_id)).where(
            Event.store_id == store_id,
            Event.event_type == "BILLING_QUEUE_JOIN",
            Event.timestamp >= today_start,
            Event.timestamp < today_end,
        )
    )
    joins = res_joins.scalar() or 0
    res_abandons = await db.execute(
        select(func.count(Event.event_id)).where(
            Event.store_id == store_id,
            Event.event_type == "BILLING_QUEUE_ABANDON",
            Event.timestamp >= today_start,
            Event.timestamp < today_end,
        )
    )
    abandons = res_abandons.scalar() or 0
    if joins > 0:
        abandon_rate = abandons / joins
        if abandon_rate >= ABANDON_WARN:
            anomalies.append({
                "type": "HIGH_BILLING_ABANDONMENT",
                "severity": "WARN",
                "detected_at": now.isoformat().replace("+00:00", "Z"),
                "detail": f"Billing abandon rate {abandon_rate:.0%} ({abandons}/{joins} joins)",
                "suggested_action": "Review checkout staffing and queue management",
            })

    # 5. CONVERSION_DROP (today vs prior 7 days) — SQLAlchemy for SQLite/Postgres
    hist_start = today_start - timedelta(days=7)

    async def _entry_count(start: datetime, end: datetime) -> int:
        res = await db.execute(
            select(func.count(distinct(Event.visitor_id))).where(
                Event.store_id == store_id,
                Event.event_type == "ENTRY",
                Event.is_staff.is_(False),
                Event.timestamp >= start,
                Event.timestamp < end,
            )
        )
        return res.scalar() or 0

    async def _converted_count(start: datetime, end: datetime) -> int:
        return len(await attributed_purchase_visitors(db, store_id, start, end))

    today_entries = await _entry_count(today_start, today_end)
    today_converted = await _converted_count(today_start, today_end)
    today_rate = (today_converted / today_entries) if today_entries > 0 else 0.0

    hist_entries = await _entry_count(hist_start, today_start)
    if hist_entries > 0:
        hist_converted = await _converted_count(hist_start, today_start)
        hist_rate = hist_converted / hist_entries
        if today_rate < (hist_rate * CONV_DROP):
            anomalies.append({
                "type": "CONVERSION_DROP",
                "severity": "WARN",
                "detected_at": now.isoformat().replace("+00:00", "Z"),
                "detail": f"Conversion dropped to {today_rate:.2f} (avg {hist_rate:.2f})",
                "suggested_action": "Investigate checkout process or staff availability",
            })

    return {
        "store_id": store_id,
        "window_start": today_start.isoformat().replace("+00:00", "Z"),
        "window_end": today_end.isoformat().replace("+00:00", "Z"),
        "computed_at": now.isoformat().replace("+00:00", "Z"),
        "anomalies": anomalies,
    }
