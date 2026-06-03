"""
Phase 3 — Metrics and Heatmap API Endpoints.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select, func, distinct, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Event
from app.phase3 import analytics_day_window, attributed_purchase_visitors

router = APIRouter()


async def _get_db(request: Request) -> AsyncSession:
    async with request.app.state.session_factory() as session:
        yield session


@router.get("/stores/{store_id}/metrics")
async def get_metrics(store_id: str, db: AsyncSession = Depends(_get_db)):
    """
    GET /stores/{id}/metrics
    """
    now = datetime.now(timezone.utc)
    today_start, today_end = await analytics_day_window(db, store_id)

    # 1. Unique visitors today
    res_visitors = await db.execute(
        select(func.count(distinct(Event.visitor_id))).where(
            Event.store_id == store_id,
            Event.event_type.in_(["ENTRY", "REENTRY"]),
            Event.is_staff.is_(False),
            Event.timestamp >= today_start,
            Event.timestamp < today_end
        )
    )
    unique_visitors = res_visitors.scalar() or 0

    # 2. Conversion rate
    converted_visitors = await attributed_purchase_visitors(db, store_id, today_start, today_end)
    converted_sessions = min(len(converted_visitors), unique_visitors)
    conversion_rate = 0.0
    if unique_visitors > 0:
        conversion_rate = round(converted_sessions / unique_visitors, 2)

    # 3. Average dwell per zone
    res_dwell = await db.execute(
        select(Event.zone_id, func.avg(Event.dwell_ms)).where(
            Event.store_id == store_id,
            Event.event_type.in_(["ZONE_DWELL", "ZONE_EXIT"]),
            Event.is_staff.is_(False),
            Event.timestamp >= today_start,
            Event.timestamp < today_end,
            Event.zone_id.is_not(None)
        ).group_by(Event.zone_id)
    )
    avg_dwell_per_zone = {row[0]: int(row[1]) for row in res_dwell}

    # 4. Queue depth current
    res_queue = await db.execute(
        select(Event.metadata_).where(
            Event.store_id == store_id,
            Event.event_type == "BILLING_QUEUE_JOIN"
        ).order_by(desc(Event.timestamp)).limit(1)
    )
    queue_row = res_queue.first()
    queue_depth_current = 0
    if queue_row and queue_row[0]:
        qd = queue_row[0].get("queue_depth")
        if qd:
            queue_depth_current = int(qd)

    # 5. Abandonment rate
    res_joins = await db.execute(
        select(func.count(Event.event_id)).where(
            Event.store_id == store_id,
            Event.event_type == "BILLING_QUEUE_JOIN",
            Event.timestamp >= today_start,
            Event.timestamp < today_end
        )
    )
    joins = res_joins.scalar() or 0

    res_abandons = await db.execute(
        select(func.count(Event.event_id)).where(
            Event.store_id == store_id,
            Event.event_type == "BILLING_QUEUE_ABANDON",
            Event.timestamp >= today_start,
            Event.timestamp < today_end
        )
    )
    abandons = res_abandons.scalar() or 0

    abandonment_rate = 0.0
    if joins > 0:
        abandonment_rate = round(abandons / joins, 2)

    return {
        "store_id": store_id,
        "window": "today",
        "window_start": today_start.isoformat().replace("+00:00", "Z"),
        "window_end": today_end.isoformat().replace("+00:00", "Z"),
        "computed_at": now.isoformat().replace("+00:00", "Z"),
        "unique_visitors": unique_visitors,
        "conversion_rate": conversion_rate,
        "avg_dwell_per_zone": avg_dwell_per_zone,
        "queue_depth_current": queue_depth_current,
        "abandonment_rate": abandonment_rate
    }


@router.get("/stores/{store_id}/heatmap")
async def get_heatmap(store_id: str, db: AsyncSession = Depends(_get_db)):
    """
    GET /stores/{id}/heatmap
    """
    now = datetime.now(timezone.utc)
    today_start, today_end = await analytics_day_window(db, store_id)

    res_sessions = await db.execute(
        select(func.count(distinct(Event.visitor_id))).where(
            Event.store_id == store_id,
            Event.event_type.in_(["ENTRY", "REENTRY"]),
            Event.is_staff.is_(False),
            Event.timestamp >= today_start,
            Event.timestamp < today_end
        )
    )
    sessions = res_sessions.scalar() or 0
    data_confidence = "LOW" if sessions < 20 else "HIGH"

    res_zones = await db.execute(
        select(Event.zone_id, func.count(distinct(Event.visitor_id)), func.avg(Event.dwell_ms)).where(
            Event.store_id == store_id,
            Event.event_type.in_(["ZONE_ENTER", "ZONE_DWELL", "ZONE_EXIT"]),
            Event.is_staff.is_(False),
            Event.timestamp >= today_start,
            Event.timestamp < today_end,
            Event.zone_id.is_not(None)
        ).group_by(Event.zone_id)
    )
    
    zone_data = []
    max_visits = 0
    for row in res_zones:
        zone_id, visits, avg_dwell = row
        max_visits = max(max_visits, visits)
        zone_data.append({
            "zone_id": zone_id,
            "visits": visits,
            "avg_dwell_ms": int(avg_dwell or 0)
        })
    
    zones = []
    for z in zone_data:
        visit_frequency = int(round((z["visits"] / max_visits) * 100)) if max_visits > 0 else 0
        zones.append({
            "zone_id": z["zone_id"],
            "visit_frequency": visit_frequency,
            "avg_dwell_ms": z["avg_dwell_ms"]
        })

    return {
        "store_id": store_id,
        "window": "today",
        "window_start": today_start.isoformat().replace("+00:00", "Z"),
        "window_end": today_end.isoformat().replace("+00:00", "Z"),
        "computed_at": now.isoformat().replace("+00:00", "Z"),
        "data_confidence": data_confidence,
        "zones": zones
    }
