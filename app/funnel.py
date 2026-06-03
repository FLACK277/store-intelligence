"""
Phase 3 — Funnel API Endpoint.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select, func, distinct
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Event
from app.phase3 import analytics_day_window, attributed_purchase_visitors

router = APIRouter()


async def _get_db(request: Request) -> AsyncSession:
    async with request.app.state.session_factory() as session:
        yield session


@router.get("/stores/{store_id}/funnel")
async def get_funnel(store_id: str, db: AsyncSession = Depends(_get_db)):
    """
    GET /stores/{id}/funnel
    """
    now = datetime.now(timezone.utc)
    today_start, today_end = await analytics_day_window(db, store_id)

    # 1. ENTRY
    res_entry = await db.execute(
        select(func.count(distinct(Event.visitor_id))).where(
            Event.store_id == store_id,
            Event.event_type == "ENTRY",
            Event.is_staff.is_(False),
            Event.timestamp >= today_start,
            Event.timestamp < today_end
        )
    )
    entries = res_entry.scalar() or 0

    # 2. ZONE_VISIT (non-billing)
    res_zone = await db.execute(
        select(func.count(distinct(Event.visitor_id))).where(
            Event.store_id == store_id,
            Event.event_type == "ZONE_ENTER",
            Event.zone_id != "BILLING",
            Event.is_staff.is_(False),
            Event.timestamp >= today_start,
            Event.timestamp < today_end
        )
    )
    zone_visits = res_zone.scalar() or 0

    # 3. BILLING_QUEUE
    res_billing = await db.execute(
        select(func.count(distinct(Event.visitor_id))).where(
            Event.store_id == store_id,
            Event.event_type == "BILLING_QUEUE_JOIN",
            Event.is_staff.is_(False),
            Event.timestamp >= today_start,
            Event.timestamp < today_end
        )
    )
    billing_queue = res_billing.scalar() or 0

    # 4. PURCHASE
    purchases = len(await attributed_purchase_visitors(db, store_id, today_start, today_end))

    def get_dropoff(prev, curr):
        if prev == 0:
            return 0.0
        return max(0.0, round(((prev - curr) / prev) * 100, 1))

    funnel = [
        {
            "stage": "ENTRY",
            "sessions": entries,
            "dropoff_pct": 0.0
        },
        {
            "stage": "ZONE_VISIT",
            "sessions": zone_visits,
            "dropoff_pct": get_dropoff(entries, zone_visits)
        },
        {
            "stage": "BILLING_QUEUE",
            "sessions": billing_queue,
            "dropoff_pct": get_dropoff(zone_visits, billing_queue)
        },
        {
            "stage": "PURCHASE",
            "sessions": purchases,
            "dropoff_pct": get_dropoff(billing_queue, purchases)
        }
    ]

    return {
        "store_id": store_id,
        "window": "today",
        "window_start": today_start.isoformat().replace("+00:00", "Z"),
        "window_end": today_end.isoformat().replace("+00:00", "Z"),
        "computed_at": now.isoformat().replace("+00:00", "Z"),
        "funnel": funnel
    }
