"""Phase 3 helpers for demo data paths and analytics windows."""

from __future__ import annotations

import os
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db_utils import parse_timestamp, today_window
from app.models import Event, PosTransaction


BRIGADE_POS_FILENAME = "Brigade_Bangalore_10_April_26 (1)bc6219c.csv"
PHASE2_EVENTS_FILENAME = "events.jsonl"
DEFAULT_POS_ATTRIBUTION_WINDOW_SECONDS = 300

_POS_CANDIDATES = (
    Path("datasets") / BRIGADE_POS_FILENAME,
    Path("..") / "datasets" / BRIGADE_POS_FILENAME,
    Path("datasets") / "banglore_brigade_10_april_2026.csv",
    Path("..") / "datasets" / "banglore_brigade_10_april_2026.csv",
    Path("data") / "pos_transactions.csv",
)


def default_phase3_pos_path() -> Path:
    """Prefer the Brigade Bangalore raw POS export, falling back to bundled sample data."""
    env_path = os.environ.get("PHASE3_POS_PATH")
    if env_path:
        return Path(env_path)

    for candidate in _POS_CANDIDATES:
        if candidate.exists():
            return candidate

    return Path("data") / "pos_transactions.csv"


def default_phase2_events_path() -> Path:
    """Return the Phase 2 event stream used as Phase 3 analytics input."""
    env_path = os.environ.get("PHASE3_EVENTS_PATH") or os.environ.get("PHASE2_EVENTS_PATH")
    if env_path:
        return Path(env_path)

    candidates = (
        Path("outputs") / PHASE2_EVENTS_FILENAME,
        Path("..") / "outputs" / PHASE2_EVENTS_FILENAME,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return Path("outputs") / PHASE2_EVENTS_FILENAME


def _date_window(day: date) -> tuple[datetime, datetime]:
    start = datetime.combine(day, time.min, tzinfo=timezone.utc)
    return start, start + timedelta(days=1)


def _configured_window() -> tuple[datetime, datetime] | None:
    raw_date = os.environ.get("PHASE3_ANALYTICS_DATE") or os.environ.get("ANALYTICS_DATE")
    if not raw_date:
        return None
    return _date_window(date.fromisoformat(raw_date))


def pos_attribution_window_seconds() -> int:
    raw_window = os.environ.get("POS_ATTRIBUTION_WINDOW_SECONDS", "")
    if not raw_window:
        return DEFAULT_POS_ATTRIBUTION_WINDOW_SECONDS
    return max(0, int(raw_window))


async def attributed_purchase_visitors(
    db: AsyncSession,
    store_id: str,
    start: datetime,
    end: datetime,
) -> set[str]:
    """
    Return visitors whose billing-zone presence can be matched to a POS sale.

    The challenge defines conversion as billing-zone presence in the 5-minute
    window before a POS transaction. Demo runs can override this with
    POS_ATTRIBUTION_WINDOW_SECONDS when source timestamps are offset.
    """
    res_billing_events = await db.execute(
        select(Event.visitor_id, Event.timestamp).where(
            Event.store_id == store_id,
            Event.event_type.in_(["ZONE_ENTER", "ZONE_DWELL"]),
            Event.zone_id == "BILLING",
            Event.is_staff.is_(False),
            Event.timestamp >= start,
            Event.timestamp < end,
        )
    )
    billing_events = res_billing_events.all()

    res_pos = await db.execute(
        select(PosTransaction.timestamp).where(
            PosTransaction.store_id == store_id,
            PosTransaction.timestamp >= start,
            PosTransaction.timestamp < end,
        )
    )
    pos_txns = [parse_timestamp(r[0]) for r in res_pos.all()]

    converted_visitors: set[str] = set()
    window_seconds = pos_attribution_window_seconds()
    for visitor_id, event_ts in billing_events:
        event_ts = parse_timestamp(event_ts)
        if event_ts is None:
            continue
        for pos_ts in pos_txns:
            if pos_ts is None:
                continue
            diff = (pos_ts - event_ts).total_seconds()
            if 0 <= diff <= window_seconds:
                converted_visitors.add(visitor_id)
                break

    return converted_visitors


async def analytics_day_window(
    db: AsyncSession,
    store_id: str,
) -> tuple[datetime, datetime]:
    """
    Return the day to use for Phase 3 analytics.

    Demo data is dated 2026-04-10, so defaulting to the wall-clock date makes
    local demos look empty after that day. In the default latest-data mode, the
    endpoints anchor "today" metrics to the newest loaded event/POS date.
    """
    configured = _configured_window()
    if configured is not None:
        return configured

    mode = os.environ.get("ANALYTICS_WINDOW_MODE", "latest_data").lower()
    if mode in {"today", "current_day", "wall_clock"}:
        return today_window()

    event_result = await db.execute(
        select(func.max(Event.timestamp)).where(Event.store_id == store_id)
    )
    pos_result = await db.execute(
        select(func.max(PosTransaction.timestamp)).where(PosTransaction.store_id == store_id)
    )

    latest = None
    for candidate in (parse_timestamp(event_result.scalar()), parse_timestamp(pos_result.scalar())):
        if candidate is not None and (latest is None or candidate > latest):
            latest = candidate

    if latest is None:
        return today_window()

    return _date_window(latest.astimezone(timezone.utc).date())


async def freshness_reference_time(db: AsyncSession, store_id: str) -> datetime:
    """
    Return the clock to use for live-feed freshness checks.

    Live deployments should use wall-clock time. The bundled demo data is
    historical, though, so latest-data mode treats the newest loaded event as
    "now" when its date differs from the wall clock.
    """
    now = datetime.now(timezone.utc)
    mode = os.environ.get("ANALYTICS_WINDOW_MODE", "latest_data").lower()
    if mode in {"today", "current_day", "wall_clock"} or _configured_window() is not None:
        return now

    event_result = await db.execute(
        select(func.max(Event.timestamp)).where(Event.store_id == store_id)
    )
    latest = parse_timestamp(event_result.scalar())
    if latest is None:
        return now

    latest = latest.astimezone(timezone.utc)
    if latest.date() == now.date():
        return now
    return latest
