"""Load Phase 2 events and POS transactions into the analytics database.

Usage from the repository root:
    python -m scripts.load_phase3_data
    python -m scripts.load_phase3_data --pos ../datasets/Brigade_Bangalore_10_April_26\\ (1)bc6219c.csv
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import text

from app.models import Base, Event, EventIn, PosTransaction, get_engine, get_session_factory
from app.phase3 import default_phase2_events_path, default_phase3_pos_path
from pipeline.detect import load_aggregated_pos_for_db


def _parse_timestamp(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


async def _load_events(session, path: Path) -> int:
    inserted = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            event = EventIn.model_validate(json.loads(line))
            exists = await session.execute(
                text("SELECT 1 FROM events WHERE event_id = :event_id"),
                {"event_id": event.event_id},
            )
            if exists.scalar() is not None:
                continue
            session.add(
                Event(
                    event_id=event.event_id,
                    store_id=event.store_id,
                    camera_id=event.camera_id,
                    visitor_id=event.visitor_id,
                    event_type=event.event_type.value,
                    timestamp=event.timestamp,
                    zone_id=event.zone_id,
                    dwell_ms=event.dwell_ms,
                    is_staff=event.is_staff,
                    confidence=event.confidence,
                    metadata_=event.metadata.model_dump() if event.metadata else None,
                )
            )
            inserted += 1
            if line_number % 100 == 0:
                await session.flush()
    return inserted


async def _load_pos(session, path: Path) -> int:
    inserted = 0
    for row in load_aggregated_pos_for_db(path):
        transaction_id = row["transaction_id"]
        exists = await session.execute(
            text("SELECT 1 FROM pos_transactions WHERE transaction_id = :transaction_id"),
            {"transaction_id": transaction_id},
        )
        if exists.scalar() is not None:
            continue
        session.add(
            PosTransaction(
                transaction_id=transaction_id,
                store_id=row["store_id"],
                timestamp=row["timestamp"],
                basket_value=row["basket_value"],
            )
        )
        inserted += 1
    return inserted


async def _run(events_path: Path, pos_path: Path) -> None:
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = get_session_factory(engine)
    async with session_factory() as session:
        events_inserted = await _load_events(session, events_path)
        pos_inserted = await _load_pos(session, pos_path)
        await session.commit()

    await engine.dispose()
    print(
        f"loaded {events_inserted} events and {pos_inserted} POS transactions "
        f"(from {pos_path})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Phase 3 analytics data")
    parser.add_argument(
        "--events",
        default=None,
        help="Phase 2 events JSONL (default: PHASE3_EVENTS_PATH/PHASE2_EVENTS_PATH or outputs/events.jsonl)",
    )
    parser.add_argument(
        "--pos",
        default=None,
        help="Brigade raw CSV or derived pos_transactions.csv (default: PHASE3_POS_PATH or datasets Brigade file)",
    )
    args = parser.parse_args()
    events_path = Path(args.events) if args.events else default_phase2_events_path()
    pos_path = Path(args.pos) if args.pos else default_phase3_pos_path()
    asyncio.run(_run(events_path, pos_path))


if __name__ == "__main__":
    main()
