# PROMPT: "Generate Phase 3 tests proving the API uses the latest loaded
# Phase 2 event/POS data day instead of wall-clock today, and verify default
# dataset paths point to the bundled Brigade Bangalore export."
# CHANGES MADE: Seeded synthetic event and POS rows directly for deterministic
# metric assertions; kept path tests independent of Docker and real datasets.

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import insert

from app.models import Event, PosTransaction
from app.phase3 import default_phase2_events_path, default_phase3_pos_path


@pytest.mark.asyncio
async def test_phase3_metrics_uses_latest_phase2_day(client, db_session):
    event_ts = datetime(2026, 4, 10, 12, 0, tzinfo=timezone.utc)
    pos_ts = datetime(2026, 4, 10, 12, 3, tzinfo=timezone.utc)

    await db_session.execute(
        insert(Event).values(
            event_id="phase3-entry",
            store_id="STORE_BLR_002",
            camera_id="CAM_01",
            visitor_id="VIS_PHASE3",
            event_type="ENTRY",
            timestamp=event_ts,
            dwell_ms=0,
            is_staff=False,
            confidence=0.9,
        )
    )
    await db_session.execute(
        insert(Event).values(
            event_id="phase3-billing",
            store_id="STORE_BLR_002",
            camera_id="CAM_05",
            visitor_id="VIS_PHASE3",
            event_type="ZONE_ENTER",
            timestamp=event_ts,
            zone_id="BILLING",
            dwell_ms=0,
            is_staff=False,
            confidence=0.9,
        )
    )
    await db_session.execute(
        insert(PosTransaction).values(
            transaction_id="ML0426KAP_PHASE3",
            store_id="STORE_BLR_002",
            timestamp=pos_ts,
            basket_value=274.36,
        )
    )
    await db_session.commit()

    resp = await client.get("/stores/STORE_BLR_002/metrics")

    assert resp.status_code == 200
    body = resp.json()
    assert body["window_start"] == "2026-04-10T00:00:00Z"
    assert body["unique_visitors"] == 1
    assert body["conversion_rate"] == 1.0


def test_phase3_defaults_use_phase2_output_and_brigade_dataset():
    assert default_phase2_events_path().as_posix().endswith("outputs/events.jsonl")
    assert default_phase3_pos_path().name == "Brigade_Bangalore_10_April_26 (1)bc6219c.csv"
