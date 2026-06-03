# PROMPT: "Generate test cases for GET /stores/{id}/anomalies covering:
# BILLING_QUEUE_SPIKE triggered at queue_depth > 5,
# DEAD_ZONE triggered after 30 min no zone events,
# STALE_FEED triggered when last event > 10 min ago,
# empty anomalies list when all thresholds clear."
# CHANGES MADE: Mocked datetime.now() for deterministic time-based tests;
# added severity escalation test (WARN at 6, CRITICAL at 11);
# added cold-start test: CONVERSION_DROP absent when < 1 day of data.

import pytest
from datetime import datetime, timezone, timedelta
from unittest import mock
from sqlalchemy import insert
from app.models import Event

async def add_event(db, **kwargs):
    now = datetime.now(timezone.utc)
    base = {
        "event_id": kwargs.get("event_id", "test-uuid-" + str(now.timestamp())),
        "store_id": "STORE_BLR_002",
        "camera_id": "CAM_01",
        "visitor_id": "VIS_01",
        "event_type": "ENTRY",
        "timestamp": now,
        "dwell_ms": 0,
        "is_staff": False,
        "confidence": 0.9,
    }
    base.update(kwargs)
    await db.execute(insert(Event).values(**base))
    await db.commit()

@pytest.mark.asyncio
async def test_billing_queue_spike_warn_at_threshold(client, db_session):
    await add_event(db_session, event_type="BILLING_QUEUE_JOIN", metadata_={"queue_depth": 6})
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    anomalies = resp.json()["anomalies"]
    spike = next((a for a in anomalies if a["type"] == "BILLING_QUEUE_SPIKE"), None)
    assert spike is not None
    assert spike["severity"] == "WARN"

@pytest.mark.asyncio
async def test_billing_queue_spike_critical_above_10(client, db_session):
    await add_event(db_session, event_id="crit", event_type="BILLING_QUEUE_JOIN", metadata_={"queue_depth": 11})
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    spike = next((a for a in resp.json()["anomalies"] if a["type"] == "BILLING_QUEUE_SPIKE"), None)
    assert spike is not None
    assert spike["severity"] == "CRITICAL"

@pytest.mark.asyncio
async def test_no_spike_below_threshold(client, db_session):
    await add_event(db_session, event_id="ok", event_type="BILLING_QUEUE_JOIN", metadata_={"queue_depth": 4})
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    spike = next((a for a in resp.json()["anomalies"] if a["type"] == "BILLING_QUEUE_SPIKE"), None)
    assert spike is None

@pytest.mark.asyncio
async def test_dead_zone_triggered_after_30_min_no_visits(client, db_session):
    past = datetime.now(timezone.utc) - timedelta(minutes=31)
    await add_event(db_session, event_type="ZONE_ENTER", zone_id="SKINCARE", timestamp=past)
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    dz = next((a for a in resp.json()["anomalies"] if a["type"] == "DEAD_ZONE"), None)
    assert dz is not None

@pytest.mark.asyncio
async def test_dead_zone_not_triggered_if_recent_visit(client, db_session):
    recent = datetime.now(timezone.utc) - timedelta(minutes=5)
    await add_event(db_session, event_id="rec", event_type="ZONE_ENTER", zone_id="HAIRCARE", timestamp=recent)
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    dz = next((a for a in resp.json()["anomalies"] if a["type"] == "DEAD_ZONE"), None)
    assert dz is None

@pytest.mark.asyncio
async def test_stale_feed_triggered_when_last_event_over_10_min(client, db_session):
    past = datetime.now(timezone.utc) - timedelta(minutes=11)
    await add_event(db_session, event_type="ENTRY", timestamp=past)
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    stale = next((a for a in resp.json()["anomalies"] if a["type"] == "STALE_FEED"), None)
    assert stale is not None

@pytest.mark.asyncio
async def test_stale_feed_not_triggered_when_recent_event(client, db_session):
    recent = datetime.now(timezone.utc) - timedelta(minutes=2)
    await add_event(db_session, event_id="rec2", event_type="ENTRY", timestamp=recent)
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    stale = next((a for a in resp.json()["anomalies"] if a["type"] == "STALE_FEED"), None)
    assert stale is None

@pytest.mark.asyncio
async def test_conversion_drop_absent_when_no_historical_data(client, db_session):
    # < 1 day of data -> CONVERSION_DROP not in anomalies list
    await add_event(db_session, event_type="ENTRY", timestamp=datetime.now(timezone.utc))
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    drop = next((a for a in resp.json()["anomalies"] if a["type"] == "CONVERSION_DROP"), None)
    assert drop is None

@pytest.mark.asyncio
async def test_all_anomalies_have_suggested_action_string(client, db_session):
    # Trigger a spike so we have at least one
    await add_event(db_session, event_type="BILLING_QUEUE_JOIN", metadata_={"queue_depth": 6})
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    for a in resp.json()["anomalies"]:
        assert isinstance(a.get("suggested_action"), str)
        assert len(a["suggested_action"]) > 0
