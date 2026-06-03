# PROMPT: "Generate test cases for GET /stores/{id}/metrics covering:
# zero purchases returns conversion_rate=0.0 not null,
# all-staff clip returns unique_visitors=0,
# re-entry visitor counted once in unique_visitors,
# abandonment_rate = abandoned / joined (not divided by total visitors)."
# CHANGES MADE: Used factory fixtures for event and POS data;
# added parametrised test for conversion_rate at 0, 0.5, 1.0;
# separated is_staff=true path into its own test class.

import pytest
from datetime import datetime, timezone, timedelta
from sqlalchemy import insert
from app.models import Event, PosTransaction

# Helper to add events directly to DB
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

async def add_pos(db, **kwargs):
    now = datetime.now(timezone.utc)
    base = {
        "transaction_id": kwargs.get("transaction_id", "TXN-" + str(now.timestamp())),
        "store_id": "STORE_BLR_002",
        "timestamp": now,
        "basket_value": 100.0,
    }
    base.update(kwargs)
    await db.execute(insert(PosTransaction).values(**base))
    await db.commit()


@pytest.mark.asyncio
async def test_zero_purchases_returns_conversion_rate_zero_not_null(client, db_session):
    await add_event(db_session, event_type="ENTRY")
    # No POS transaction
    resp = await client.get("/stores/STORE_BLR_002/metrics")
    data = resp.json()
    assert data["unique_visitors"] == 1
    assert data["conversion_rate"] == 0.0

@pytest.mark.asyncio
async def test_re_entry_visitor_counted_once(client, db_session):
    now = datetime.now(timezone.utc)
    await add_event(db_session, event_id="1", event_type="ENTRY", visitor_id="VIS_01", timestamp=now - timedelta(minutes=10))
    await add_event(db_session, event_id="2", event_type="EXIT", visitor_id="VIS_01", timestamp=now - timedelta(minutes=9))
    await add_event(db_session, event_id="3", event_type="REENTRY", visitor_id="VIS_01", timestamp=now - timedelta(minutes=5))
    
    resp = await client.get("/stores/STORE_BLR_002/metrics")
    assert resp.json()["unique_visitors"] == 1

@pytest.mark.asyncio
async def test_abandonment_rate(client, db_session):
    await add_event(db_session, event_id="1", event_type="BILLING_QUEUE_JOIN")
    await add_event(db_session, event_id="2", event_type="BILLING_QUEUE_JOIN")
    await add_event(db_session, event_id="3", event_type="BILLING_QUEUE_ABANDON")
    
    resp = await client.get("/stores/STORE_BLR_002/metrics")
    assert resp.json()["abandonment_rate"] == 0.5


class TestStaffExclusion:
    @pytest.mark.asyncio
    async def test_all_staff_clip_returns_unique_visitors_zero(self, client, db_session):
        await add_event(db_session, event_type="ENTRY", is_staff=True)
        resp = await client.get("/stores/STORE_BLR_002/metrics")
        assert resp.json()["unique_visitors"] == 0


@pytest.mark.parametrize("entries, purchases, expected_rate", [
    (1, 0, 0.0),
    (2, 1, 0.5),
    (1, 1, 1.0)
])
@pytest.mark.asyncio
async def test_conversion_rate_parametrised(client, db_session, entries, purchases, expected_rate):
    now = datetime.now(timezone.utc)
    # Add entries
    for i in range(entries):
        vid = f"VIS_{i}"
        await add_event(db_session, event_id=f"e_{i}", event_type="ENTRY", visitor_id=vid, timestamp=now)
        if i < purchases:
            # Add billing dwell and pos transaction for conversion
            await add_event(db_session, event_id=f"zb_{i}", event_type="ZONE_DWELL", zone_id="BILLING", visitor_id=vid, timestamp=now + timedelta(minutes=1))
            await add_pos(db_session, transaction_id=f"txn_{i}", timestamp=now + timedelta(minutes=2))
            
    resp = await client.get("/stores/STORE_BLR_002/metrics")
    data = resp.json()
    assert data["unique_visitors"] == entries
    assert data["conversion_rate"] == expected_rate
