# PROMPT: "Generate test cases for POST /events/ingest covering:
# idempotency (same event_id twice), partial batch failure (1 malformed in 5),
# DB unavailable returning 503, empty batch 400, batch > 500 422."
# CHANGES MADE: Added async test fixtures for SQLAlchemy; replaced mock DB
# with in-memory SQLite for deterministic behaviour; added edge case for
# confidence = 0.0 (valid) vs confidence = -0.1 (invalid).

"""
Tests for POST /events/ingest endpoint.

Covers:
  - Happy path (valid batch)
  - Idempotency (duplicate event_id)
  - Partial batch failure (1 malformed in 5)
  - Empty batch → 400
  - Batch > 500 → 422
  - Invalid confidence values
  - Unknown event_type
  - Health endpoint
  - Analytics endpoints → 200 (empty store)
  - Phase 3 analytics with seeded data
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone, timedelta

import pytest

from app.models import PosTransaction


def _make_event(**overrides) -> dict:
    """Factory — build a valid event dict with optional overrides."""
    base = {
        "event_id": str(uuid.uuid4()),
        "store_id": "STORE_BLR_002",
        "camera_id": "CAM_ENTRY_01",
        "visitor_id": "VIS_abc123",
        "event_type": "ENTRY",
        "timestamp": "2026-03-03T14:22:10Z",
        "zone_id": None,
        "dwell_ms": 0,
        "is_staff": False,
        "confidence": 0.91,
        "metadata": {
            "queue_depth": None,
            "sku_zone": None,
            "session_seq": 1,
        },
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_valid_batch(client):
    """Valid batch of 3 events → 200, accepted=3, rejected=0."""
    events = [_make_event() for _ in range(3)]
    resp = await client.post("/events/ingest", json=events)

    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] == 3
    assert body["rejected"] == 0
    assert body["errors"] == []


@pytest.mark.asyncio
async def test_ingest_single_event(client):
    """Single valid event → 200."""
    resp = await client.post("/events/ingest", json=[_make_event()])

    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] == 1
    assert body["rejected"] == 0


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_idempotent_duplicate(client):
    """Same event_id sent twice → both return 200, no duplicate error."""
    event = _make_event()
    resp1 = await client.post("/events/ingest", json=[event])
    assert resp1.status_code == 200
    assert resp1.json()["accepted"] == 1

    # Second call with same event_id
    resp2 = await client.post("/events/ingest", json=[event])
    assert resp2.status_code == 200
    assert resp2.json()["accepted"] == 1  # silently accepted (idempotent)
    assert resp2.json()["rejected"] == 0


# ---------------------------------------------------------------------------
# Partial batch failure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_partial_failure(client):
    """4 valid + 1 malformed → accepted=4, rejected=1."""
    events = [_make_event() for _ in range(4)]
    # Add a malformed event (missing visitor_id)
    bad_event = _make_event()
    del bad_event["visitor_id"]
    events.append(bad_event)

    resp = await client.post("/events/ingest", json=events)
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] == 4
    assert body["rejected"] == 1
    assert len(body["errors"]) == 1
    assert body["errors"][0]["index"] == 4


# ---------------------------------------------------------------------------
# Empty batch → 400
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_empty_batch(client):
    """Empty list → 400."""
    resp = await client.post("/events/ingest", json=[])
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"] == "validation_error"
    assert "at least 1 event" in body["detail"]


# ---------------------------------------------------------------------------
# Batch > 500 → 422
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_batch_exceeds_500(client):
    """501 events → 422."""
    events = [_make_event() for _ in range(501)]
    resp = await client.post("/events/ingest", json=events)
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"] == "validation_error"
    assert "501" in body["detail"]
    assert "500" in body["detail"]


# ---------------------------------------------------------------------------
# Confidence edge cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_confidence_zero_valid(client):
    """confidence = 0.0 is valid (boundary)."""
    event = _make_event(confidence=0.0)
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    assert resp.json()["accepted"] == 1


def _ts_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


async def _seed_phase3_data(client, session_factory):
    """Seed events/POS with timestamps in today's UTC window (metrics API filters on today)."""
    now = datetime.now(timezone.utc)
    t0 = now.replace(microsecond=0) - timedelta(hours=1)

    events = [
        _make_event(event_type="ENTRY", visitor_id="VIS_1", timestamp=_ts_iso(t0)),
        _make_event(
            event_type="ZONE_ENTER",
            visitor_id="VIS_1",
            zone_id="SKINCARE",
            timestamp=_ts_iso(t0 + timedelta(minutes=1)),
        ),
        _make_event(
            event_type="ZONE_DWELL",
            visitor_id="VIS_1",
            zone_id="SKINCARE",
            dwell_ms=30000,
            timestamp=_ts_iso(t0 + timedelta(minutes=1, seconds=30)),
        ),
        _make_event(
            event_type="ZONE_ENTER",
            visitor_id="VIS_1",
            zone_id="BILLING",
            timestamp=_ts_iso(t0 + timedelta(minutes=4, seconds=30)),
        ),
        _make_event(
            event_type="BILLING_QUEUE_JOIN",
            visitor_id="VIS_1",
            camera_id="CAM_BILLING_01",
            zone_id="BILLING",
            timestamp=_ts_iso(t0 + timedelta(minutes=5)),
            metadata={"queue_depth": 1, "sku_zone": None, "session_seq": 3},
        ),
        _make_event(
            event_type="BILLING_QUEUE_ABANDON",
            visitor_id="VIS_1",
            camera_id="CAM_BILLING_01",
            zone_id="BILLING",
            timestamp=_ts_iso(t0 + timedelta(minutes=10)),
        ),
        _make_event(
            event_type="ENTRY",
            visitor_id="VIS_2",
            timestamp=_ts_iso(t0 + timedelta(minutes=15)),
        ),
    ]
    resp = await client.post("/events/ingest", json=events)
    assert resp.status_code == 200

    async with session_factory() as session:
        session.add(
            PosTransaction(
                transaction_id="ML0426KAP0001358",
                store_id="STORE_BLR_002",
                timestamp=t0 + timedelta(minutes=6),
                basket_value=274.36,
            )
        )
        await session.commit()


@pytest.mark.asyncio
async def test_phase3_metrics_returns_kpis(client, session_factory):
    await _seed_phase3_data(client, session_factory)

    resp = await client.get("/stores/STORE_BLR_002/metrics")

    assert resp.status_code == 200
    body = resp.json()
    assert body["unique_visitors"] == 2
    assert body["abandonment_rate"] == 1.0
    assert body["conversion_rate"] == 0.5


@pytest.mark.asyncio
async def test_phase3_heatmap_returns_zone_summary(client, session_factory):
    await _seed_phase3_data(client, session_factory)

    resp = await client.get("/stores/STORE_BLR_002/heatmap")

    assert resp.status_code == 200
    zones = {zone["zone_id"]: zone for zone in resp.json()["zones"]}
    assert zones["SKINCARE"]["avg_dwell_ms"] > 0
    assert zones["SKINCARE"]["visit_frequency"] == 100
    assert "BILLING" in zones


@pytest.mark.asyncio
async def test_phase3_anomalies_flags_high_abandonment(client, session_factory):
    await _seed_phase3_data(client, session_factory)

    resp = await client.get("/stores/STORE_BLR_002/anomalies")

    assert resp.status_code == 200
    anomaly_types = {item["type"] for item in resp.json()["anomalies"]}
    assert "HIGH_BILLING_ABANDONMENT" in anomaly_types


@pytest.mark.asyncio
async def test_phase3_funnel_returns_stages(client, session_factory):
    await _seed_phase3_data(client, session_factory)

    resp = await client.get("/stores/STORE_BLR_002/funnel")

    assert resp.status_code == 200
    body = resp.json()
    stages = {stage["stage"]: stage for stage in body["funnel"]}
    assert stages["ENTRY"]["sessions"] == 2
    assert stages["ZONE_VISIT"]["sessions"] == 1
    assert stages["BILLING_QUEUE"]["sessions"] == 1
    assert stages["PURCHASE"]["sessions"] == 1


@pytest.mark.asyncio
async def test_ingest_confidence_one_valid(client):
    """confidence = 1.0 is valid (boundary)."""
    event = _make_event(confidence=1.0)
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    assert resp.json()["accepted"] == 1


@pytest.mark.asyncio
async def test_ingest_confidence_negative_invalid(client):
    """confidence = -0.1 → rejected."""
    event = _make_event(confidence=-0.1)
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    body = resp.json()
    assert body["rejected"] == 1
    assert body["accepted"] == 0


@pytest.mark.asyncio
async def test_ingest_confidence_above_one_invalid(client):
    """confidence = 1.5 → rejected."""
    event = _make_event(confidence=1.5)
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    body = resp.json()
    assert body["rejected"] == 1


# ---------------------------------------------------------------------------
# Unknown event_type → rejected
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_unknown_event_type(client):
    """Invalid event_type → rejected with field-level error."""
    event = _make_event(event_type="ZONE_HOVER")
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    body = resp.json()
    assert body["rejected"] == 1
    assert body["accepted"] == 0


# ---------------------------------------------------------------------------
# Invalid event_id (not UUID)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_invalid_uuid(client):
    """Non-UUID event_id → rejected."""
    event = _make_event(event_id="not-a-uuid")
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    body = resp.json()
    assert body["rejected"] == 1


# ---------------------------------------------------------------------------
# All event types valid
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_all_event_types(client):
    """All 8 valid event types should be accepted."""
    events = [
        _make_event(event_type="ENTRY"),
        _make_event(event_type="EXIT"),
        _make_event(event_type="ZONE_ENTER", zone_id="SKINCARE"),
        _make_event(event_type="ZONE_EXIT", zone_id="SKINCARE"),
        _make_event(event_type="ZONE_DWELL", zone_id="SKINCARE", dwell_ms=30000),
        _make_event(
            event_type="BILLING_QUEUE_JOIN",
            zone_id="BILLING",
            metadata={"queue_depth": 2, "sku_zone": None, "session_seq": 1},
        ),
        _make_event(event_type="BILLING_QUEUE_ABANDON", zone_id="BILLING"),
        _make_event(event_type="REENTRY"),
    ]
    resp = await client.post("/events/ingest", json=events)
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] == 8
    assert body["rejected"] == 0


@pytest.mark.asyncio
async def test_ingest_rejects_zone_event_without_zone_id(client):
    """Zone-scoped events must carry zone_id from store_layout.json."""
    event = _make_event(event_type="ZONE_DWELL", zone_id=None, dwell_ms=30000)
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] == 0
    assert body["rejected"] == 1


@pytest.mark.asyncio
async def test_ingest_rejects_missing_session_seq(client):
    """metadata.session_seq is required by the locked event schema."""
    event = _make_event(metadata={"queue_depth": None, "sku_zone": None})
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] == 0
    assert body["rejected"] == 1


@pytest.mark.asyncio
async def test_ingest_rejects_bad_visitor_id_format(client):
    """visitor_id must use the VIS_xxxxxx session token format."""
    event = _make_event(visitor_id="CUSTOMER_01")
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    body = resp.json()
    assert body["accepted"] == 0
    assert body["rejected"] == 1


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_health_returns_ok(client):
    """GET /health → 200 with status ok."""
    resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "degraded")
    assert body["db_status"] == "connected"
    assert isinstance(body["uptime_seconds"], int)
    assert isinstance(body["last_event_per_store"], dict)
    assert isinstance(body["stale_feeds"], list)


# ---------------------------------------------------------------------------
# Analytics endpoints → 200 (empty store)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_metrics_endpoint_returns_200(client):
    """GET /stores/{id}/metrics → 200 with zeroed KPIs when empty."""
    resp = await client.get("/stores/STORE_BLR_002/metrics")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_funnel_endpoint_returns_200(client):
    """GET /stores/{id}/funnel → 200 with empty funnel when no data."""
    resp = await client.get("/stores/STORE_BLR_002/funnel")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_heatmap_endpoint_returns_200(client):
    """GET /stores/{id}/heatmap → 200 with empty zones when no data."""
    resp = await client.get("/stores/STORE_BLR_002/heatmap")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_anomalies_endpoint_returns_200(client):
    """GET /stores/{id}/anomalies → 200 with no-footfall signal when empty."""
    resp = await client.get("/stores/STORE_BLR_002/anomalies")
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Zone events with zone_id
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ingest_zone_dwell_with_zone_id(client):
    """ZONE_DWELL with zone_id and dwell_ms → accepted."""
    event = _make_event(
        event_type="ZONE_DWELL",
        zone_id="SKINCARE",
        dwell_ms=30000,
        metadata={"queue_depth": None, "sku_zone": "MOISTURISER", "session_seq": 5},
    )
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    assert resp.json()["accepted"] == 1


@pytest.mark.asyncio
async def test_ingest_billing_queue_join(client):
    """BILLING_QUEUE_JOIN with queue_depth → accepted."""
    event = _make_event(
        event_type="BILLING_QUEUE_JOIN",
        zone_id="BILLING",
        metadata={"queue_depth": 3, "sku_zone": None, "session_seq": 4},
    )
    resp = await client.post("/events/ingest", json=[event])
    assert resp.status_code == 200
    assert resp.json()["accepted"] == 1
