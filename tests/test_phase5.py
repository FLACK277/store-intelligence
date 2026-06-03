# PROMPT: "Add Phase 5 coverage tests for direct endpoint logic, event sinks,
# coverage-only integration boundaries, and final acceptance helpers."
# CHANGES MADE: Exercised metrics, heatmap, funnel, anomaly, sink, timestamp,
# and path-selection branches without requiring Docker, YOLO weights, or video.

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import insert, select

from app.anomalies import get_anomalies
from app.db_utils import parse_timestamp, today_window
from app.funnel import get_funnel
from app.health import health_check
from app.metrics import get_heatmap, get_metrics
from app.models import Event, PosTransaction
from app.phase3 import (
    analytics_day_window,
    default_phase2_events_path,
    default_phase3_pos_path,
    pos_attribution_window_seconds,
)
from pipeline.detect import iter_clips, load_clip_start_times, parse_timestamp as parse_pipeline_timestamp
from pipeline.emit import ApiEventSink, JsonlEventSink, build_event, make_sink, utc_iso


def _event_values(**overrides):
    base = {
        "event_id": overrides.get("event_id", f"evt-{datetime.now(timezone.utc).timestamp()}"),
        "store_id": "STORE_BLR_002",
        "camera_id": "CAM_01",
        "visitor_id": "VIS_01",
        "event_type": "ENTRY",
        "timestamp": datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc),
        "zone_id": None,
        "dwell_ms": 0,
        "is_staff": False,
        "confidence": 0.9,
        "metadata_": None,
    }
    base.update(overrides)
    return base


async def _insert_event(session, **overrides):
    await session.execute(insert(Event).values(**_event_values(**overrides)))


async def _insert_pos(session, **overrides):
    base = {
        "transaction_id": overrides.get("transaction_id", "TXN_01"),
        "store_id": "STORE_BLR_002",
        "timestamp": datetime(2026, 4, 10, 10, 5, tzinfo=timezone.utc),
        "basket_value": 100.0,
    }
    base.update(overrides)
    await session.execute(insert(PosTransaction).values(**base))


@pytest.mark.asyncio
async def test_direct_metrics_heatmap_and_funnel_cover_full_paths(db_session):
    base = datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc)
    for idx in range(20):
        visitor_id = f"VIS_{idx:02d}"
        await _insert_event(
            db_session,
            event_id=f"entry-{idx}",
            visitor_id=visitor_id,
            event_type="ENTRY",
            timestamp=base + timedelta(seconds=idx),
        )
        await _insert_event(
            db_session,
            event_id=f"zone-{idx}",
            visitor_id=visitor_id,
            event_type="ZONE_ENTER",
            zone_id="SKINCARE" if idx < 15 else "HAIRCARE",
            timestamp=base + timedelta(minutes=1, seconds=idx),
        )
    await _insert_event(
        db_session,
        event_id="dwell-skin",
        visitor_id="VIS_00",
        event_type="ZONE_DWELL",
        zone_id="SKINCARE",
        dwell_ms=30000,
        timestamp=base + timedelta(minutes=2),
    )
    await _insert_event(
        db_session,
        event_id="exit-hair",
        visitor_id="VIS_16",
        event_type="ZONE_EXIT",
        zone_id="HAIRCARE",
        dwell_ms=60000,
        timestamp=base + timedelta(minutes=3),
    )
    await _insert_event(
        db_session,
        event_id="billing-zone",
        visitor_id="VIS_00",
        event_type="ZONE_ENTER",
        zone_id="BILLING",
        timestamp=base + timedelta(minutes=4),
    )
    await _insert_event(
        db_session,
        event_id="queue-join",
        visitor_id="VIS_00",
        event_type="BILLING_QUEUE_JOIN",
        zone_id="BILLING",
        timestamp=base + timedelta(minutes=4, seconds=30),
        metadata_={"queue_depth": 3},
    )
    await _insert_event(
        db_session,
        event_id="queue-abandon",
        visitor_id="VIS_00",
        event_type="BILLING_QUEUE_ABANDON",
        zone_id="BILLING",
        timestamp=base + timedelta(minutes=6),
    )
    await _insert_pos(db_session, timestamp=base + timedelta(minutes=5))
    await db_session.commit()

    metrics = await get_metrics("STORE_BLR_002", db_session)
    heatmap = await get_heatmap("STORE_BLR_002", db_session)
    funnel = await get_funnel("STORE_BLR_002", db_session)

    assert metrics["unique_visitors"] == 20
    assert metrics["conversion_rate"] == 0.05
    assert metrics["queue_depth_current"] == 3
    assert metrics["abandonment_rate"] == 1.0
    assert metrics["avg_dwell_per_zone"]["SKINCARE"] == 30000
    assert heatmap["data_confidence"] == "HIGH"
    assert max(zone["visit_frequency"] for zone in heatmap["zones"]) == 100
    assert {stage["stage"] for stage in funnel["funnel"]} == {
        "ENTRY",
        "ZONE_VISIT",
        "BILLING_QUEUE",
        "PURCHASE",
    }
    assert all(stage["dropoff_pct"] >= 0 for stage in funnel["funnel"])


@pytest.mark.asyncio
async def test_direct_anomalies_conversion_drop_and_no_data_paths(db_session):
    today = datetime.now(timezone.utc).replace(hour=10, minute=0, second=0, microsecond=0)
    hist = today - timedelta(days=2)
    await _insert_event(db_session, event_id="today-entry", visitor_id="VIS_T", timestamp=today)
    await _insert_event(
        db_session,
        event_id="hist-entry",
        visitor_id="VIS_H",
        timestamp=hist,
    )
    await _insert_event(
        db_session,
        event_id="hist-billing",
        visitor_id="VIS_H",
        event_type="ZONE_ENTER",
        zone_id="BILLING",
        timestamp=hist + timedelta(minutes=1),
    )
    await _insert_pos(
        db_session,
        transaction_id="TXN_HIST",
        timestamp=hist + timedelta(minutes=2),
    )
    await db_session.commit()

    body = await get_anomalies("STORE_BLR_002", db_session)
    assert "CONVERSION_DROP" in {item["type"] for item in body["anomalies"]}

    empty = await get_anomalies("STORE_EMPTY", db_session)
    assert empty["anomalies"] == []


@pytest.mark.asyncio
async def test_health_reports_db_down_and_swallow_last_event_query_errors():
    class BrokenFactory:
        def __call__(self):
            raise RuntimeError("db unavailable")

    request = type(
        "Request",
        (),
        {"app": type("App", (), {"state": type("State", (), {"start_time": 1, "session_factory": BrokenFactory()})()})()},
    )()

    body = await health_check(request)
    assert body.status == "down"
    assert body.db_status == "unreachable"


@pytest.mark.asyncio
async def test_health_reports_stale_feeds(session_factory, db_session):
    await _insert_event(
        db_session,
        event_id="old-health-event",
        timestamp=datetime.now(timezone.utc) - timedelta(minutes=11),
    )
    await db_session.commit()

    request = type(
        "Request",
        (),
        {"app": type("App", (), {"state": type("State", (), {"start_time": 1, "session_factory": session_factory})()})()},
    )()

    body = await health_check(request)

    assert body.status == "degraded"
    assert body.db_status == "connected"
    assert body.last_event_per_store["STORE_BLR_002"].endswith("Z")
    assert body.stale_feeds == ["STORE_BLR_002"]


def test_timestamp_and_phase3_path_helpers(monkeypatch, tmp_path):
    assert parse_timestamp(None) is None
    assert parse_timestamp("2026-04-10T10:00:00Z").tzinfo is not None
    assert parse_timestamp(datetime(2026, 4, 10, 10, 0)).tzinfo is not None
    assert today_window()[0] < today_window()[1]
    assert parse_pipeline_timestamp("2026-04-10T10:00:00Z").tzinfo is not None

    pos_path = tmp_path / "pos.csv"
    events_path = tmp_path / "events.jsonl"
    monkeypatch.setenv("PHASE3_POS_PATH", str(pos_path))
    monkeypatch.setenv("PHASE3_EVENTS_PATH", str(events_path))
    assert default_phase3_pos_path() == pos_path
    assert default_phase2_events_path() == events_path
    monkeypatch.delenv("POS_ATTRIBUTION_WINDOW_SECONDS", raising=False)
    assert pos_attribution_window_seconds() == 300
    monkeypatch.setenv("POS_ATTRIBUTION_WINDOW_SECONDS", "900")
    assert pos_attribution_window_seconds() == 900


@pytest.mark.asyncio
async def test_analytics_day_window_modes(monkeypatch, db_session):
    explicit = "2026-04-11"
    monkeypatch.setenv("PHASE3_ANALYTICS_DATE", explicit)
    start, end = await analytics_day_window(db_session, "STORE_BLR_002")
    assert start.date().isoformat() == explicit
    assert end - start == timedelta(days=1)

    monkeypatch.delenv("PHASE3_ANALYTICS_DATE")
    monkeypatch.setenv("ANALYTICS_WINDOW_MODE", "wall_clock")
    start, end = await analytics_day_window(db_session, "STORE_BLR_002")
    assert start < end


def test_event_sinks_and_factory_branches(monkeypatch, tmp_path):
    event = build_event(
        store_id="STORE_BLR_002",
        camera_id="CAM_01",
        visitor_id="VIS_01",
        event_type="ENTRY",
        timestamp=datetime(2026, 4, 10, 10, 0),
        confidence=0.37,
    )
    assert event["confidence"] == 0.37
    assert utc_iso(datetime(2026, 4, 10, 10, 0)).endswith("Z")

    jsonl_path = tmp_path / "events.jsonl"
    jsonl = JsonlEventSink(jsonl_path)
    jsonl.emit_many([event])
    assert json.loads(jsonl_path.read_text(encoding="utf-8"))["event_type"] == "ENTRY"

    existing = tmp_path / "existing.jsonl"
    existing.write_text("old\n", encoding="utf-8")
    assert isinstance(make_sink(emit_mode="file", output_path=existing), JsonlEventSink)
    assert not existing.exists()
    with pytest.raises(ValueError):
        make_sink(emit_mode="stdout", output_path=tmp_path / "unused.jsonl")

    posted = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(req, timeout):
        posted["url"] = req.full_url
        posted["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("pipeline.emit.request.urlopen", fake_urlopen)
    api = ApiEventSink("http://api.test", batch_size=1)
    api.emit(event)
    api.flush()
    assert posted["url"] == "http://api.test/events/ingest"
    assert posted["timeout"] == 30

    class ErrorResponse(FakeResponse):
        status = 503

        def read(self):
            return b"down"

    monkeypatch.setattr("pipeline.emit.request.urlopen", lambda *_args, **_kwargs: ErrorResponse())
    api = ApiEventSink("http://api.test")
    api.pending = [event]
    with pytest.raises(RuntimeError):
        api.flush()


def test_clip_iteration_and_clip_start_file(tmp_path):
    layout = {
        "STORE_BLR_002": {
            "cameras": {
                "CAM_ENTRY_01": {},
                "CAM_FLOOR_01": {},
                "CAM_MISSING": {},
            }
        }
    }
    nested = tmp_path / "STORE_BLR_002"
    nested.mkdir()
    (nested / "CAM_ENTRY_01.mp4").write_bytes(b"x")
    (tmp_path / "CAM_FLOOR_01.mp4").write_bytes(b"x")
    clips = list(iter_clips(tmp_path, layout))
    assert [(store, camera) for _, store, camera in clips] == [
        ("STORE_BLR_002", "CAM_ENTRY_01"),
        ("STORE_BLR_002", "CAM_FLOOR_01"),
    ]

    start_file = tmp_path / "clip_start_times.json"
    start_file.write_text('{"STORE_BLR_002/CAM_ENTRY_01": "2026-04-10T10:00:00Z"}', encoding="utf-8")
    starts = load_clip_start_times(start_file)
    assert starts["STORE_BLR_002/CAM_ENTRY_01"].tzinfo is not None
    assert load_clip_start_times(tmp_path / "missing.json") == {}
