# PROMPT: "Generate test cases for the detection pipeline covering:
# schema validation of emitted events against the required JSON schema,
# ENTRY/EXIT pair for a single crossing, group entry producing N ENTRY events,
# staff flag set correctly for hue-matching bounding boxes,
# ZONE_DWELL emitted after 30s continuous dwell."
# CHANGES MADE: Replaced live video with synthetic frame fixtures;
# mocked ByteTrack output with deterministic track sequences;
# added assertion for confidence in [0.0, 1.0] range on all events.
# PROMPT: "Generate test cases for Re-ID logic covering:
# same embedding reused when cosine similarity > 0.70 (REENTRY emitted),
# different embedding creates new visitor_id (ENTRY emitted),
# gallery eviction after TTL removes stale embeddings,
# cross-camera duplicate ENTRY suppressed when embeddings match within 30s window."
# CHANGES MADE: Used pre-computed synthetic embeddings (unit vectors at known angles)
# to make cosine similarity deterministic in tests.

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from app.models import EventIn
from pipeline.detect import (
    DetectionEventProcessor,
    FrameObservation,
    Observation,
    crossing_event,
    is_staff_hue,
    load_aggregated_pos_for_db,
    point_in_polygon,
)
from pipeline.emit import JsonlEventSink, build_event
from pipeline.tracker import CrossCameraDeduplicator, EmbeddingGallery, StaffGallery


def _layout() -> dict:
    return {
        "STORE_BLR_002": {
            "layout_size": [100, 100],
            "cameras": {
                "CAM_ENTRY_01": {
                    "type": "entry",
                    "threshold_line": [[0, 50], [100, 50]],
                    "entry_inbound_side": "positive",
                },
                "CAM_FLOOR_01": {
                    "type": "floor",
                    "zones": {
                        "SKINCARE": [[10, 10], [90, 10], [90, 90], [10, 90]],
                    },
                },
                "CAM_BILLING_01": {
                    "type": "billing",
                    "zones": {
                        "BILLING": [[10, 10], [90, 10], [90, 90], [10, 90]],
                    },
                },
            },
        }
    }


def _sink(tmp_path):
    return JsonlEventSink(tmp_path / "events.jsonl")


def test_build_event_matches_locked_schema():
    event = build_event(
        store_id="STORE_BLR_002",
        camera_id="CAM_ENTRY_01",
        visitor_id="VIS_abc123",
        event_type="ENTRY",
        timestamp=datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc),
        confidence=0.37,
        is_staff=False,
    )

    validated = EventIn.model_validate(event)
    assert validated.event_type == "ENTRY"
    assert event["zone_id"] is None
    assert event["dwell_ms"] == 0
    assert 0.0 <= event["confidence"] <= 1.0


def test_point_in_polygon_boundary_counts_inside():
    polygon = [(0, 0), (10, 0), (10, 10), (0, 10)]

    assert point_in_polygon((5, 5), polygon)
    assert point_in_polygon((0, 5), polygon)
    assert not point_in_polygon((15, 5), polygon)


def test_crossing_event_entry_and_exit():
    assert crossing_event(-1, 1, "positive") == "ENTRY"
    assert crossing_event(1, -1, "positive") == "EXIT"
    assert crossing_event(1, 1, "positive") is None


def test_entry_exit_pair_for_single_crossing(tmp_path):
    sink = _sink(tmp_path)
    processor = DetectionEventProcessor(
        layout=_layout(),
        sink=sink,
        clip_start=datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc),
        fps=1,
    )
    frames = [
        FrameObservation(0, [Observation(0, 7, (40, 20, 60, 40), 0.82)]),
        FrameObservation(1, [Observation(1, 7, (40, 60, 60, 80), 0.81)]),
        FrameObservation(2, [Observation(2, 7, (40, 20, 60, 40), 0.80)]),
    ]

    events = processor.process_frames("STORE_BLR_002", "CAM_ENTRY_01", frames)

    assert [event["event_type"] for event in events] == ["ENTRY", "EXIT"]
    assert len({event["visitor_id"] for event in events}) == 1


def test_group_entry_with_multiple_tracks_produces_multiple_entries(tmp_path):
    sink = _sink(tmp_path)
    processor = DetectionEventProcessor(
        layout=_layout(),
        sink=sink,
        clip_start=datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc),
        fps=1,
    )
    frames = [
        FrameObservation(
            0,
            [
                Observation(0, 1, (10, 20, 25, 40), 0.74),
                Observation(0, 2, (35, 20, 50, 40), 0.76),
                Observation(0, 3, (60, 20, 75, 40), 0.72),
            ],
        ),
        FrameObservation(
            1,
            [
                Observation(1, 1, (10, 60, 25, 80), 0.74),
                Observation(1, 2, (35, 60, 50, 80), 0.76),
                Observation(1, 3, (60, 60, 75, 80), 0.72),
            ],
        ),
    ]

    events = processor.process_frames("STORE_BLR_002", "CAM_ENTRY_01", frames)

    entries = [event for event in events if event["event_type"] == "ENTRY"]
    assert len(entries) == 3
    assert len({event["visitor_id"] for event in entries}) == 3


def test_staff_flag_set_for_hue_matching_uniform_band():
    is_staff, confidence = is_staff_hue(
        hue_values=[105, 110, 118, 125, 10],
        saturation_values=[150, 160, 155, 140, 200],
        hue_min=100,
        hue_max=130,
        sat_min=80,
    )

    assert is_staff is True
    assert confidence == 0.8


def test_zone_dwell_emitted_after_30_seconds(tmp_path):
    sink = _sink(tmp_path)
    processor = DetectionEventProcessor(
        layout=_layout(),
        sink=sink,
        clip_start=datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc),
        fps=1,
    )
    frames = [
        FrameObservation(0, [Observation(0, 9, (40, 40, 60, 60), 0.91)]),
        FrameObservation(30, [Observation(30, 9, (40, 40, 60, 60), 0.89)]),
    ]

    events = processor.process_frames("STORE_BLR_002", "CAM_FLOOR_01", frames)

    assert [event["event_type"] for event in events] == ["ZONE_ENTER", "ZONE_DWELL"]
    assert events[1]["zone_id"] == "SKINCARE"
    assert events[1]["dwell_ms"] == 30000


def test_brigade_pos_aggregates_invoices_by_nmv():
    import csv

    brigade_path = (
        Path(__file__).resolve().parents[2]
        / "datasets"
        / "Brigade_Bangalore_10_April_26 (1)bc6219c.csv"
    )
    if not brigade_path.exists():
        brigade_path = Path(__file__).resolve().parents[1] / "data" / "pos_transactions.csv"
    expected: dict[str, float] = {}
    with brigade_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            invoice = row["invoice_number"]
            expected[invoice] = expected.get(invoice, 0.0) + float(row["NMV"])

    rows = load_aggregated_pos_for_db(brigade_path)
    assert len(rows) == len(expected) == 24
    sample = next(row for row in rows if row["transaction_id"] == "ML0426KAP0001358")
    assert sample["store_id"] == "STORE_BLR_002"
    assert sample["basket_value"] == expected["ML0426KAP0001358"]


def test_billing_queue_join_sets_queue_depth(tmp_path):
    sink = _sink(tmp_path)
    processor = DetectionEventProcessor(
        layout=_layout(),
        sink=sink,
        clip_start=datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc),
        fps=1,
    )
    frames = [
        FrameObservation(0, [Observation(0, 11, (40, 40, 60, 60), 0.93)]),
    ]

    events = processor.process_frames("STORE_BLR_002", "CAM_BILLING_01", frames)

    queue_events = [event for event in events if event["event_type"] == "BILLING_QUEUE_JOIN"]
    assert len(queue_events) == 1
    assert queue_events[0]["metadata"]["queue_depth"] == 1


def test_embedding_gallery_reuses_same_embedding_above_threshold():
    gallery = EmbeddingGallery(reid_threshold=0.70, window_seconds=300)
    gallery.register("VIS_known", [1.0, 0.0, 0.0], 100.0)

    match = gallery.match([0.95, 0.05, 0.0], 120.0)

    assert match.visitor_id == "VIS_known"
    assert match.confidence > 0.70


def test_embedding_gallery_eviction_after_ttl_removes_stale_embeddings():
    gallery = EmbeddingGallery(reid_threshold=0.70, window_seconds=5)
    gallery.register("VIS_stale", [1.0, 0.0, 0.0], 100.0)

    match = gallery.match([1.0, 0.0, 0.0], 106.0)

    assert match.visitor_id is None
    assert "VIS_stale" not in gallery.gallery


def test_reid_match_emits_reentry_for_new_track_after_exit(tmp_path):
    sink = _sink(tmp_path)
    processor = DetectionEventProcessor(
        layout=_layout(),
        sink=sink,
        clip_start=datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc),
        fps=1,
        reid_gallery=EmbeddingGallery(reid_threshold=0.70, window_seconds=300),
    )
    same_person = [1.0, 0.0, 0.0]
    frames = [
        FrameObservation(0, [Observation(0, 7, (40, 20, 60, 40), 0.82, embedding=same_person)]),
        FrameObservation(1, [Observation(1, 7, (40, 60, 60, 80), 0.81, embedding=same_person)]),
        FrameObservation(2, [Observation(2, 7, (40, 20, 60, 40), 0.80, embedding=same_person)]),
        FrameObservation(3, [Observation(3, 8, (40, 20, 60, 40), 0.79, embedding=same_person)]),
        FrameObservation(4, [Observation(4, 8, (40, 60, 60, 80), 0.78, embedding=same_person)]),
    ]

    events = processor.process_frames("STORE_BLR_002", "CAM_ENTRY_01", frames)

    assert [event["event_type"] for event in events] == ["ENTRY", "EXIT", "REENTRY"]
    assert events[0]["visitor_id"] == events[2]["visitor_id"]
    assert events[2]["confidence"] >= 0.70


def test_different_embedding_creates_new_entry_not_reentry(tmp_path):
    sink = _sink(tmp_path)
    processor = DetectionEventProcessor(
        layout=_layout(),
        sink=sink,
        clip_start=datetime(2026, 4, 10, 10, 0, tzinfo=timezone.utc),
        fps=1,
        reid_gallery=EmbeddingGallery(reid_threshold=0.70, window_seconds=300),
    )
    first_person = [1.0, 0.0, 0.0]
    second_person = [0.0, 1.0, 0.0]
    frames = [
        FrameObservation(0, [Observation(0, 7, (40, 20, 60, 40), 0.82, embedding=first_person)]),
        FrameObservation(1, [Observation(1, 7, (40, 60, 60, 80), 0.81, embedding=first_person)]),
        FrameObservation(2, [Observation(2, 7, (40, 20, 60, 40), 0.80, embedding=first_person)]),
        FrameObservation(3, [Observation(3, 8, (40, 20, 60, 40), 0.79, embedding=second_person)]),
        FrameObservation(4, [Observation(4, 8, (40, 60, 60, 80), 0.78, embedding=second_person)]),
    ]

    events = processor.process_frames("STORE_BLR_002", "CAM_ENTRY_01", frames)

    assert [event["event_type"] for event in events] == ["ENTRY", "EXIT", "ENTRY"]
    assert events[0]["visitor_id"] != events[2]["visitor_id"]


def test_cross_camera_duplicate_entry_suppressed_when_embedding_matches():
    deduper = CrossCameraDeduplicator(reid_threshold=0.70, window_seconds=30)
    first = deduper.register_or_dedup(
        store_id="STORE_BLR_002",
        camera_id="CAM_ENTRY_01",
        visitor_id="VIS_entry",
        timestamp=100.0,
        embedding=[1.0, 0.0, 0.0],
    )
    duplicate = deduper.register_or_dedup(
        store_id="STORE_BLR_002",
        camera_id="CAM_FLOOR_01",
        visitor_id="VIS_floor",
        timestamp=115.0,
        embedding=[0.98, 0.02, 0.0],
    )

    assert first.duplicate is False
    assert duplicate.duplicate is True
    assert duplicate.visitor_id == "VIS_entry"


def test_staff_gallery_matches_reference_embedding():
    gallery = StaffGallery(threshold=0.80)
    gallery.register([0.0, 1.0, 0.0])

    is_staff, confidence = gallery.is_staff([0.0, 0.9, 0.1])

    assert is_staff is True
    assert confidence >= 0.80
