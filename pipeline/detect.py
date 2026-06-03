"""Phase 2 CCTV detection pipeline.

The real-video path lazily imports OpenCV and Ultralytics so API-only tests can
run without CV dependencies. The state machine that turns tracks into events is
pure Python and covered by synthetic tests.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

from pipeline.emit import build_event, make_sink
from pipeline.tracker import (
    BBox,
    CrossCameraDeduplicator,
    Detection,
    EmbeddingGallery,
    OSNetEmbeddingExtractor,
    StaffGallery,
    Track,
    centroid,
    visitor_id_for_track,
)


Point = tuple[float, float]
Polygon = list[Point]

DETECTION_THRESHOLD = float(os.getenv("DETECTION_THRESHOLD", "0.35"))
DWELL_INTERVAL_MS = int(os.getenv("DWELL_INTERVAL_MS", "30000"))
STAFF_HUE_MIN = int(os.getenv("STAFF_HUE_MIN", "100"))
STAFF_HUE_MAX = int(os.getenv("STAFF_HUE_MAX", "130"))
STAFF_SAT_MIN = int(os.getenv("STAFF_SAT_MIN", "80"))
STAFF_GALLERY_DIR = os.getenv("STAFF_GALLERY_DIR", "pipeline/staff_gallery")


@dataclass
class Observation:
    """One tracked person observation for one frame."""

    frame_number: int
    track_id: int
    bbox: BBox
    confidence: float
    is_staff: bool = False
    embedding: Any | None = None

    @property
    def centroid(self) -> Point:
        return centroid(self.bbox)


@dataclass
class FrameObservation:
    frame_number: int
    observations: list[Observation]


@dataclass
class ZoneVisit:
    inside: bool = False
    entered_at_ms: int | None = None
    next_dwell_at_ms: int = DWELL_INTERVAL_MS


@dataclass
class PersonState:
    previous_centroid: Point | None = None
    previous_line_side: float | None = None
    visitor_id: str | None = None
    reid_matched_existing: bool = False
    reid_confidence: float = 0.0
    exited: bool = False
    session_seq: int = 0
    zones: dict[str, ZoneVisit] = field(default_factory=dict)


def parse_timestamp(value: str | None) -> datetime:
    if not value:
        return datetime(2026, 4, 10, 9, 0, tzinfo=timezone.utc)
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Ray-casting point-in-polygon test with boundary treated as inside."""
    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) < 1e-9 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        if (y1 > y) != (y2 > y):
            x_intersect = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x <= x_intersect:
                inside = not inside
    return inside


def line_side(point: Point, line: list[list[float]] | None) -> float | None:
    if not line or len(line) != 2:
        return None
    (x1, y1), (x2, y2) = line
    px, py = point
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def crossing_event(previous_side: float | None, current_side: float | None, inbound_side: str = "positive") -> str | None:
    """Return ENTRY or EXIT when a centroid crosses a threshold line."""
    if previous_side is None or current_side is None:
        return None
    if previous_side == 0 or current_side == 0 or (previous_side > 0) == (current_side > 0):
        return None
    entered_positive = previous_side < 0 < current_side
    if inbound_side == "positive":
        return "ENTRY" if entered_positive else "EXIT"
    return "EXIT" if entered_positive else "ENTRY"


def is_staff_hue(
    hue_values: Iterable[int],
    saturation_values: Iterable[int],
    *,
    hue_min: int = STAFF_HUE_MIN,
    hue_max: int = STAFF_HUE_MAX,
    sat_min: int = STAFF_SAT_MIN,
    required_share: float = 0.35,
) -> tuple[bool, float]:
    """Classify staff by dominant hue share in the configured uniform band."""
    pairs = list(zip(hue_values, saturation_values))
    saturated = [(h, s) for h, s in pairs if s >= sat_min]
    if not saturated:
        return False, 0.0
    matches = [1 for h, _ in saturated if hue_min <= h <= hue_max]
    share = sum(matches) / len(saturated)
    return share >= required_share, round(share, 4)


def classify_staff_crop(frame: Any, bbox: BBox) -> bool:
    """OpenCV hue heuristic on the upper-body crop; safe false if cv2 is absent."""
    try:
        import cv2  # type: ignore
    except Exception:
        return False

    x1, y1, x2, y2 = [int(v) for v in bbox]
    torso_bottom = y1 + int((y2 - y1) * 0.6)
    crop = frame[max(0, y1):max(0, torso_bottom), max(0, x1):max(0, x2)]
    if crop is None or getattr(crop, "size", 0) == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    is_staff, _ = is_staff_hue(hsv[:, :, 0].ravel(), hsv[:, :, 1].ravel())
    return is_staff


def scale_polygon(points: list[list[float]], from_size: tuple[int, int] | None, to_size: tuple[int, int] | None) -> Polygon:
    if not from_size or not to_size:
        return [(float(x), float(y)) for x, y in points]
    fw, fh = from_size
    tw, th = to_size
    return [(float(x) * tw / fw, float(y) * th / fh) for x, y in points]


class DetectionEventProcessor:
    """State machine that converts tracked centroids into locked-schema events."""

    def __init__(
        self,
        *,
        layout: dict[str, Any],
        sink,
        clip_start: datetime,
        fps: float,
        frame_size: tuple[int, int] | None = None,
        reid_gallery: EmbeddingGallery | None = None,
        cross_camera_dedup: CrossCameraDeduplicator | None = None,
    ) -> None:
        self.layout = layout
        self.sink = sink
        self.clip_start = clip_start
        self.fps = fps if fps > 0 else 1.0
        self.frame_size = frame_size
        self.states: dict[tuple[str, str, int], PersonState] = {}
        self.reid_gallery = reid_gallery
        self.cross_camera_dedup = cross_camera_dedup

    def process_frames(self, store_id: str, camera_id: str, frames: Iterable[FrameObservation]) -> list[dict[str, Any]]:
        camera = self.layout[store_id]["cameras"][camera_id]
        layout_size = tuple(self.layout[store_id].get("layout_size", [])) or None
        zones = {
            name: scale_polygon(points, layout_size, self.frame_size)
            for name, points in camera.get("zones", {}).items()
        }
        threshold_line = camera.get("threshold_line")
        if threshold_line and layout_size and self.frame_size:
            threshold_line = [list(p) for p in scale_polygon(threshold_line, layout_size, self.frame_size)]
        inbound_side = camera.get("entry_inbound_side", "positive")
        before_count = len(self.sink.emitted)

        for frame in frames:
            queue_depth = self._queue_depth(frames_zones=zones, observations=frame.observations)
            for obs in frame.observations:
                key = (store_id, camera_id, obs.track_id)
                state = self.states.setdefault(key, PersonState())
                now = self.clip_start + timedelta(seconds=frame.frame_number / self.fps)
                elapsed_ms = int(frame.frame_number / self.fps * 1000)
                visitor_id = self._resolve_visitor_id(camera_id, obs, state, now)

                current_side = line_side(obs.centroid, threshold_line)
                event_type = crossing_event(state.previous_line_side, current_side, inbound_side)
                if event_type:
                    if event_type == "ENTRY" and (state.exited or state.reid_matched_existing):
                        event_type = "REENTRY"
                    if event_type == "EXIT":
                        state.exited = True
                    else:
                        state.exited = False
                    confidence = (
                        state.reid_confidence
                        if event_type == "REENTRY" and state.reid_matched_existing
                        else obs.confidence
                    )
                    emitted_visitor_id = self._emit(
                        store_id=store_id,
                        camera_id=camera_id,
                        visitor_id=visitor_id,
                        event_type=event_type,
                        timestamp=now,
                        confidence=confidence,
                        is_staff=obs.is_staff,
                        state=state,
                        embedding=obs.embedding,
                    )
                    if emitted_visitor_id:
                        visitor_id = emitted_visitor_id
                state.previous_line_side = current_side
                state.previous_centroid = obs.centroid

                for zone_id, polygon in zones.items():
                    self._process_zone(
                        store_id=store_id,
                        camera_id=camera_id,
                        visitor_id=visitor_id,
                        zone_id=zone_id,
                        polygon=polygon,
                        obs=obs,
                        state=state,
                        timestamp=now,
                        elapsed_ms=elapsed_ms,
                        queue_depth=queue_depth,
                    )

        return self.sink.emitted[before_count:]

    def _resolve_visitor_id(
        self,
        camera_id: str,
        obs: Observation,
        state: PersonState,
        timestamp: datetime,
    ) -> str:
        if state.visitor_id:
            if self.reid_gallery is not None:
                self.reid_gallery.register(state.visitor_id, obs.embedding, timestamp)
            return state.visitor_id

        fallback_id = visitor_id_for_track(camera_id, obs.track_id)
        if self.reid_gallery is None or obs.embedding is None:
            state.visitor_id = fallback_id
            return fallback_id

        match = self.reid_gallery.match(obs.embedding, timestamp)
        if match.visitor_id is not None:
            state.visitor_id = match.visitor_id
            state.reid_matched_existing = True
            state.reid_confidence = match.confidence
        else:
            state.visitor_id = fallback_id
            state.reid_matched_existing = False
            state.reid_confidence = match.confidence
        self.reid_gallery.register(state.visitor_id, obs.embedding, timestamp)
        return state.visitor_id

    def _queue_depth(self, *, frames_zones: dict[str, Polygon], observations: list[Observation]) -> int:
        billing = frames_zones.get("BILLING")
        if not billing:
            return 0
        return sum(1 for obs in observations if not obs.is_staff and point_in_polygon(obs.centroid, billing))

    def _process_zone(
        self,
        *,
        store_id: str,
        camera_id: str,
        visitor_id: str,
        zone_id: str,
        polygon: Polygon,
        obs: Observation,
        state: PersonState,
        timestamp: datetime,
        elapsed_ms: int,
        queue_depth: int,
    ) -> None:
        visit = state.zones.setdefault(zone_id, ZoneVisit())
        inside = point_in_polygon(obs.centroid, polygon)
        if inside and not visit.inside:
            visit.inside = True
            visit.entered_at_ms = elapsed_ms
            visit.next_dwell_at_ms = elapsed_ms + DWELL_INTERVAL_MS
            self._emit(
                store_id=store_id,
                camera_id=camera_id,
                visitor_id=visitor_id,
                event_type="ZONE_ENTER",
                timestamp=timestamp,
                confidence=obs.confidence,
                zone_id=zone_id,
                is_staff=obs.is_staff,
                state=state,
            )
            if zone_id == "BILLING" and queue_depth > 0:
                self._emit(
                    store_id=store_id,
                    camera_id=camera_id,
                    visitor_id=visitor_id,
                    event_type="BILLING_QUEUE_JOIN",
                    timestamp=timestamp,
                    confidence=obs.confidence,
                    zone_id=zone_id,
                    is_staff=obs.is_staff,
                    queue_depth=queue_depth,
                    state=state,
                )
        elif not inside and visit.inside:
            visit.inside = False
            visit.entered_at_ms = None
            self._emit(
                store_id=store_id,
                camera_id=camera_id,
                visitor_id=visitor_id,
                event_type="ZONE_EXIT",
                timestamp=timestamp,
                confidence=obs.confidence,
                zone_id=zone_id,
                is_staff=obs.is_staff,
                state=state,
            )
        elif inside and visit.entered_at_ms is not None:
            while elapsed_ms >= visit.next_dwell_at_ms:
                dwell_ms = visit.next_dwell_at_ms - visit.entered_at_ms
                self._emit(
                    store_id=store_id,
                    camera_id=camera_id,
                    visitor_id=visitor_id,
                    event_type="ZONE_DWELL",
                    timestamp=timestamp,
                    confidence=obs.confidence,
                    zone_id=zone_id,
                    dwell_ms=dwell_ms,
                    is_staff=obs.is_staff,
                    state=state,
                )
                visit.next_dwell_at_ms += DWELL_INTERVAL_MS

    def _emit(self, *, state: PersonState, embedding: Any | None = None, **kwargs: Any) -> str | None:
        if kwargs.get("event_type") == "ENTRY" and self.cross_camera_dedup is not None:
            decision = self.cross_camera_dedup.register_or_dedup(
                store_id=kwargs["store_id"],
                camera_id=kwargs["camera_id"],
                visitor_id=kwargs["visitor_id"],
                timestamp=kwargs["timestamp"],
                embedding=embedding,
            )
            kwargs["visitor_id"] = decision.visitor_id
            state.visitor_id = decision.visitor_id
            if decision.duplicate:
                return decision.visitor_id
        state.session_seq += 1
        event = build_event(session_seq=state.session_seq, **kwargs)
        self.sink.emit(event)
        return event["visitor_id"]


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_clip_start_times(path: str | Path | None) -> dict[str, datetime]:
    if not path or not Path(path).exists():
        return {}
    raw = load_json(path)
    return {key: parse_timestamp(value) for key, value in raw.items()}


STORE_ID_ALIASES = {
    "ST1008": "STORE_BLR_002",
    "Brigade_Bangalore": "STORE_BLR_002",
}


def normalize_store_id(store_id: str | None) -> str:
    if not store_id:
        return "STORE_BLR_002"
    return STORE_ID_ALIASES.get(store_id, store_id)


def _parse_brigade_timestamp(order_date: str, order_time: str) -> datetime:
    return datetime.strptime(
        f"{order_date} {order_time}", "%d-%m-%Y %H:%M:%S"
    ).replace(tzinfo=timezone.utc)


def _is_brigade_pos_csv(fieldnames: list[str] | None) -> bool:
    if not fieldnames:
        return False
    headers = set(fieldnames)
    return "invoice_number" in headers and "NMV" in headers and "order_date" in headers


def load_aggregated_pos_for_db(path: str | Path | None) -> list[dict[str, Any]]:
    """Load POS rows for analytics DB (one row per invoice when Brigade format)."""
    if not path or not Path(path).exists():
        return []
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if _is_brigade_pos_csv(reader.fieldnames):
            baskets: dict[str, dict[str, Any]] = {}
            for row in reader:
                invoice = (row.get("invoice_number") or "").strip()
                if not invoice:
                    continue
                order_date = row.get("order_date", "")
                order_time = row.get("order_time", "")
                if not order_date or not order_time:
                    continue
                nmv = float(row.get("NMV") or 0)
                if invoice not in baskets:
                    baskets[invoice] = {
                        "transaction_id": invoice,
                        "store_id": normalize_store_id(row.get("store_id")),
                        "timestamp": _parse_brigade_timestamp(order_date, order_time),
                        "basket_value": 0.0,
                    }
                baskets[invoice]["basket_value"] += nmv
            return list(baskets.values())

        transactions: list[dict[str, Any]] = []
        for row in reader:
            timestamp_raw = row.get("timestamp")
            if timestamp_raw:
                timestamp = parse_timestamp(timestamp_raw)
            elif row.get("order_date") and row.get("order_time"):
                timestamp = _parse_brigade_timestamp(row["order_date"], row["order_time"])
            else:
                continue
            basket_value = row.get("basket_value_inr") or row.get("basket_value")
            if basket_value is None:
                basket_value = row.get("total_amount") or row.get("NMV") or 0
            transactions.append(
                {
                    "transaction_id": row.get("transaction_id")
                    or row.get("invoice_number")
                    or row.get("order_id"),
                    "store_id": normalize_store_id(row.get("store_id")),
                    "timestamp": timestamp,
                    "basket_value": float(basket_value),
                }
            )
        return transactions


def load_pos_transactions(path: str | Path | None) -> list[dict[str, Any]]:
    if not path or not Path(path).exists():
        return []
    return [
        {
            "store_id": row["store_id"],
            "transaction_id": row["transaction_id"],
            "timestamp": row["timestamp"],
        }
        for row in load_aggregated_pos_for_db(path)
    ]


def postprocess_billing_abandons(events: list[dict[str, Any]], transactions: list[dict[str, Any]], sink) -> None:
    """Emit BILLING_QUEUE_ABANDON if no POS transaction follows within 5 minutes."""
    if not transactions:
        return
    by_store: dict[str, list[datetime]] = {}
    for txn in transactions:
        by_store.setdefault(txn["store_id"], []).append(txn["timestamp"])
    for stamps in by_store.values():
        stamps.sort()

    for event in list(events):
        if event["event_type"] != "BILLING_QUEUE_JOIN":
            continue
        event_ts = parse_timestamp(event["timestamp"])
        window_end = event_ts + timedelta(minutes=5)
        has_txn = any(event_ts <= ts <= window_end for ts in by_store.get(event["store_id"], []))
        if not has_txn:
            abandon = build_event(
                store_id=event["store_id"],
                camera_id=event["camera_id"],
                visitor_id=event["visitor_id"],
                event_type="BILLING_QUEUE_ABANDON",
                timestamp=window_end,
                zone_id="BILLING",
                dwell_ms=0,
                is_staff=event["is_staff"],
                confidence=event["confidence"],
                queue_depth=event["metadata"].get("queue_depth"),
                sku_zone=None,
                session_seq=event["metadata"].get("session_seq", 1) + 1,
            )
            sink.emit(abandon)


def process_clip(  # pragma: no cover - real-video integration path
    *,
    clip_path: Path,
    store_id: str,
    camera_id: str,
    layout: dict[str, Any],
    sink,
    clip_start: datetime,
    use_gpu: bool,
    reid_gallery: EmbeddingGallery | None = None,
    cross_camera_dedup: CrossCameraDeduplicator | None = None,
    embedding_extractor: OSNetEmbeddingExtractor | None = None,
    staff_gallery: StaffGallery | None = None,
) -> list[dict[str, Any]]:
    """Run YOLOv8/ByteTrack on one clip and emit structured events.

    Returns only the events emitted during this clip, not the full sink history.
    """
    try:
        import cv2  # type: ignore
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Phase 2 video processing requires opencv-python and ultralytics. "
            "Install requirements.txt before running real clips."
        ) from exc

    # CHOICE: use the heavier model when GPU is available; fall back to nano on CPU.
    model_name = "yolov8s.pt" if use_gpu else "yolov8n.pt"
    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open clip: {clip_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if fps <= 0:
        fps = 1.0

    processor = DetectionEventProcessor(
        layout=layout,
        sink=sink,
        clip_start=clip_start,
        fps=fps,
        frame_size=(width, height),
        reid_gallery=reid_gallery,
        cross_camera_dedup=cross_camera_dedup,
    )

    # Snapshot the emitted count before processing so we can slice off just
    # this clip's events at the end.
    before_count = len(sink.emitted)
    frame_number = 0
    reid_disabled = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            # CHOICE: pass the configured confidence threshold to YOLO and keep
            # its raw confidence in emitted events.
            conf=DETECTION_THRESHOLD,
            verbose=False,
            device=0 if use_gpu else "cpu",
        )
        observations: list[Observation] = []
        boxes = results[0].boxes if results else None
        if boxes is not None and boxes.xyxy is not None:
            ids = boxes.id.tolist() if boxes.id is not None else list(range(1, len(boxes.xyxy) + 1))
            xyxy = boxes.xyxy.tolist()
            confs = boxes.conf.tolist()
            for idx, box in enumerate(xyxy):
                bbox = tuple(float(v) for v in box)
                embedding = None
                if embedding_extractor is not None and not reid_disabled:
                    try:
                        embedding = embedding_extractor.extract(frame, bbox)  # type: ignore[arg-type]
                    except RuntimeError as exc:
                        # Safe default: keep Phase 2 trajectory/hue behavior if
                        # OSNet weights are unavailable on a demo machine.
                        print(f"Re-ID disabled for this run: {exc}")
                        reid_disabled = True

                is_staff = classify_staff_crop(frame, bbox)  # type: ignore[arg-type]
                if staff_gallery is not None and staff_gallery.embeddings and embedding is not None:
                    gallery_staff, _ = staff_gallery.is_staff(embedding)
                    is_staff = gallery_staff
                observations.append(
                    Observation(
                        frame_number=frame_number,
                        track_id=int(ids[idx]),
                        bbox=bbox,  # type: ignore[arg-type]
                        confidence=float(confs[idx]),
                        is_staff=is_staff,
                        embedding=embedding,
                    )
                )
        processor.process_frames(store_id, camera_id, [FrameObservation(frame_number, observations)])
        frame_number += 1

    cap.release()

    # Return only this clip's events, not the entire sink history.
    return sink.emitted[before_count:]


def iter_clips(clips_dir: Path, layout: dict[str, Any]) -> Iterable[tuple[Path, str, str]]:
    """Yield clips mapped to layout camera IDs."""
    for store_id, store_cfg in layout.items():
        cameras = store_cfg.get("cameras", {})
        for camera_id in cameras:
            candidates = [
                clips_dir / store_id / f"{camera_id}.mp4",
                clips_dir / f"{camera_id}.mp4",
            ]
            for candidate in candidates:
                if candidate.exists():
                    yield candidate, store_id, camera_id
                    break


def main() -> None:  # pragma: no cover - CLI integration path
    parser = argparse.ArgumentParser(description="Run Phase 2 CCTV detection pipeline")
    parser.add_argument("--clips-dir", default="data/clips")
    parser.add_argument("--layout", default="data/store_layout.json")
    parser.add_argument("--clip-start-times", default="data/clip_start_times.json")
    parser.add_argument("--pos", default="data/pos_transactions.csv")
    parser.add_argument("--emit-mode", default=os.getenv("EMIT_MODE", "file"), choices=["file", "api"])
    parser.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    parser.add_argument("--output", default="outputs/events.jsonl")
    args = parser.parse_args()

    layout = load_json(args.layout)
    clip_starts = load_clip_start_times(args.clip_start_times)
    sink = make_sink(emit_mode=args.emit_mode, output_path=args.output, api_url=args.api_url)
    use_gpu = os.getenv("USE_GPU", "true").lower() == "true"
    enable_reid = os.getenv("ENABLE_REID", "true").lower() == "true"
    reid_gallery = EmbeddingGallery() if enable_reid else None
    cross_camera_dedup = CrossCameraDeduplicator() if enable_reid else None
    embedding_extractor = OSNetEmbeddingExtractor(use_gpu=use_gpu) if enable_reid else None
    staff_gallery = (
        StaffGallery.from_directory(STAFF_GALLERY_DIR, embedding_extractor)
        if embedding_extractor is not None
        else None
    )

    # Keep all clip events available for cross-clip POS postprocessing.
    all_events: list[dict[str, Any]] = []
    for clip_path, store_id, camera_id in iter_clips(Path(args.clips_dir), layout):
        key = f"{store_id}/{camera_id}"
        clip_start = clip_starts.get(key) or parse_timestamp(layout[store_id]["cameras"][camera_id].get("clip_start_time"))
        all_events.extend(
            process_clip(
                clip_path=clip_path,
                store_id=store_id,
                camera_id=camera_id,
                layout=layout,
                sink=sink,
                clip_start=clip_start,
                use_gpu=use_gpu,
                reid_gallery=reid_gallery,
                cross_camera_dedup=cross_camera_dedup,
                embedding_extractor=embedding_extractor,
                staff_gallery=staff_gallery,
            )
        )

    postprocess_billing_abandons(all_events, load_pos_transactions(args.pos), sink)
    if hasattr(sink, "flush"):
        sink.flush()
    print(f"emitted {len(sink.emitted)} events")


if __name__ == "__main__":
    main()
