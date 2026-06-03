"""Tracking and Re-ID primitives used by the CCTV pipeline.

Real video runs use Ultralytics/ByteTrack IDs when available. These helpers
provide deterministic trajectory behavior for tests and a fallback when the
model returns detections without track IDs. Phase 4 adds optional OSNet
appearance embeddings for re-entry and cross-camera deduplication.
"""

from __future__ import annotations

import hashlib
import os
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


BBox = tuple[float, float, float, float]
Point = tuple[float, float]
Embedding = np.ndarray


@dataclass(frozen=True)
class Detection:
    bbox: BBox
    confidence: float
    track_id: int | None = None
    is_staff: bool = False


@dataclass
class Track:
    track_id: int
    bbox: BBox
    confidence: float
    missed_frames: int = 0
    is_staff: bool = False

    @property
    def centroid(self) -> Point:
        return centroid(self.bbox)


def centroid(bbox: BBox) -> Point:
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def area(bbox: BBox) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = area((ix1, iy1, ix2, iy2))
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def visitor_id_for_track(camera_id: str, track_id: int) -> str:
    """Map a camera-scoped track ID to a VIS_xxxxxx token."""
    digest = hashlib.blake2s(f"{camera_id}:{track_id}".encode("utf-8"), digest_size=3)
    return f"VIS_{digest.hexdigest()}"


def _timestamp_seconds(value: float | datetime) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.timestamp()
    return float(value)


def normalize_embedding(embedding: Any) -> Embedding:
    """Return a 1-D L2-normalised embedding vector."""
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def cosine_similarity(a: Any, b: Any) -> float:
    """Cosine similarity for L2-normalised or raw embedding vectors."""
    left = normalize_embedding(a)
    right = normalize_embedding(b)
    if left.size == 0 or right.size == 0 or left.shape != right.shape:
        return 0.0
    # CHOICE: Cosine similarity over Euclidean because OSNet embeddings are
    # L2-normalised, making dot product fast and threshold-friendly.
    return float(np.dot(left, right))


@dataclass
class GalleryMatch:
    visitor_id: str | None
    confidence: float


@dataclass
class GalleryEntry:
    timestamp: float
    embedding: Embedding


class EmbeddingGallery:
    """Recent appearance embeddings keyed by visitor ID."""

    def __init__(
        self,
        *,
        reid_threshold: float | None = None,
        window_seconds: int | None = None,
        max_embeddings_per_visitor: int = 5,
    ) -> None:
        self.reid_threshold = (
            float(os.getenv("REID_THRESHOLD", "0.70"))
            if reid_threshold is None
            else reid_threshold
        )
        self.window_seconds = (
            int(os.getenv("RE_ENTRY_WINDOW_SECONDS", "300"))
            if window_seconds is None
            else window_seconds
        )
        self.max_embeddings_per_visitor = max_embeddings_per_visitor
        self.gallery: dict[str, deque[GalleryEntry]] = {}

    def match(
        self,
        embedding: Any | None,
        current_time: float | datetime,
        *,
        exclude_visitor_id: str | None = None,
    ) -> GalleryMatch:
        """Return the best visitor match above threshold, if any."""
        if embedding is None:
            return GalleryMatch(None, 0.0)
        now = _timestamp_seconds(current_time)
        self.evict_stale(now)
        query = normalize_embedding(embedding)
        best_id: str | None = None
        best_score = 0.0
        for visitor_id, entries in self.gallery.items():
            if visitor_id == exclude_visitor_id or not entries:
                continue
            mean_embedding = normalize_embedding(
                np.mean([entry.embedding for entry in entries], axis=0)
            )
            score = cosine_similarity(query, mean_embedding)
            if score > best_score:
                best_id = visitor_id
                best_score = score
        if best_id is not None and best_score >= self.reid_threshold:
            return GalleryMatch(best_id, round(best_score, 4))
        return GalleryMatch(None, round(best_score, 4))

    def register(
        self,
        visitor_id: str,
        embedding: Any | None,
        timestamp: float | datetime,
    ) -> None:
        """Add one embedding for a visitor, keeping the newest few samples."""
        if embedding is None:
            return
        now = _timestamp_seconds(timestamp)
        self.evict_stale(now)
        entries = self.gallery.setdefault(visitor_id, deque(maxlen=self.max_embeddings_per_visitor))
        entries.append(GalleryEntry(now, normalize_embedding(embedding)))

    def evict_stale(self, current_time: float | datetime) -> None:
        """Remove entries outside the Re-ID window."""
        now = _timestamp_seconds(current_time)
        cutoff = now - self.window_seconds
        stale_visitors: list[str] = []
        for visitor_id, entries in self.gallery.items():
            # RISK: Gallery eviction at 5 minutes means a visitor returning
            # after the window becomes a new session; this bounds memory and
            # avoids stale false positives.
            while entries and entries[0].timestamp < cutoff:
                entries.popleft()
            if not entries:
                stale_visitors.append(visitor_id)
        for visitor_id in stale_visitors:
            del self.gallery[visitor_id]


@dataclass
class DedupDecision:
    visitor_id: str
    duplicate: bool
    confidence: float


@dataclass
class RecentEntry:
    store_id: str
    camera_id: str
    visitor_id: str
    timestamp: float
    embedding: Embedding


class CrossCameraDeduplicator:
    """Suppress duplicate ENTRY events across overlapping camera views."""

    def __init__(
        self,
        *,
        reid_threshold: float | None = None,
        window_seconds: int | None = None,
    ) -> None:
        self.reid_threshold = (
            float(os.getenv("REID_THRESHOLD", "0.70"))
            if reid_threshold is None
            else reid_threshold
        )
        self.window_seconds = (
            int(os.getenv("CAMERA_DEDUP_WINDOW_SECONDS", "30"))
            if window_seconds is None
            else window_seconds
        )
        self.recent_entries: deque[RecentEntry] = deque()

    def register_or_dedup(
        self,
        *,
        store_id: str,
        camera_id: str,
        visitor_id: str,
        timestamp: float | datetime,
        embedding: Any | None,
    ) -> DedupDecision:
        """Return canonical visitor ID and whether this ENTRY is a duplicate."""
        if embedding is None:
            return DedupDecision(visitor_id, False, 0.0)
        now = _timestamp_seconds(timestamp)
        self._evict(now)
        query = normalize_embedding(embedding)
        best: RecentEntry | None = None
        best_score = 0.0
        for entry in self.recent_entries:
            if entry.store_id != store_id or entry.camera_id == camera_id:
                continue
            score = cosine_similarity(query, entry.embedding)
            if score > best_score:
                best = entry
                best_score = score
        if best is not None and best_score >= self.reid_threshold:
            return DedupDecision(best.visitor_id, True, round(best_score, 4))
        self.recent_entries.append(
            RecentEntry(store_id, camera_id, visitor_id, now, query)
        )
        return DedupDecision(visitor_id, False, round(best_score, 4))

    def _evict(self, current_time: float) -> None:
        cutoff = current_time - self.window_seconds
        while self.recent_entries and self.recent_entries[0].timestamp < cutoff:
            self.recent_entries.popleft()


class StaffGallery:
    """Small OSNet appearance gallery for staff matching."""

    def __init__(self, *, threshold: float | None = None) -> None:
        self.threshold = (
            float(os.getenv("STAFF_REID_THRESHOLD", "0.80"))
            if threshold is None
            else threshold
        )
        self.embeddings: list[Embedding] = []

    def register(self, embedding: Any | None) -> None:
        if embedding is not None:
            self.embeddings.append(normalize_embedding(embedding))

    def is_staff(self, embedding: Any | None) -> tuple[bool, float]:
        if embedding is None or not self.embeddings:
            return False, 0.0
        query = normalize_embedding(embedding)
        score = max(cosine_similarity(query, ref) for ref in self.embeddings)
        return score >= self.threshold, round(score, 4)

    @classmethod
    def from_directory(
        cls,
        gallery_dir: str | Path,
        extractor: "OSNetEmbeddingExtractor",
        *,
        threshold: float | None = None,
    ) -> "StaffGallery":
        gallery = cls(threshold=threshold)
        directory = Path(gallery_dir)
        if not directory.exists():
            return gallery
        for image_path in sorted(directory.glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            frame = extractor.read_image(image_path)
            if frame is None:
                continue
            height, width = frame.shape[:2]
            gallery.register(extractor.extract(frame, (0, 0, width, height)))
        return gallery


class OSNetEmbeddingExtractor:
    """Lazy OSNet-x0_25 embedding extractor.

    The heavy torchreid imports happen only when real video code asks for an
    embedding, so API tests and synthetic pipeline tests stay lightweight.
    """

    def __init__(self, *, use_gpu: bool = True, model_name: str = "osnet_x0_25") -> None:
        self.use_gpu = use_gpu
        self.model_name = model_name
        self._model: Any | None = None
        self._device: str | None = None

    def extract(self, frame: Any, bbox: tuple[float, float, float, float]) -> Embedding | None:
        """Extract a 512-D L2-normalised OSNet embedding from a BGR frame crop."""
        try:
            import cv2  # type: ignore
            import torch  # type: ignore
            import torch.nn.functional as F  # type: ignore
            from torchvision import transforms  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "Phase 4 Re-ID requires torch, torchvision, torchreid, and opencv-python."
            ) from exc

        model, device = self._load_model()
        x1, y1, x2, y2 = [int(v) for v in bbox]
        crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if crop is None or getattr(crop, "size", 0) == 0:
            return None
        crop = cv2.resize(crop, (128, 256))
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = transforms.ToTensor()(crop).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = model(tensor)
        return normalize_embedding(F.normalize(embedding, dim=1).cpu().numpy()[0])

    def read_image(self, image_path: str | Path) -> Any | None:
        try:
            import cv2  # type: ignore
        except Exception:
            return None
        return cv2.imread(str(image_path))

    def _load_model(self) -> tuple[Any, str]:
        if self._model is not None and self._device is not None:
            return self._model, self._device
        try:
            import torch  # type: ignore
            import torchreid  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "torchreid is not installed. Install requirements.txt before running Phase 4 Re-ID."
            ) from exc

        self._device = "cuda" if self.use_gpu and torch.cuda.is_available() else "cpu"
        # CHOICE: OSNet-x0_25 over larger variants for the RTX 4060 VRAM budget;
        # it gives Re-ID signal at low memory cost while YOLO owns most runtime.
        self._model = torchreid.models.build_model(
            name=self.model_name,
            num_classes=1000,
            pretrained=True,
        )
        self._model.eval()
        self._model.to(self._device)
        return self._model, self._device


class BasicTrajectoryTracker:
    """Simple IOU tracker fallback for deterministic tests and no-ID detections."""

    def __init__(self, iou_threshold: float = 0.3, max_missed_frames: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def update(self, detections: list[Detection]) -> list[Track]:
        matched: set[int] = set()
        updated: dict[int, Track] = {}

        for detection in detections:
            if detection.track_id is not None:
                track_id = detection.track_id
            else:
                track_id = self._best_match(detection.bbox, matched)
                if track_id is None:
                    track_id = self._next_id
                    self._next_id += 1

            matched.add(track_id)
            updated[track_id] = Track(
                track_id=track_id,
                bbox=detection.bbox,
                confidence=detection.confidence,
                is_staff=detection.is_staff,
            )

        for track_id, old in self._tracks.items():
            if track_id in matched:
                continue
            old.missed_frames += 1
            if old.missed_frames <= self.max_missed_frames:
                updated[track_id] = old

        self._tracks = updated
        return list(updated.values())

    def _best_match(self, bbox: BBox, already_matched: set[int]) -> int | None:
        best_id: int | None = None
        best_iou = 0.0
        for track_id, track in self._tracks.items():
            if track_id in already_matched:
                continue
            score = iou(bbox, track.bbox)
            if score > best_iou:
                best_iou = score
                best_id = track_id
        return best_id if best_iou >= self.iou_threshold else None
