"""Event construction and emission for the Phase 2 detection pipeline.

The pipeline emits the same locked schema accepted by ``POST /events/ingest``.
This module intentionally imports the app Pydantic model so schema drift is
detected immediately during local file emission and tests.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib import request

from app.models import EventIn


EVENT_BATCH_SIZE = 50


def utc_iso(ts: datetime) -> str:
    """Return a stable UTC ISO-8601 string with a trailing Z."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def build_event(
    *,
    store_id: str,
    camera_id: str,
    visitor_id: str,
    event_type: str,
    timestamp: datetime,
    confidence: float,
    zone_id: str | None = None,
    dwell_ms: int = 0,
    is_staff: bool = False,
    queue_depth: int | None = None,
    sku_zone: str | None = None,
    session_seq: int = 1,
) -> dict[str, Any]:
    """Build and validate one locked-schema event dict."""
    event = {
        "event_id": str(uuid.uuid4()),
        "store_id": store_id,
        "camera_id": camera_id,
        "visitor_id": visitor_id,
        "event_type": event_type,
        "timestamp": utc_iso(timestamp),
        "zone_id": zone_id,
        "dwell_ms": int(dwell_ms),
        "is_staff": bool(is_staff),
        "confidence": float(confidence),
        "metadata": {
            "queue_depth": queue_depth,
            "sku_zone": sku_zone,
            "session_seq": session_seq,
        },
    }
    return EventIn.model_validate(event).model_dump(mode="json")


def validate_event(event: dict[str, Any]) -> dict[str, Any]:
    """Validate a dict against the app's canonical event schema."""
    return EventIn.model_validate(event).model_dump(mode="json")


@dataclass
class JsonlEventSink:
    """Append events to a JSONL file, one object per line."""

    output_path: Path
    emitted: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: dict[str, Any]) -> None:
        validated = validate_event(event)
        self.emitted.append(validated)
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(validated, separators=(",", ":")) + "\n")

    def emit_many(self, events: Iterable[dict[str, Any]]) -> None:
        for event in events:
            self.emit(event)


@dataclass
class ApiEventSink:
    """Batch events and POST them to the ingestion API."""

    api_url: str
    batch_size: int = EVENT_BATCH_SIZE
    pending: list[dict[str, Any]] = field(default_factory=list)
    emitted: list[dict[str, Any]] = field(default_factory=list)

    def emit(self, event: dict[str, Any]) -> None:
        validated = validate_event(event)
        self.pending.append(validated)
        self.emitted.append(validated)
        if len(self.pending) >= self.batch_size:
            self.flush()

    def emit_many(self, events: Iterable[dict[str, Any]]) -> None:
        for event in events:
            self.emit(event)

    def flush(self) -> None:
        if not self.pending:
            return
        payload = json.dumps(self.pending).encode("utf-8")
        ingest_url = self.api_url.rstrip("/") + "/events/ingest"
        req = request.Request(
            ingest_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=30) as response:
            if response.status >= 300:
                body = response.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"API ingest failed with {response.status}: {body}")
        self.pending.clear()


def make_sink(
    *,
    emit_mode: str | None = None,
    output_path: str | Path = "outputs/events.jsonl",
    api_url: str | None = None,
):
    """Create the configured event sink for EMIT_MODE=file|api."""
    mode = (emit_mode or os.getenv("EMIT_MODE", "file")).lower()
    if mode == "api":
        return ApiEventSink(api_url or os.getenv("API_URL", "http://localhost:8000"))
    if mode != "file":
        raise ValueError(f"unsupported emit mode: {mode}")
    path = Path(output_path)
    if path.exists():
        path.unlink()
    return JsonlEventSink(path)
