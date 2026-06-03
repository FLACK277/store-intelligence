"""Shared DB helpers for analytics endpoints."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Optional, Tuple


def parse_timestamp(ts) -> Optional[datetime]:
    """Normalize DB timestamp values (datetime or ISO string) to UTC-aware datetime."""
    if ts is None:
        return None
    if isinstance(ts, str):
        normalized = ts.replace("Z", "+00:00")
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def today_window() -> Tuple[datetime, datetime]:
    """UTC midnight today through start of tomorrow."""
    now = datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)
    return start, end
