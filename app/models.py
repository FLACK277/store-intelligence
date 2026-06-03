"""
Pydantic schemas (request/response) + SQLAlchemy ORM models + async DB engine.

This module is the single source of truth for:
  - The LOCKED event schema (EventIn)
  - Database table definitions (Event, PosTransaction)
  - Async engine/session factory
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID, JSONB
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy import JSON


# ---------------------------------------------------------------------------
# SQLAlchemy base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Event type enum (locked — 8 valid types)
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ZONE_DWELL = "ZONE_DWELL"
    BILLING_QUEUE_JOIN = "BILLING_QUEUE_JOIN"
    BILLING_QUEUE_ABANDON = "BILLING_QUEUE_ABANDON"
    REENTRY = "REENTRY"


# ---------------------------------------------------------------------------
# Pydantic schemas — request
# ---------------------------------------------------------------------------

class EventMetadata(BaseModel):
    """Optional nested metadata bag."""
    queue_depth: Optional[int] = None
    sku_zone: Optional[str] = None
    session_seq: int = Field(..., ge=1)


class EventIn(BaseModel):
    """
    Locked event schema — pipeline must emit exactly this shape.
    Used for Pydantic validation on POST /events/ingest.
    """
    event_id: str = Field(..., description="UUID v4 string — globally unique")
    store_id: str = Field(..., min_length=1)
    camera_id: str = Field(..., min_length=1)
    visitor_id: str = Field(..., min_length=1)
    event_type: EventType
    timestamp: datetime
    zone_id: Optional[str] = None
    dwell_ms: int = Field(default=0, ge=0)
    is_staff: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    metadata: Optional[EventMetadata] = None

    @field_validator("event_id")
    @classmethod
    def validate_uuid(cls, v: str) -> str:
        """Ensure event_id is a valid UUID."""
        try:
            uuid.UUID(v, version=4)
        except ValueError:
            raise ValueError(f"event_id must be a valid UUID v4, got: {v}")
        return v

    @field_validator("visitor_id")
    @classmethod
    def validate_visitor_id(cls, v: str) -> str:
        """Ensure visitor_id follows the locked VIS_xxxxxx session format."""
        if not v.startswith("VIS_") or len(v) <= 4:
            raise ValueError("visitor_id must start with VIS_ and include a session suffix")
        suffix = v[4:]
        if not all(ch.isalnum() or ch in "_-" for ch in suffix):
            raise ValueError("visitor_id suffix may contain only letters, numbers, underscore, or dash")
        return v

    @model_validator(mode="after")
    def validate_event_shape(self):
        """Enforce event-type-specific locked-schema rules."""
        zone_events = {
            EventType.ZONE_ENTER,
            EventType.ZONE_EXIT,
            EventType.ZONE_DWELL,
            EventType.BILLING_QUEUE_JOIN,
            EventType.BILLING_QUEUE_ABANDON,
        }
        instant_events = {
            EventType.ENTRY,
            EventType.EXIT,
            EventType.ZONE_ENTER,
            EventType.ZONE_EXIT,
            EventType.BILLING_QUEUE_JOIN,
            EventType.BILLING_QUEUE_ABANDON,
            EventType.REENTRY,
        }

        if self.event_type in zone_events and not self.zone_id:
            raise ValueError(f"zone_id is required for {self.event_type.value}")
        if self.event_type in {EventType.ENTRY, EventType.EXIT, EventType.REENTRY} and self.zone_id is not None:
            raise ValueError(f"zone_id must be null for {self.event_type.value}")
        if self.event_type in instant_events and self.dwell_ms != 0:
            raise ValueError(f"dwell_ms must be 0 for {self.event_type.value}")
        if self.event_type == EventType.ZONE_DWELL and self.dwell_ms <= 0:
            raise ValueError("ZONE_DWELL requires positive dwell_ms")
        if self.event_type == EventType.BILLING_QUEUE_JOIN:
            if self.zone_id != "BILLING":
                raise ValueError("BILLING_QUEUE_JOIN requires zone_id='BILLING'")
            if self.metadata is None or self.metadata.queue_depth is None:
                raise ValueError("BILLING_QUEUE_JOIN requires metadata.queue_depth")
        if self.metadata is None:
            raise ValueError("metadata with session_seq is required")
        return self


# ---------------------------------------------------------------------------
# Pydantic schemas — response
# ---------------------------------------------------------------------------

class IngestError(BaseModel):
    index: int
    event_id: Optional[str] = None
    reason: str


class IngestResponse(BaseModel):
    accepted: int
    rejected: int
    errors: list[IngestError]


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded" | "down"
    db_status: str  # "connected" | "unreachable"
    uptime_seconds: int
    last_event_per_store: dict[str, str]
    stale_feeds: list[str]


class ErrorResponse(BaseModel):
    error: str
    detail: str
    trace_id: Optional[str] = None


# ---------------------------------------------------------------------------
# SQLAlchemy ORM models
# ---------------------------------------------------------------------------

class Event(Base):
    """Core events table — every detected store event lands here."""
    __tablename__ = "events"

    event_id = Column(String, primary_key=True)
    store_id = Column(Text, nullable=False)
    camera_id = Column(Text, nullable=False)
    visitor_id = Column(Text, nullable=False)
    event_type = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    zone_id = Column(Text, nullable=True)
    dwell_ms = Column(Integer, nullable=False, default=0)
    is_staff = Column(Boolean, nullable=False, default=False)
    confidence = Column(Float, nullable=False)
    metadata_ = Column("metadata", JSON, nullable=True)
    ingested_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        Index("idx_events_store_ts", "store_id", "timestamp"),
        Index("idx_events_visitor", "visitor_id"),
        Index("idx_events_type", "event_type"),
        Index("idx_events_store_type", "store_id", "event_type"),
        Index("idx_events_zone", "store_id", "zone_id"),
    )


class PosTransaction(Base):
    """POS transactions — loaded from CSV in Phase 3."""
    __tablename__ = "pos_transactions"

    transaction_id = Column(String, primary_key=True)
    store_id = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    basket_value = Column(Numeric(12, 2), nullable=False)

    __table_args__ = (
        Index("idx_pos_store_ts", "store_id", "timestamp"),
    )


# ---------------------------------------------------------------------------
# Async database engine + session factory
# ---------------------------------------------------------------------------

def _build_database_url() -> str:
    """
    Resolve database URL from environment.
    DB_BACKEND=sqlite  → async sqlite (great for tests / local dev)
    DB_BACKEND=postgres (default) → asyncpg PostgreSQL
    """
    backend = os.getenv("DB_BACKEND", "postgres").lower()
    if backend == "sqlite":
        db_path = os.getenv("SQLITE_PATH", "store_intelligence.db")
        return f"sqlite+aiosqlite:///{db_path}"
    # Default: PostgreSQL via asyncpg
    return os.getenv(
        "DATABASE_URL",
        "postgresql+asyncpg://store:store@db:5432/storedb",
    )


def get_engine(url: str | None = None):
    """Create an async SQLAlchemy engine."""
    db_url = url or _build_database_url()
    # For SQLite we need check_same_thread=False
    connect_args = {}
    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_async_engine(
        db_url,
        echo=False,
        connect_args=connect_args if connect_args else {},
    )


def get_session_factory(engine):
    """Create an async session factory bound to the given engine."""
    return sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
