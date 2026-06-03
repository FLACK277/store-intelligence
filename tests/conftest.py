"""
Shared test fixtures — in-memory SQLite async engine + FastAPI test client.
"""

from __future__ import annotations

# PROMPT: "Create shared pytest fixtures for FastAPI endpoint tests using an
# in-memory async SQLite database instead of PostgreSQL or Docker."
# CHANGES MADE: Used ASGITransport for direct app calls, wired app.state to the
# test engine/session factory, and isolated each test with fresh schema setup.

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from app.models import Base, get_session_factory


@pytest_asyncio.fixture
async def engine():
    """In-memory SQLite async engine for deterministic tests."""
    eng = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
    )
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    await eng.dispose()


@pytest_asyncio.fixture
async def session_factory(engine):
    """Async session factory bound to the test engine."""
    return sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


@pytest_asyncio.fixture
async def db_session(session_factory):
    async with session_factory() as session:
        yield session


@pytest_asyncio.fixture
async def client(engine, session_factory):
    """
    FastAPI test client with overridden DB engine.
    Uses in-memory SQLite so no external DB required.
    """
    import time
    from app.main import app

    # Override app state to use test engine
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.start_time = time.time()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
