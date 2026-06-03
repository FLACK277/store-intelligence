"""Small web dashboard for Store Intelligence."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse


API_BASE = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
REFRESH_INTERVAL = int(os.getenv("DASHBOARD_REFRESH_SECONDS", "5"))
INDEX_PATH = Path(__file__).with_name("index.html")

app = FastAPI(title="Store Intelligence Dashboard")


async def _get_json(client: httpx.AsyncClient, path: str) -> dict[str, Any]:
    response = await client.get(f"{API_BASE}{path}")
    response.raise_for_status()
    return response.json()


async def _snapshot(store_id: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=10) as client:
        metrics = await _get_json(client, f"/stores/{store_id}/metrics")
        funnel = await _get_json(client, f"/stores/{store_id}/funnel")
        heatmap = await _get_json(client, f"/stores/{store_id}/heatmap")
        anomalies = await _get_json(client, f"/stores/{store_id}/anomalies")
        health = await _get_json(client, "/health")
    return {
        "metrics": metrics,
        "funnel": funnel,
        "heatmap": heatmap,
        "anomalies": anomalies,
        "health": health,
    }


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return INDEX_PATH.read_text(encoding="utf-8")


@app.get("/dashboard/api/{store_id}")
async def dashboard_api(store_id: str) -> dict[str, Any]:
    try:
        return await _snapshot(store_id)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/dashboard/stream/{store_id}")
async def stream_metrics(store_id: str) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        while True:
            try:
                payload = await _snapshot(store_id)
            except httpx.HTTPError as exc:
                payload = {"error": str(exc)}
            yield f"data: {json.dumps(payload)}\n\n"
            import asyncio

            await asyncio.sleep(REFRESH_INTERVAL)

    return StreamingResponse(events(), media_type="text/event-stream")
