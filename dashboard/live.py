"""Live terminal dashboard for store metrics."""

from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx
from textual.app import App, ComposeResult
from textual.widgets import DataTable, Footer, Header, Static


API_BASE = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
STORES = [
    store.strip()
    for store in os.getenv("DASHBOARD_STORES", "STORE_BLR_002").split(",")
    if store.strip()
]
REFRESH_INTERVAL = int(os.getenv("DASHBOARD_REFRESH_SECONDS", "5"))


class StoreDashboard(App):
    """Poll the API and render one live row per store."""

    CSS = """
    Screen {
        layout: vertical;
    }
    #status {
        padding: 1;
    }
    DataTable {
        height: 1fr;
    }
    """

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("Connecting to Store Intelligence API...", id="status")
        yield DataTable(id="stores")
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#stores", DataTable)
        table.add_columns(
            "Store",
            "Visitors",
            "Conversion",
            "Queue",
            "Abandonment",
            "Last Anomaly",
            "Feed",
        )
        self.set_interval(REFRESH_INTERVAL, self.refresh_metrics)
        await self.refresh_metrics()

    async def refresh_metrics(self) -> None:
        rows: list[list[str]] = []
        status = self.query_one("#status", Static)
        async with httpx.AsyncClient(timeout=10) as client:
            for store_id in STORES:
                try:
                    metrics = await self._get_json(client, f"/stores/{store_id}/metrics")
                    anomalies = await self._get_json(client, f"/stores/{store_id}/anomalies")
                    health = await self._get_json(client, "/health")
                except httpx.HTTPError as exc:
                    rows.append([store_id, "-", "-", "-", "-", str(exc), "API ERROR"])
                    continue

                latest_anomaly = "NONE"
                active = anomalies.get("anomalies", [])
                if active:
                    latest = active[0]
                    latest_anomaly = f"{latest.get('severity', '-')}: {latest.get('type', '-')}"

                stale_feeds = set(health.get("stale_feeds", []))
                rows.append(
                    [
                        store_id,
                        str(metrics.get("unique_visitors", 0)),
                        f"{metrics.get('conversion_rate', 0.0) * 100:.1f}%",
                        str(metrics.get("queue_depth_current", 0)),
                        f"{metrics.get('abandonment_rate', 0.0) * 100:.1f}%",
                        latest_anomaly,
                        "STALE FEED" if store_id in stale_feeds else "LIVE",
                    ]
                )

        table = self.query_one("#stores", DataTable)
        table.clear()
        for row in rows:
            table.add_row(*row)
        status.update(f"API: {API_BASE} | refresh: {REFRESH_INTERVAL}s")

    async def _get_json(self, client: httpx.AsyncClient, path: str) -> dict[str, Any]:
        response = await client.get(f"{API_BASE}{path}")
        response.raise_for_status()
        return response.json()


async def smoke_check() -> None:
    """Small non-interactive check used by CI or local verification."""
    async with httpx.AsyncClient(timeout=10) as client:
        await client.get(f"{API_BASE}/health")


if __name__ == "__main__":
    try:
        StoreDashboard().run()
    except KeyboardInterrupt:
        asyncio.run(smoke_check())
