"""Transport checks with no live broker or arbitrary sleep."""

import asyncio
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from drover.dashboard.app import DashboardConfig, SnapshotPublisher, create_app


async def test_api_is_read_only(tmp_path: Path) -> None:
    path = tmp_path / "missing.db"
    app = create_app(DashboardConfig(db_path=path))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.get("/api/snapshot")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["health"]["status"] == "unavailable"
        assert response.json()["schemaVersion"] == 1
        assert (await client.get("/healthz")).status_code == 200
        assert (await client.get("/readyz")).status_code == 503
        assert (await client.post("/api/snapshot", json={})).status_code == 405
    assert not path.exists()


async def test_cors_requires_explicit_origin(tmp_path: Path) -> None:
    app = create_app(DashboardConfig(db_path=tmp_path / "missing.db"))
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        allowed = await client.get("/api/snapshot", headers={"Origin": "http://localhost:4321"})
        assert allowed.headers["access-control-allow-origin"] == "http://localhost:4321"
        denied = await client.get("/api/snapshot", headers={"Origin": "https://untrusted.example"})
        assert "access-control-allow-origin" not in denied.headers


async def test_slow_client_gets_latest(tmp_path: Path) -> None:
    publisher = SnapshotPublisher(DashboardConfig(db_path=tmp_path / "missing.db"))
    await publisher.refresh()
    events = publisher.events()
    first = await anext(events)
    assert first["id"] == "1"
    await publisher.refresh()
    await publisher.refresh()
    latest = await anext(events)
    assert latest["id"] == "3"
    await events.aclose()


async def test_waiting_client_cancels_cleanly(tmp_path: Path) -> None:
    publisher = SnapshotPublisher(DashboardConfig(db_path=tmp_path / "missing.db"))
    await publisher.refresh()
    events = publisher.events()
    await anext(events)
    pending = asyncio.create_task(anext(events))
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await events.aclose()


@pytest.mark.parametrize("interval", [0, -1, float("inf"), float("nan")])
def test_invalid_intervals_rejected(tmp_path: Path, interval: float) -> None:
    with pytest.raises(ValueError):
        DashboardConfig(db_path=tmp_path / "core.db", refresh_seconds=interval)
