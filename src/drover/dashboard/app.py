"""Read-only HTTP and SSE transport for a single local core database."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from drover.dashboard.snapshot import TerminalSnapshot, read_snapshot
from drover.risk.config import DEFAULT_RISK_CONFIG


@dataclass(frozen=True)
class DashboardConfig:
    """Local database and bounded publication settings."""

    db_path: Path
    refresh_seconds: float = 2.0
    allowed_origins: tuple[str, ...] = ("http://localhost:4321", "http://127.0.0.1:4321")
    # Match the trading freshness gate so the terminal turns stale when risk increases stop.
    quote_stale_seconds: float = DEFAULT_RISK_CONFIG.max_quote_age_s
    account_stale_seconds: float = DEFAULT_RISK_CONFIG.max_account_age_s
    core_stale_seconds: float = 150.0

    def __post_init__(self) -> None:
        for value in (
            self.refresh_seconds,
            self.quote_stale_seconds,
            self.account_stale_seconds,
            self.core_stale_seconds,
        ):
            if not 0 < value <= 3600:
                raise ValueError("Dashboard intervals must be between 0 and 3600 seconds")
        if "*" in self.allowed_origins:
            raise ValueError("Dashboard origins must be explicit")


class SnapshotPublisher:
    """Publish one immutable snapshot to all clients without per-client queues."""

    def __init__(
        self,
        config: DashboardConfig,
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.config = config
        self.clock = clock
        self.stream_id = str(uuid4())
        self.sequence = 0
        self.latest: TerminalSnapshot | None = None
        self.changed = asyncio.Condition()

    async def refresh(self) -> None:
        snapshot = await asyncio.to_thread(
            read_snapshot,
            self.config.db_path,
            at=self.clock(),
            stream_id=self.stream_id,
            sequence=self.sequence + 1,
            quote_stale_seconds=self.config.quote_stale_seconds,
            account_stale_seconds=self.config.account_stale_seconds,
            core_stale_seconds=self.config.core_stale_seconds,
        )
        async with self.changed:
            self.latest = snapshot
            self.sequence += 1
            self.changed.notify_all()

    async def run(self) -> None:
        while True:
            await asyncio.sleep(self.config.refresh_seconds)
            await self.refresh()

    async def events(self) -> AsyncGenerator[dict[str, str]]:
        sequence = -1
        while True:
            async with self.changed:
                await self.changed.wait_for(
                    lambda previous=sequence: self.latest is not None and self.sequence != previous
                )
                snapshot = self.latest
                sequence = self.sequence
            if snapshot is not None:
                # Full replacement snapshots make reconnect independent of Last-Event-ID.
                yield {"data": snapshot.model_dump_json(by_alias=True), "id": str(sequence)}


def create_app(config: DashboardConfig) -> FastAPI:
    """Create a credential-free dashboard service; the core remains the only writer."""
    publisher = SnapshotPublisher(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        await publisher.refresh()
        task = asyncio.create_task(publisher.run(), name="dashboard-snapshots")
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="Drover read-only dashboard", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.allowed_origins),
        allow_methods=["GET"],
        allow_headers=[],
    )

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready() -> JSONResponse:
        snapshot = publisher.latest
        is_ready = (
            snapshot is not None
            and snapshot.health.status == "live"
            and (publisher.clock() - snapshot.generated_at).total_seconds()
            <= config.refresh_seconds * 3
        )
        return JSONResponse(
            {"status": "ready" if is_ready else "degraded"},
            status_code=200 if is_ready else 503,
        )

    @app.get("/api/snapshot", response_model=TerminalSnapshot)
    async def snapshot() -> JSONResponse:
        current = publisher.latest
        if current is None:
            return JSONResponse({"detail": "Snapshot publisher is starting"}, status_code=503)
        return JSONResponse(
            current.model_dump(mode="json", by_alias=True),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/stream")
    async def stream() -> EventSourceResponse:
        return EventSourceResponse(
            publisher.events(),
            ping=10,
            send_timeout=10,
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    return app
