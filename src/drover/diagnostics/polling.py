"""Sanitized measurements of the production ingestion polling schedule.

Source timestamp ages are observations of broker data_time, whose semantics are
unverified; they are not feed latency. Market hours are not verified by this probe.
"""

import asyncio
import json
import logging
import math
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Generator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from drover.broker.base import BrokerAdapter, BrokerApiError, ToolNotAllowedError
from drover.broker.moomoo_mcp import McpToolCaller
from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS, IngestionConfig, Ingestor
from drover.core.models import Bar, Fill, Quote
from drover.core.store import StateStore

READ_ONLY_TOOLS = frozenset(
    {
        "sim_trade_account_list",
        "sim_trade_cash_info",
        "sim_trade_position_list",
        "sim_trade_history_order_list",
        "quote_stock_quote",
        "quote_cur_kline",
    }
)


def utc_now() -> datetime:
    return datetime.now(UTC)


class Metric(BaseModel):
    """Only timing, tool names, public symbols and error classes leave memory."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal[
        "startup_start",
        "startup_end",
        "run_start",
        "run_end",
        "tool",
        "account",
        "quotes",
        "bars",
        "quote",
        "missing",
    ]
    at: datetime
    phase: Literal["startup", "polling"] = "polling"
    status: Literal["ok", "error", "cancelled"] = "ok"
    tool: str | None = None
    symbol: str | None = None
    error_class: str | None = None
    duration_s: float | None = None
    start_gap_s: float | None = None
    receipt_gap_s: float | None = None
    source_at: datetime | None = None
    source_age_s: float | None = None
    peak_source_age_s: float | None = None
    repeated: bool = False
    regressed: bool = False
    future: bool = False


class Measurements:
    """Flush each event so an interrupted run can be summarized independently."""

    def __init__(
        self,
        path: Path,
        clock: Callable[[], datetime] = utc_now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._file = path.open("x", encoding="utf-8")
        self.clock = clock
        self.monotonic = monotonic
        self.phase: Literal["startup", "polling"] = "startup"
        self._starts: dict[str, float] = {}
        self._receipts: dict[str, float] = {}
        self._quotes: dict[str, tuple[float, datetime]] = {}

    def write(self, metric: Metric) -> None:
        self._file.write(metric.model_dump_json() + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    @contextmanager
    def operation(
        self,
        kind: Literal["tool", "account", "quotes", "bars", "startup_end"],
        *,
        tool: str | None = None,
    ) -> Generator[None]:
        started = self.monotonic()
        key = f"{self.phase}:{kind}:{tool or ''}"
        previous_start = self._starts.get(key)
        self._starts[key] = started
        status: Literal["ok", "error", "cancelled"] = "ok"
        error_class = None
        try:
            yield
        except BaseException as err:
            # Cleanup must also record cancellation, then preserve the original exception.
            status = "cancelled" if isinstance(err, asyncio.CancelledError) else "error"
            error_class = type(err).__name__
            raise
        finally:
            finished = self.monotonic()
            previous_receipt = self._receipts.get(key)
            gap = None
            if status == "ok":
                if previous_receipt is not None:
                    gap = finished - previous_receipt
                self._receipts[key] = finished
            self.write(
                Metric(
                    kind=kind,
                    at=self.clock(),
                    phase=self.phase,
                    status=status,
                    tool=tool,
                    error_class=error_class,
                    duration_s=finished - started,
                    start_gap_s=None if previous_start is None else started - previous_start,
                    receipt_gap_s=gap,
                )
            )

    def quotes(self, requested: Collection[str], quotes: Collection[Quote]) -> None:
        received = self.monotonic()
        at = self.clock()
        returned = {quote.symbol for quote in quotes}
        for symbol in sorted(set(requested) - returned):
            self.write(Metric(kind="missing", at=at, symbol=symbol))
        for quote in quotes:
            prior = self._quotes.get(quote.symbol)
            self.write(
                Metric(
                    kind="quote",
                    at=at,
                    symbol=quote.symbol,
                    source_at=quote.ts,
                    source_age_s=(at - quote.ts).total_seconds(),
                    receipt_gap_s=None if prior is None else received - prior[0],
                    peak_source_age_s=None if prior is None else (at - prior[1]).total_seconds(),
                    repeated=prior is not None and quote.ts == prior[1],
                    regressed=prior is not None and quote.ts < prior[1],
                    future=quote.ts > at,
                )
            )
            self._quotes[quote.symbol] = (received, quote.ts)


class ReadOnlyMeasuredCaller:
    """Reject all tools except this probe's six reads before reaching the transport."""

    def __init__(self, inner: McpToolCaller, measurements: Measurements) -> None:
        self._inner = inner
        self._measurements = measurements

    async def call(self, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
        if tool not in READ_ONLY_TOOLS:
            raise ToolNotAllowedError("polling probe permits read-only tools only")
        with self._measurements.operation("tool", tool=tool):
            payload = await self._inner.call(tool, args)
            if payload.get("ret_code") != 0:
                # Do not copy broker messages, account values or payloads into metrics.
                raise BrokerApiError(tool, None, "read-only measurement call failed")
            return payload


class MeasuredIngestor(Ingestor):
    """Instrument completed polls while inheriting production tick/run scheduling."""

    def __init__(
        self,
        broker: BrokerAdapter,
        store: StateStore,
        watchlist: Collection[str],
        measurements: Measurements,
        *,
        regime_symbols: Collection[str] | None = None,
    ) -> None:
        super().__init__(
            broker,
            store,
            watchlist,
            IngestionConfig(),
            clock=measurements.clock,
            regime_symbols=DEFAULT_REGIME_SYMBOLS if regime_symbols is None else regime_symbols,
        )
        self._measurements = measurements

    async def poll_account(self, lookback: timedelta = timedelta(hours=1)) -> list[Fill]:
        with self._measurements.operation("account"):
            return await super().poll_account(lookback)

    async def poll_quotes(self) -> list[Quote]:
        with self._measurements.operation("quotes"):
            tracked = self.symbols()
            quotes = await self._broker.get_quotes(tracked) if tracked else []
            self._measurements.quotes(tracked, quotes)
            await asyncio.to_thread(
                self._store.upsert_quotes, quotes, received_at=self._measurements.clock()
            )
            return quotes

    async def poll_bars(self) -> list[Bar]:
        with self._measurements.operation("bars"):
            return await super().poll_bars()


def distribution(values: list[float]) -> dict[str, float | int | None]:
    """Return nearest-rank percentiles (no interpolation), with explicit sample counts."""
    ordered = sorted(values)
    return {
        "count": len(ordered),
        **{
            label: ordered[max(0, math.ceil(fraction * len(ordered)) - 1)] if ordered else None
            for label, fraction in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))
        },
    }


def _read_metrics(path: Path) -> tuple[list[Metric], bool]:
    """Read the validated metric boundary, allowing an abruptly truncated final write."""
    events: list[Metric] = []
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    ignored_tail = False
    for index, line in enumerate(lines):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not line.endswith("\n"):
                ignored_tail = True
                break
            raise
        events.append(Metric.model_validate(payload))
    return events, ignored_tail


def _summarize_group(samples: list[Metric]) -> dict[str, object]:
    """Aggregate timing distributions and anomaly counters for one metric identity."""
    return {
        "count": len(samples),
        "status_counts": dict(Counter(sample.status for sample in samples)),
        "error_classes": dict(Counter(s.error_class for s in samples if s.error_class)),
        "repeated": sum(s.repeated for s in samples),
        "regressed": sum(s.regressed for s in samples),
        "future": sum(s.future for s in samples),
        "success_duration_s": distribution(
            [s.duration_s for s in samples if s.status == "ok" and s.duration_s is not None]
        ),
        "failure_duration_s": distribution(
            [s.duration_s for s in samples if s.status == "error" and s.duration_s is not None]
        ),
        "cancelled_duration_s": distribution(
            [s.duration_s for s in samples if s.status == "cancelled" and s.duration_s is not None]
        ),
        **{
            field: distribution(
                [value for s in samples if (value := getattr(s, field)) is not None]
            )
            for field in ("start_gap_s", "receipt_gap_s", "source_age_s", "peak_source_age_s")
        },
    }


def summarize(path: Path) -> dict[str, object]:
    """Rebuild a summary from flushed JSONL without reconnecting to the broker."""
    events, ignored_tail = _read_metrics(path)
    groups: dict[str, list[Metric]] = defaultdict(list)
    for event in events:
        if event.kind not in ("startup_start", "startup_end", "run_start", "run_end"):
            groups[f"{event.phase}:{event.kind}:{event.tool or event.symbol or 'all'}"].append(
                event
            )
    results = {group: _summarize_group(samples) for group, samples in sorted(groups.items())}
    starts = [e for e in events if e.kind == "run_start"]
    ends = [e for e in events if e.kind == "run_end"]
    startup_starts = [e for e in events if e.kind == "startup_start"]
    startup_ends = [e for e in events if e.kind == "startup_end"]
    termination = ends[-1].status if ends else "interrupted_without_final_record"
    if not starts and startup_ends and startup_ends[-1].status != "ok":
        termination = f"startup_{startup_ends[-1].status}"
    return {
        "startup_started_at": startup_starts[0].at.isoformat() if startup_starts else None,
        "startup_ended_at": startup_ends[-1].at.isoformat() if startup_ends else None,
        "startup_status": startup_ends[-1].status if startup_ends else None,
        "startup_error_class": startup_ends[-1].error_class if startup_ends else None,
        "startup_elapsed_s": startup_ends[-1].duration_s if startup_ends else None,
        "market_hours": "unverified",
        "source_timestamp_semantics": "unverified; source age is not feed latency",
        "scope": "production tick/run scheduling, 5s quotes, 15s account, normal 15m bars; "
        "temporary state; no rebuild or historical/daily backfill",
        "peak_source_age_s": "age of the prior received source timestamp at the next receipt; "
        "unobserved tail after the final receipt is excluded",
        "percentiles": "nearest rank; seconds",
        "started_at": starts[0].at.isoformat() if starts else None,
        "ended_at": ends[-1].at.isoformat() if ends else None,
        "elapsed_s": ends[-1].duration_s if ends else None,
        "termination": termination,
        "ignored_incomplete_tail": ignored_tail,
        "metrics": results,
    }


def write_summary(output: Path) -> dict[str, object]:
    summary = summarize(output / "metrics.jsonl")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


async def run_measurement(
    broker: BrokerAdapter,
    measurements: Measurements,
    *,
    seconds: float = 300,
    watchlist: Collection[str] = ("US.AAPL", "US.SPY"),
) -> None:
    """Bound even in-flight polls, preserving cancellation and measuring final cleanup.

    The caller owns Measurements and account verification. Logging is suppressed for
    this standalone probe because ingestion logs can contain account details.
    """
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive")
    measurements.phase = "polling"
    measurements.write(Metric(kind="run_start", at=measurements.clock()))
    started = measurements.monotonic()
    status: Literal["ok", "error", "cancelled"] = "ok"
    error_class = None
    try:
        with suppress_probe_logs(), TemporaryDirectory(prefix="drover-polling-") as temporary:
            store = StateStore(Path(temporary) / "state.db")
            deadline = asyncio.timeout(seconds)
            try:
                ingestor = MeasuredIngestor(broker, store, watchlist, measurements)
                async with deadline:
                    await ingestor.run(asyncio.Event())
            except TimeoutError:
                if not deadline.expired():
                    raise
            finally:
                store.close()
    except BaseException as err:
        status = "cancelled" if isinstance(err, asyncio.CancelledError) else "error"
        error_class = type(err).__name__
        raise
    finally:
        measurements.write(
            Metric(
                kind="run_end",
                at=measurements.clock(),
                status=status,
                error_class=error_class,
                duration_s=measurements.monotonic() - started,
            )
        )


@contextmanager
def suppress_probe_logs() -> Generator[None]:
    """Keep underlying exceptions and fill/order details out of standalone probe logs."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        yield
    finally:
        logging.disable(previous)
