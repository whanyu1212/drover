import asyncio
import importlib.util
import json
import logging
from collections.abc import Generator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from drover.broker.base import AccountMismatchError, BrokerApiError, ToolNotAllowedError
from drover.broker.fake import FakeBroker
from drover.broker.moomoo import MoomooBroker
from drover.broker.moomoo_auth import MoomooAuthError
from drover.core.models import Bar, BarInterval, CashBalance, Order, Position, Quote
from drover.core.store import StateStore
from drover.diagnostics.polling import (
    MeasuredIngestor,
    Measurements,
    Metric,
    ReadOnlyMeasuredCaller,
    distribution,
    run_measurement,
    summarize,
    suppress_probe_logs,
    write_summary,
)

T0 = datetime(2026, 11, 17, 7, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.elapsed = 0.0

    def now(self) -> datetime:
        return T0 + timedelta(seconds=self.elapsed)

    def advance(self, seconds: float) -> None:
        self.elapsed += seconds

    def monotonic(self) -> float:
        return self.elapsed


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def measurements(tmp_path: Path, clock: Clock) -> Generator[Measurements]:
    recorder = Measurements(tmp_path / "metrics.jsonl", clock.now, clock.monotonic)
    recorder.phase = "polling"
    yield recorder
    recorder.close()


def records(tmp_path: Path) -> list[Metric]:
    return [
        Metric.model_validate_json(line)
        for line in (tmp_path / "metrics.jsonl").read_text().splitlines()
    ]


def quote(source: datetime = T0, symbol: str = "US.AAPL") -> Quote:
    return Quote(
        symbol=symbol,
        last_price=100,
        prev_close=99,
        open=99,
        high=101,
        low=98,
        volume=100,
        ts=source,
    )


class Caller:
    def __init__(self, clock: Clock, *, reject: bool = False) -> None:
        self.clock = clock
        self.called: list[str] = []
        self.reject = reject

    async def call(self, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
        self.called.append(tool)
        self.clock.advance(0.25)
        return {"ret_code": 9 if self.reject else 0, "ret_msg": "SECRET", "data": "SECRET"}


@pytest.mark.parametrize(
    "tool",
    ["sim_trade_input_order", "sim_trade_cancel_order", "trading_input_order", "quote_unlisted"],
)
async def test_rejects_nonread_tools(
    measurements: Measurements, clock: Clock, tool: str, tmp_path: Path
) -> None:
    caller = Caller(clock)
    guarded = ReadOnlyMeasuredCaller(caller, measurements)
    with pytest.raises(ToolNotAllowedError):
        await guarded.call(tool, {"acc_id": "SECRET"})
    assert caller.called == []
    assert records(tmp_path) == []


@pytest.mark.parametrize("reject", [False, True])
async def test_tool_timing_sanitized(
    measurements: Measurements, clock: Clock, tmp_path: Path, reject: bool
) -> None:
    guarded = ReadOnlyMeasuredCaller(Caller(clock, reject=reject), measurements)
    if reject:
        with pytest.raises(BrokerApiError):
            await guarded.call("quote_stock_quote", {"code_list": ["US.AAPL"]})
    else:
        result = await guarded.call("quote_stock_quote", {"code_list": ["US.AAPL"]})
        assert result["ret_code"] == 0
    (event,) = records(tmp_path)
    assert event.duration_s == 0.25
    assert event.status == ("error" if reject else "ok")
    assert "SECRET" not in (tmp_path / "metrics.jsonl").read_text()


def test_quote_gaps_and_anomalies(measurements: Measurements, clock: Clock, tmp_path: Path) -> None:
    requested = ["US.AAPL", "US.MSFT"]
    measurements.quotes(requested, [quote(T0 - timedelta(seconds=2))])
    clock.advance(5)
    measurements.quotes(requested, [])
    clock.advance(5)
    measurements.quotes(requested, [quote(T0 - timedelta(seconds=2))])
    clock.advance(5)
    measurements.quotes(requested, [quote(T0 - timedelta(seconds=3))])
    clock.advance(5)
    measurements.quotes(requested, [quote(T0 + timedelta(seconds=21))])
    samples = [e for e in records(tmp_path) if e.kind == "quote"]
    assert [e.receipt_gap_s for e in samples] == [None, 10, 5, 5]
    assert [e.source_age_s for e in samples] == [2, 12, 18, -1]
    assert [e.peak_source_age_s for e in samples] == [None, 12, 17, 23]
    assert [e.repeated for e in samples] == [False, True, False, False]
    assert [e.regressed for e in samples] == [False, False, True, False]
    assert [e.future for e in samples] == [False, False, False, True]
    assert [e.symbol for e in records(tmp_path) if e.kind == "missing"].count("US.MSFT") == 5
    assert [e.symbol for e in records(tmp_path) if e.kind == "missing"].count("US.AAPL") == 1


class PollBroker(FakeBroker):
    def __init__(self, clock: Clock) -> None:
        super().__init__(clock=clock.now)
        self.clock = clock
        self.fail_cash = False
        self.calls: list[str] = []
        self.set_quote(quote())

    async def list_orders(self, since: datetime) -> list[Order]:
        self.calls.append("orders")
        self.clock.advance(1)
        return await super().list_orders(since)

    async def get_positions(self) -> list[Position]:
        self.calls.append("positions")
        self.clock.advance(1)
        return await super().get_positions()

    async def get_cash(self) -> CashBalance:
        self.calls.append("cash")
        self.clock.advance(1)
        if self.fail_cash:
            raise BrokerApiError("sim_trade_cash_info", 9, "SECRET account/order")
        return await super().get_cash()

    async def get_quotes(self, symbols: Sequence[str]) -> list[Quote]:
        self.calls.append("quotes")
        self.clock.advance(1)
        return await super().get_quotes(symbols)

    async def get_bars(self, symbol: str, interval: BarInterval, count: int) -> list[Bar]:
        self.calls.append("bars")
        self.clock.advance(1)
        return await super().get_bars(symbol, interval, count)


async def test_complete_account_refresh(
    measurements: Measurements, clock: Clock, tmp_path: Path
) -> None:
    broker = PollBroker(clock)
    store = StateStore(tmp_path / "test.db")
    ingestor = MeasuredIngestor(broker, store, ["US.AAPL"], measurements, regime_symbols=())
    try:
        await ingestor.poll_account()
        clock.advance(12)
        broker.fail_cash = True
        with pytest.raises(BrokerApiError):
            await ingestor.poll_account()
        assert store.last_order_sync() == T0 + timedelta(seconds=3)
        clock.advance(12)
        broker.fail_cash = False
        await ingestor.poll_account()
        assert store.last_order_sync() == T0 + timedelta(seconds=33)
    finally:
        store.close()
    samples = [e for e in records(tmp_path) if e.kind == "account"]
    assert [e.duration_s for e in samples] == [3, 3, 3]
    assert [e.status for e in samples] == ["ok", "error", "ok"]
    assert [e.start_gap_s for e in samples] == [None, 15, 15]
    assert [e.receipt_gap_s for e in samples] == [None, None, 30]
    assert samples[1].error_class == "BrokerApiError"
    assert "SECRET" not in (tmp_path / "metrics.jsonl").read_text()


async def test_inherits_tick_scheduling(
    measurements: Measurements, clock: Clock, tmp_path: Path
) -> None:
    broker = PollBroker(clock)
    store = StateStore(tmp_path / "test.db")
    ingestor = MeasuredIngestor(broker, store, ["US.AAPL"], measurements, regime_symbols=())
    try:
        await ingestor.tick()
        assert broker.calls == ["orders", "positions", "cash", "quotes", "bars"]
        await ingestor.tick()  # First round lasted five seconds: quotes are already due.
        assert broker.calls[-1] == "quotes"
        assert broker.calls.count("cash") == 1
        assert broker.calls.count("bars") == 1
        clock.advance(9)
        await ingestor.tick()
        assert broker.calls[-4:] == ["orders", "positions", "cash", "quotes"]
        assert broker.calls.count("bars") == 1
    finally:
        store.close()


def test_summary_distributions(tmp_path: Path, measurements: Measurements, clock: Clock) -> None:
    assert distribution([]) == {"count": 0, "p50": None, "p95": None, "p99": None, "max": None}
    assert distribution(list(range(1, 101))) == {
        "count": 100,
        "p50": 50,
        "p95": 95,
        "p99": 99,
        "max": 100,
    }
    measurements.phase = "startup"
    with measurements.operation("tool", tool="sim_trade_account_list"):
        clock.advance(1)
    measurements.phase = "polling"
    with measurements.operation("account"):
        clock.advance(2)
    with pytest.raises(ValueError), measurements.operation("account"):
        clock.advance(3)
        raise ValueError("SECRET")
    summary = write_summary(tmp_path)
    assert summary["termination"] == "interrupted_without_final_record"
    groups = summary["metrics"]
    assert isinstance(groups, dict)
    assert groups["polling:account:all"]["success_duration_s"]["p95"] == 2
    assert groups["polling:account:all"]["failure_duration_s"]["p95"] == 3
    assert groups["polling:account:all"]["status_counts"] == {"ok": 1, "error": 1}
    assert groups["startup:tool:sim_trade_account_list"]["count"] == 1
    assert "SECRET" not in (tmp_path / "summary.json").read_text()
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_recovers_truncated_tail(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text(Metric(kind="run_start", at=T0).model_dump_json() + '\n{"kind":')
    summary = summarize(path)
    assert summary["ignored_incomplete_tail"] is True
    assert summary["started_at"] == T0.isoformat()
    path.write_text('{"kind":\n')
    with pytest.raises(json.JSONDecodeError):
        summarize(path)


def test_refuses_existing_metrics(tmp_path: Path, measurements: Measurements) -> None:
    measurements.write(Metric(kind="run_start", at=T0))
    before = (tmp_path / "metrics.jsonl").read_text()
    with pytest.raises(FileExistsError):
        Measurements(tmp_path / "metrics.jsonl")
    assert (tmp_path / "metrics.jsonl").read_text() == before


async def test_cancels_inflight_poll(
    measurements: Measurements, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocked_run(self: MeasuredIngestor, stop: asyncio.Event) -> None:
        with measurements.operation("quotes"):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    monkeypatch.setattr(MeasuredIngestor, "run", blocked_run)
    task = asyncio.create_task(run_measurement(FakeBroker(), measurements, seconds=300))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()
    samples = records(tmp_path)
    assert [(e.kind, e.status) for e in samples] == [
        ("run_start", "ok"),
        ("quotes", "cancelled"),
        ("run_end", "cancelled"),
    ]


async def test_deadline_cancels_poll(
    measurements: Measurements, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancelled = asyncio.Event()

    async def blocked_run(self: MeasuredIngestor, stop: asyncio.Event) -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(MeasuredIngestor, "run", blocked_run)
    await run_measurement(FakeBroker(), measurements, seconds=0.01)
    assert cancelled.is_set()
    assert records(tmp_path)[-1].status == "ok"


def test_suppresses_underlying_logs() -> None:
    original = logging.root.manager.disable
    with suppress_probe_logs():
        assert logging.root.manager.disable == logging.CRITICAL
    assert logging.root.manager.disable == original


@pytest.mark.parametrize("failure", ["tokens", "account"])
async def test_startup_failure_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    spec = importlib.util.spec_from_file_location(
        "measure_polling", Path(__file__).parents[2] / "scripts" / "measure_polling.py"
    )
    assert spec is not None and spec.loader is not None
    measure_polling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(measure_polling)

    def missing_tokens() -> None:
        raise MoomooAuthError("SECRET token store")

    async def wrong_account(self: MoomooBroker) -> None:
        raise AccountMismatchError("SECRET account ID")

    if failure == "tokens":
        monkeypatch.setattr(measure_polling, "MoomooTokenProvider", missing_tokens)
    else:
        monkeypatch.setattr(measure_polling, "MoomooTokenProvider", lambda: None)
        monkeypatch.setattr(MoomooBroker, "verify_account", wrong_account)
    with pytest.raises((MoomooAuthError, AccountMismatchError)):
        await measure_polling.measure("SECRET", tmp_path, 300, ["US.AAPL"])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["termination"] == "startup_error"
    assert summary["startup_status"] == "error"
    assert summary["startup_error_class"] == (
        "MoomooAuthError" if failure == "tokens" else "AccountMismatchError"
    )
    assert summary["startup_started_at"] is not None
    assert summary["startup_ended_at"] is not None
    assert summary["started_at"] is None
    assert summary["elapsed_s"] is None
    assert "SECRET" not in (tmp_path / "summary.json").read_text()
    assert "SECRET" not in (tmp_path / "metrics.jsonl").read_text()


async def test_runner_sanitizes_failure(
    measurements: Measurements,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def failing_run(self: MeasuredIngestor, stop: asyncio.Event) -> None:
        logging.getLogger("drover.core.ingestion").error("SECRET account/order")
        raise ValueError("SECRET payload")

    monkeypatch.setattr(MeasuredIngestor, "run", failing_run)
    with pytest.raises(ValueError):
        await run_measurement(FakeBroker(), measurements)
    assert "SECRET" not in caplog.text
    summary = write_summary(tmp_path)
    assert summary["termination"] == "error"
    assert records(tmp_path)[-1].error_class == "ValueError"
    assert "SECRET" not in (tmp_path / "metrics.jsonl").read_text()
