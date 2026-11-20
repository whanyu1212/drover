from collections.abc import Iterator
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from sqlite3 import connect

import pytest

from drover.core.market_calendar import session_for
from drover.core.models import (
    AgentRunRecord,
    CashBalance,
    DecisionTurn,
    ExecutionEvent,
    Order,
    OrderSide,
    OrderStatus,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    RiskStateSnapshot,
    RiskTransition,
    TriggerType,
)
from drover.core.store import StateStore
from drover.research.attribution import session_report
from drover.research.session_acceptance import session_acceptance_report
from drover.risk.config import DEFAULT_RISK_CONFIG, RiskConfig

SESSION = session_for(date(2025, 11, 28))
assert SESSION is not None
OPEN = SESSION.open
CLOSE = SESSION.close


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "session?test.db"


@pytest.fixture
def store(db_path: Path) -> Iterator[StateStore]:
    with closing(StateStore(db_path)) as writer:
        yield writer


def _report(db_path: Path, config: RiskConfig = DEFAULT_RISK_CONFIG) -> str:
    session = session_for(OPEN.date())
    assert session is not None
    with closing(StateStore(db_path, read_only=True)) as reader:
        return session_acceptance_report(reader, session, config)


def _account(
    store: StateStore,
    at: datetime,
    *,
    complete: bool = True,
    orders: tuple[Order, ...] = (),
    positions: tuple[Position, ...] = (),
) -> None:
    cash = CashBalance(cash=900, buying_power=900, total_assets=1000, market_value=100)
    store.publish_account(orders, positions, cash, at=at, complete=complete, snapshot=True)


def _quote(store: StateStore, at: datetime) -> None:
    quote = Quote(
        symbol="US.NVDA", last_price=100, prev_close=99, open=99, high=100, low=99, volume=1, ts=at
    )
    store.upsert_quotes([quote], received_at=at)


def _buy(order_id: str, at: datetime) -> Order:
    return Order(
        order_id=order_id,
        symbol="US.NVDA",
        side=OrderSide.BUY,
        qty=1,
        limit_price=100,
        status=OrderStatus.SUBMITTED,
        status_code=2,
        filled_qty=0,
        avg_fill_price=None,
        ref="plan-1:1",
        created_at=at,
        updated_at=at,
    )


def test_flags_stale_buy_only(store: StateStore, db_path: Path) -> None:
    """A partial refresh does not rescue a stale account and a fill is not a submission."""
    prior = OPEN - timedelta(days=2)
    store.record_startup_watchlist(["US.NVDA"], at=prior, fixed=True)
    holding = Position(symbol="US.AAPL", qty=1, avg_cost=100, market_value=100)
    _account(store, prior, positions=(holding,))
    store.record_startup_watchlist(["US.NVDA"], at=OPEN + timedelta(seconds=40), fixed=True)
    _quote(store, OPEN)
    _account(store, OPEN + timedelta(seconds=1))
    early = _buy("early", OPEN + timedelta(seconds=15))
    store.record_submitted_order(early, seen_at=early.created_at)
    late_at = OPEN + timedelta(seconds=50)
    _account(store, late_at, complete=False)
    _quote(store, late_at)
    late = _buy("late", late_at)
    store.record_submitted_order(late, seen_at=late_at)
    filled = early.model_copy(
        update={
            "status": OrderStatus.FILLED,
            "filled_qty": 1,
            "avg_fill_price": 100,
            "updated_at": late_at,
        }
    )
    _account(store, OPEN + timedelta(seconds=60), orders=(filled,))
    store.record_startup_watchlist([], at=OPEN + timedelta(seconds=65), fixed=True)
    tomorrow = OPEN + timedelta(days=1)
    store.record_submitted_order(_buy("tomorrow", tomorrow), seen_at=tomorrow)

    report = _report(db_path)
    assert "2 recorded plan buys, 1 fill records" in report
    assert "09:30:00 to 09:30:01 ET (1.0s): no prior receipt — US.AAPL" in report
    assert "09:30:46 to 09:31:00 ET (14.0s): over age limit — account" in report
    assert "09:30:15 to 09:30:50 ET (35.0s): over age limit — US.NVDA" in report
    assert "09:30:50 ET US.NVDA plan-1:1: account received 49s ago" in report
    assert "Plan buys with stale or missing receipt evidence: 1/2" in report
    assert "Duplicate recorded plan references: plan-1:1 (2 orders)" in report
    assert "Additional startups after the first recorded today: 1" in report
    assert "Broker-to-local reconciliation: unverified" in report


@pytest.mark.parametrize("outcome", ["returned", "timed_out", "failed", "skipped"])
def test_reports_preclose_outcome(store: StateStore, db_path: Path, outcome: str) -> None:
    gate = CLOSE - timedelta(minutes=15)
    trigger = store.add_trigger(
        PendingTrigger(type=TriggerType.PORTFOLIO_REVIEW, ts=gate, details={"phase": "pre_close"})
    )
    assert trigger.trigger_id is not None
    if outcome == "skipped":
        store.consume_triggers([trigger.trigger_id])
        store.record_execution_event(
            ExecutionEvent(
                kind="AGENT_BUDGET_EXHAUSTED",
                symbol=str(OPEN.date()),
                detail="agent credit budget of 5 used up",
                at=gate - timedelta(seconds=1),
            )
        )
        expected = "skipped by core (no linked agent run)"
    else:
        run_id = store.record_agent_run(
            AgentRunRecord(
                lane=1,
                role="decision",
                prompt="unused",
                accepted_count=0,
                duration_s=1,
                credits=2,
                timed_out=outcome == "timed_out",
                completed=outcome != "failed",
                started_at=gate,
                decision_turn=DecisionTurn.model_validate(
                    dict(
                        label="PORTFOLIO_REVIEW:PRE_CLOSE",
                        available_at=gate + timedelta(seconds=1),
                        outcome=outcome,
                    )
                ),
            ),
            consumed_trigger_ids=[] if outcome == "failed" else [trigger.trigger_id],
        )
        status = "incomplete, unlinked" if outcome == "failed" else "completed, linked"
        expected = f"Run {run_id}, 12:45:00 ET: {outcome}, {status}"

    report = _report(db_path, RiskConfig(max_daily_credits=5))
    assert "Pre-close review | scheduled 12:45:00 ET" in report
    assert expected in report
    if outcome == "skipped":
        assert "agent credit budget of 5 used up" in report
    else:
        assert "Remaining against supplied cap: 3.00" in report


@pytest.mark.parametrize("stop", [48, 100], ids=["below-price", "crossed"])
def test_reconstructs_close_before_later_sync(store: StateStore, db_path: Path, stop: int) -> None:
    _account(store, OPEN)
    holding = Position(symbol="US.NVDA", qty=2, avg_cost=50, market_value=200)
    order = _buy("open", CLOSE - timedelta(seconds=1))
    store.record_submitted_order(order, seen_at=order.created_at)
    store.save_plan(
        PlanUpdate(
            symbol=holding.symbol,
            stance=PlanStance.KEEP,
            hold_overnight=True,
            stop_price=stop,
            confidence=1,
            thesis="hold",
            invalidation="stop hit",
            reason="approval",
        ),
        approved_weight=None,
        updated_at=OPEN - timedelta(days=1),
    )
    first_close = CLOSE + timedelta(seconds=2)
    _quote(store, CLOSE)
    _account(store, first_close, positions=(holding,))
    store.record_execution_event(
        ExecutionEvent(
            kind="EXIT_BLOCKED",
            symbol=holding.symbol,
            detail="carried alert",
            at=OPEN - timedelta(days=1),
        )
    )
    store.record_session_event("session_close", CLOSE)
    saved = session_report(store, CLOSE)
    assert saved is not None
    store.save_session_report(saved, generated_at=CLOSE)
    cancelled = order.model_copy(
        update={"status": OrderStatus.CANCELLED, "updated_at": first_close + timedelta(seconds=1)}
    )
    _account(store, cancelled.updated_at, orders=(cancelled,))

    report = _report(db_path)
    assert "session 2025-11-28: net" in report
    assert "Account observed 13:00:02 ET: 1 positions" in report
    assert f"US.NVDA +2 shares — approval dated 2025-11-28, stop {stop}" in report
    assert ("invalid against last recorded price 100" in report) == (stop == 100)
    assert "Open alert at account observation: EXIT_BLOCKED US.NVDA: carried alert" in report
    assert "Working orders at account observation: US.NVDA plan-1:1" in report


def test_missing_report_stays_missing(store: StateStore, db_path: Path) -> None:
    saved = session_report(store, CLOSE)
    assert saved is not None
    prior = OPEN - timedelta(days=2)
    store.save_session_report(
        saved.model_copy(update={"session_date": prior.date()}), generated_at=prior
    )
    _account(store, OPEN)

    report = _report(db_path)
    assert "No attribution report for this date." in report
    assert "Closing account observation unavailable." in report
    assert f"session {prior.date()}: net" not in report


def test_reports_dated_risk_transitions(store: StateStore, db_path: Path) -> None:
    at = OPEN + timedelta(seconds=2)
    transition = RiskTransition(
        at=at,
        previous_mode=PortfolioRiskMode.NORMAL,
        mode=PortfolioRiskMode.DEFENSIVE,
        reason="drawdown_limit",
        equity=970,
        day_start_equity=980,
        session_peak_equity=1000,
        broker_equity=1010,
        broker_market_value=110,
        position_market_value=70,
        account_received_at=OPEN,
        cash_received_at=at + timedelta(microseconds=123456),
        oldest_held_quote_at=OPEN - timedelta(days=1),
        missing_held_quotes=1,
    )
    reset_at = at + timedelta(minutes=15)
    reset = transition.model_copy(
        update={
            "at": reset_at,
            "previous_mode": PortfolioRiskMode.DEFENSIVE,
            "mode": PortfolioRiskMode.NORMAL,
            "reason": "owner_reset",
            "day_start_equity": 970,
            "session_peak_equity": 970,
            "oldest_held_quote_at": None,
            "account_received_at": None,
        }
    )
    tomorrow = reset.model_copy(
        update={"at": OPEN + timedelta(days=1), "reason": "session_rollover"}
    )
    for event in (transition, reset, tomorrow):
        store.save_risk_state(
            RiskStateSnapshot(
                mode=event.mode,
                day_start_equity=event.day_start_equity,
                session_peak_equity=event.session_peak_equity,
                updated_at=event.at,
            ),
            transition=event,
        )

    report = _report(db_path, RiskConfig(defensive_drawdown_pct=0.0275))
    defensive = "09:30:02 ET: NORMAL -> DEFENSIVE (drawdown_limit)."
    reset_line = "09:45:02 ET: DEFENSIVE -> NORMAL (owner_reset)."
    assert report.index(defensive) < report.index(reset_line)
    assert "session_rollover" not in report
    assert "defensive drawdown 2.75%, halted day loss 3.50%" in report
    assert "Risk equity 970.00, day start 980.00, session peak 1,000.00" in report
    assert "day loss 1.02%, drawdown 3.00%" in report
    assert (
        "Broker equity 1,010.00, broker market value 110.00, position market value 70.00" in report
    )
    assert "Full account receipt 2025-11-28 09:30:00 ET" in report
    assert "cash receipt 2025-11-28 09:30:02.123456 ET" in report
    assert "oldest held quote receipt 2025-11-27 09:30:00 ET, missing held quotes 1" in report
    assert "oldest held quote receipt unavailable" in report


def test_current_schema_has_no_transitions(store: StateStore, db_path: Path) -> None:
    _account(store, OPEN)
    assert "No risk transitions recorded for this date." in _report(db_path)


def test_previous_schema_has_no_evidence(db_path: Path) -> None:
    with closing(StateStore(db_path)) as store:
        store.save_risk_state(
            RiskStateSnapshot(
                mode=PortfolioRiskMode.DEFENSIVE,
                day_start_equity=1000,
                session_peak_equity=1000,
                updated_at=OPEN,
            )
        )
    with closing(connect(db_path)) as db:
        db.executescript("DROP TABLE risk_transitions; PRAGMA user_version = 10;")

    report = _report(db_path)
    assert "Risk transition evidence unavailable in this database schema." in report
    assert "No risk transitions recorded for this date." not in report
    assert "DEFENSIVE" not in report
