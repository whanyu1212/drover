import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from drover.core.models import (
    CashBalance,
    Order,
    OrderSide,
    OrderStatus,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    RiskStateSnapshot,
    RiskTransition,
    TriggerType,
    Urgency,
)
from drover.core.store import StateStore
from drover.risk import PlanVerdict, RiskConfig, RiskEngine

T0 = datetime(2026, 11, 16, 15, 0, tzinfo=UTC)  # Mon 10:00 ET


def _quote(symbol: str, last: float, at: datetime = T0) -> Quote:
    return Quote(
        symbol=symbol,
        last_price=last,
        prev_close=last,
        open=last,
        high=last,
        low=last,
        volume=100_000,
        ts=at,
    )


def _target(symbol: str = "US.NVDA", weight: float = 0.10, **overrides: Any) -> PlanUpdate:
    fields: dict[str, Any] = {
        "symbol": symbol,
        "stance": PlanStance.TARGET,
        "target_weight": weight,
        "urgency": Urgency.IMMEDIATE,
        "stop_price": 97.0,
        "confidence": 0.8,
        "thesis": "Breakout on volume.",
        "invalidation": "Below 97.",
        "reason": "Open position.",
    }
    fields.update(overrides)
    return PlanUpdate(**fields)


@pytest.fixture
def store(tmp_path: Path) -> StateStore:
    s = StateStore(tmp_path / "drover.db")
    s.publish_account(
        [],
        [],
        CashBalance(cash=1_000_000, buying_power=2_000_000, total_assets=1_000_000, market_value=0),
        at=T0,
        snapshot=True,
    )
    s.upsert_quotes([_quote("US.NVDA", 100.0), _quote("US.AAPL", 200.0)], received_at=T0)
    return s


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"defensive_day_loss_pct": 0.03, "halted_day_loss_pct": 0.03},
        {"max_symbol_weight": 0.6, "max_gross_exposure": 0.5},
        {"marketable_offset_pct": 0.02, "sanity_collar_pct": 0.01},
        {"max_orders_per_min": 2, "reserved_exit_orders_per_min": 2},
        {"max_orders_per_day": 10, "reserved_exit_orders_per_day": 10},
        {"max_daily_credits": 0.5, "reserved_review_credits": 0.5},
        {"max_symbol_weight": 0.05, "extended_entry_max_weight": 0.06},
        {"max_symbol_weight": 0.05, "overnight_unprofitable_max_weight": 0.06},
    ],
)
def test_rejects_inconsistent_risk_config(bad_kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RiskConfig(**bad_kwargs)


def test_accepts_equal_boundary_caps() -> None:
    cfg = RiskConfig(
        max_symbol_weight=0.5,
        max_gross_exposure=0.5,
        marketable_offset_pct=0.01,
        sanity_collar_pct=0.01,
    )
    assert cfg.max_symbol_weight == 0.5
    small = RiskConfig(
        max_symbol_weight=0.02,
        max_extended_day_gain_pct=None,
        max_extended_intraday_gain_pct=None,
        min_overnight_profit_pct=None,
    )
    assert small.max_symbol_weight == 0.02


def test_config_round_trip_and_hash(tmp_path: Path) -> None:
    cfg = RiskConfig(max_symbol_weight=0.18, kill_switch_path=tmp_path / "KILL")
    cfg_file = tmp_path / "strategy_config.json"
    cfg_file.write_text(cfg.model_dump_json())

    loaded = RiskConfig.from_json_file(cfg_file)

    assert loaded.max_symbol_weight == 0.18
    assert loaded.config_hash() == RiskConfig(max_symbol_weight=0.18).config_hash()


def test_risk_mode_transitions_and_next_session_reset(store: StateStore, tmp_path: Path) -> None:
    kill = tmp_path / "KILL"
    engine = RiskEngine(store, RiskConfig(kill_switch_path=kill))

    s0, trig0 = engine.update_risk_mode(at=T0)
    assert (s0.mode, trig0) == (PortfolioRiskMode.NORMAL, None)

    # Rally to 1.02M, then pull back -2.6% from peak to 993.48k (day P&L only -0.65%).
    store.save_cash(
        CashBalance(cash=1_020_000, buying_power=2_000_000, total_assets=1_020_000, market_value=0),
        T0 + timedelta(minutes=10),
        snapshot=False,
    )
    engine.update_risk_mode(at=T0 + timedelta(minutes=10))
    store.save_cash(
        CashBalance(cash=993_000, buying_power=2_000_000, total_assets=993_000, market_value=0),
        T0 + timedelta(minutes=20),
        snapshot=False,
    )
    s_def, trig_def = engine.update_risk_mode(at=T0 + timedelta(minutes=20))

    assert s_def.mode is PortfolioRiskMode.DEFENSIVE
    assert trig_def is not None and trig_def.type is TriggerType.RISK_REVIEW

    # Intraday bounce does not oscillate back to NORMAL or emit duplicate RISK_REVIEW.
    store.save_cash(
        CashBalance(cash=1_005_000, buying_power=2_000_000, total_assets=1_005_000, market_value=0),
        T0 + timedelta(minutes=25),
        snapshot=False,
    )
    s_bounce, trig_dup = engine.update_risk_mode(at=T0 + timedelta(minutes=25))
    assert (s_bounce.mode, trig_dup) == (PortfolioRiskMode.DEFENSIVE, None)

    # Kill switch escalates to HALTED.
    kill.touch()
    s_halt, _ = engine.update_risk_mode(at=T0 + timedelta(minutes=30))
    assert s_halt.mode is PortfolioRiskMode.HALTED
    assert s_halt.halted_at == T0 + timedelta(minutes=30)
    continued, _ = engine.update_risk_mode(at=T0 + timedelta(minutes=31))
    assert continued.halted_at == s_halt.halted_at

    # Owner manual reset returns HALTED -> NORMAL immediately.
    reset = engine.reset_risk_mode(at=T0 + timedelta(minutes=35))
    assert reset.mode is PortfolioRiskMode.NORMAL
    assert reset.halted_at is None

    # Re-halt via kill switch, then verify next US trading session also resets to NORMAL.
    second_halt, _ = engine.update_risk_mode(at=T0 + timedelta(minutes=40))
    assert second_halt.halted_at == T0 + timedelta(minutes=40)
    kill.unlink()
    next_day = T0 + timedelta(days=1)
    s_next, _ = engine.update_risk_mode(at=next_day)
    assert s_next.mode is PortfolioRiskMode.NORMAL
    assert s_next.day_start_equity == 1_005_000
    assert s_next.halted_at is None
    transitions = store.risk_transitions(T0, next_day + timedelta(seconds=1))
    assert [(t.mode, t.reason) for t in transitions] == [
        (PortfolioRiskMode.NORMAL, "initial"),
        (PortfolioRiskMode.DEFENSIVE, "drawdown_limit"),
        (PortfolioRiskMode.HALTED, "kill_switch"),
        (PortfolioRiskMode.NORMAL, "owner_reset"),
        (PortfolioRiskMode.HALTED, "kill_switch"),
        (PortfolioRiskMode.NORMAL, "session_rollover"),
    ]


def test_stale_step_keeps_forced_halt(store: StateStore) -> None:
    """A step caught between reading NORMAL and writing it back cannot land after a forced
    halt and undo it."""
    engine = RiskEngine(store)
    engine.update_risk_mode(at=T0)
    stale_read = threading.Event()
    halt_committed = threading.Event()
    risk_state = store.risk_state
    save_risk_state = store.save_risk_state

    def paused_read() -> RiskStateSnapshot | None:
        state = risk_state()
        if threading.current_thread() is stale:
            stale_read.set()
            # A halt that does not wait for this step commits and ends the pause; one that
            # does wait can only be told apart by letting the pause run out.
            halt_committed.wait(timeout=0.5)
        return state

    def observed_save(
        state: RiskStateSnapshot, *, transition: RiskTransition | None = None
    ) -> None:
        save_risk_state(state, transition=transition)
        if state.mode is PortfolioRiskMode.HALTED:
            halt_committed.set()

    store.risk_state = paused_read  # type: ignore[method-assign]
    store.save_risk_state = observed_save  # type: ignore[method-assign]
    stale = threading.Thread(
        target=lambda: engine.update_risk_mode(at=T0 + timedelta(minutes=1)), daemon=True
    )
    halt = threading.Thread(
        target=lambda: engine.update_risk_mode(at=T0 + timedelta(minutes=2), force_halt=True),
        daemon=True,
    )
    stale.start()
    assert stale_read.wait(timeout=5.0)
    halt.start()
    stale.join(timeout=5.0)
    halt.join(timeout=5.0)

    assert halt_committed.is_set()
    state = risk_state()
    assert state is not None and state.mode is PortfolioRiskMode.HALTED


@pytest.mark.parametrize(
    ("halt_at", "late_tick_at"),
    [
        # Halt late in Monday's session; the late tick is stamped on Sunday's New York date.
        (
            datetime(2026, 11, 16, 20, 55, tzinfo=UTC),
            datetime(2026, 11, 16, 4, 59, tzinfo=UTC),
        ),
        # Halt seconds after New York midnight; the late tick was stamped seconds before it.
        (
            datetime(2026, 11, 17, 5, 0, 5, tzinfo=UTC),
            datetime(2026, 11, 17, 4, 59, 58, tzinfo=UTC),
        ),
    ],
)
def test_late_tick_keeps_halt(store: StateStore, halt_at: datetime, late_tick_at: datetime) -> None:
    """A tick older than the persisted state cannot pull its timestamp back to the previous
    New York date, which would make the next tick look like a new day and clear the halt."""
    engine = RiskEngine(store)
    engine.update_risk_mode(at=halt_at, force_halt=True)

    late, _ = engine.update_risk_mode(at=late_tick_at)
    following, _ = engine.update_risk_mode(at=halt_at + timedelta(seconds=30))

    assert following.mode is PortfolioRiskMode.HALTED
    assert following.halted_at == halt_at
    assert late.updated_at == halt_at
    assert following.updated_at == halt_at + timedelta(seconds=30)


@pytest.mark.parametrize("case", ["forced", "day_loss", "missing_halted_at"])
def test_late_tick_does_not_backdate_halted_at(store: StateStore, case: str) -> None:
    """A halt triggered or updated on a tick older than stored risk state keeps updated_at."""
    prior_at = datetime(2026, 11, 17, 5, 0, 5, tzinfo=UTC)
    late_at = datetime(2026, 11, 17, 4, 59, 58, tzinfo=UTC)
    engine = RiskEngine(store)
    engine.update_risk_mode(at=prior_at)

    if case == "day_loss":
        store.publish_account(
            [],
            [],
            CashBalance(cash=950_000, buying_power=1_900_000, total_assets=950_000, market_value=0),
            at=prior_at,
        )
    elif case == "missing_halted_at":
        store.save_risk_state(
            RiskStateSnapshot(
                mode=PortfolioRiskMode.HALTED,
                day_start_equity=1_000_000,
                session_peak_equity=1_000_000,
                updated_at=prior_at,
                halted_at=None,
            )
        )

    halted, _ = engine.update_risk_mode(at=late_at, force_halt=(case == "forced"))
    following, _ = engine.update_risk_mode(at=prior_at + timedelta(seconds=30))

    assert halted.mode is PortfolioRiskMode.HALTED
    assert halted.updated_at == prior_at
    assert halted.halted_at == prior_at
    assert following.mode is PortfolioRiskMode.HALTED
    assert following.halted_at == prior_at


def test_clamps_symbol_and_gross_weights_across_pending_plans(store: StateStore) -> None:
    cfg = RiskConfig(max_symbol_weight=0.15, max_gross_exposure=0.25)
    engine = RiskEngine(store, cfg)
    tradable = {"US.NVDA", "US.AAPL"}

    first = engine.evaluate_plan(_target("US.NVDA", 0.22), tradable_symbols=tradable, at=T0)
    second = engine.evaluate_plan(
        _target("US.AAPL", 0.15, stop_price=194.0), tradable_symbols=tradable, at=T0
    )

    assert first.verdict is PlanVerdict.APPROVED and first.plan is not None
    assert (first.plan.requested_weight, first.plan.approved_weight) == (0.22, 0.15)
    assert second.verdict is PlanVerdict.APPROVED and second.plan is not None
    assert second.plan.approved_weight == pytest.approx(0.10)


def test_tightens_wide_stop_and_respects_pullback_band(store: StateStore) -> None:
    engine = RiskEngine(store, RiskConfig(max_stop_distance_pct=0.05))
    tradable = {"US.NVDA"}

    wide = engine.evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=85.0), tradable_symbols=tradable, at=T0
    )
    pullback = engine.evaluate_plan(
        _target(
            "US.NVDA",
            0.10,
            urgency=Urgency.PASSIVE,
            limit_band=(92.0, 93.0),
            stop_price=88.0,
        ),
        tradable_symbols=tradable,
        at=T0,
    )
    above_mkt = engine.evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=101.0), tradable_symbols=tradable, at=T0
    )

    assert wide.plan is not None and wide.plan.stop_price == pytest.approx(95.0)
    assert pullback.plan is not None and pullback.plan.stop_price == pytest.approx(88.0)
    assert above_mkt.verdict is PlanVerdict.REJECTED


def test_asymmetric_no_trade_band_and_min_hold(store: StateStore) -> None:
    engine = RiskEngine(store, RiskConfig(no_trade_band_weight=0.015, min_hold_minutes=20))
    tradable = {"US.NVDA"}
    # Hold 1,000 shares @ $100 = 10% weight, bought at T0.
    store.replace_positions([Position(symbol="US.NVDA", qty=1000, avg_cost=100, market_value=1e5)])
    store.save_cash(
        CashBalance(cash=900_000, buying_power=1_800_000, total_assets=1_000_000, market_value=1e5),
        T0,
        snapshot=False,
    )
    store.apply_orders(
        [
            Order(
                order_id="1",
                symbol="US.NVDA",
                side=OrderSide.BUY,
                qty=1000,
                limit_price=100.0,
                status=OrderStatus.FILLED,
                status_code=2,
                filled_qty=1000,
                avg_fill_price=100.0,
                ref="plan-1:1",
                created_at=T0,
                updated_at=T0,
            )
        ],
        synced_at=T0,
    )

    # +1.0% add is blocked by the 1.5% no-trade band.
    tiny_add = engine.evaluate_plan(
        _target("US.NVDA", 0.11), tradable_symbols=tradable, at=T0 + timedelta(minutes=25)
    )
    assert tiny_add.verdict is PlanVerdict.REJECTED

    # Discretionary trim at +5m in NORMAL mode is blocked by 20m min hold...
    early_trim = engine.evaluate_plan(
        _target("US.NVDA", 0.09), tradable_symbols=tradable, at=T0 + timedelta(minutes=5)
    )
    assert early_trim.verdict is PlanVerdict.REJECTED

    # ...but after 20m (or in DEFENSIVE / bypass_min_hold), even a -1.0% trim passes!
    bypassed = engine.evaluate_plan(
        _target("US.NVDA", 0.09),
        tradable_symbols=tradable,
        at=T0 + timedelta(minutes=5),
        bypass_min_hold=True,
    )
    assert bypassed.verdict is PlanVerdict.APPROVED and bypassed.plan is not None
    assert bypassed.plan.approved_weight == pytest.approx(0.09)


def test_defensive_blocks_adds_but_allows_trims_and_keep_carries_stop(store: StateStore) -> None:
    engine = RiskEngine(store)
    tradable = {"US.NVDA", "US.AAPL"}
    # Anchor day_start_equity at $1M before taking a -2.5% hit to $975k.
    engine.update_risk_mode(at=T0 - timedelta(minutes=5))
    store.replace_positions([Position(symbol="US.NVDA", qty=1000, avg_cost=100, market_value=1e5)])
    store.save_cash(
        CashBalance(cash=875_000, buying_power=1_750_000, total_assets=975_000, market_value=1e5),
        T0,
        snapshot=False,
    )
    engine.evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=96.0), tradable_symbols=tradable, at=T0
    )
    state, _ = engine.update_risk_mode(at=T0)
    assert state.mode is PortfolioRiskMode.DEFENSIVE

    new_buy = engine.evaluate_plan(
        _target("US.AAPL", 0.08, stop_price=194.0), tradable_symbols=tradable, at=T0
    )
    trim = engine.evaluate_plan(
        _target("US.NVDA", 0.05, stop_price=96.0), tradable_symbols=tradable, at=T0
    )
    keep = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            watch_levels=(105.0,),
            confidence=0.7,
            thesis="Hold trimmed core.",
            invalidation="Below 96.",
            reason="Keep stop intact.",
        ),
        tradable_symbols=tradable,
        at=T0,
    )

    assert new_buy.verdict is PlanVerdict.REJECTED
    assert trim.verdict is PlanVerdict.APPROVED
    assert keep.verdict is PlanVerdict.APPROVED and keep.plan is not None
    assert keep.plan.stop_price == pytest.approx(96.0)


@pytest.mark.parametrize(
    ("symbol", "quote_age_s", "account_age_s", "reason"),
    [
        ("US.NVDA", 15, 45, None),
        ("US.NVDA", -5, 0, None),
        ("US.NVDA", 16, 0, "stale inputs: US.NVDA quote received 16s ago (limit 15s)"),
        ("US.NVDA", -6, 0, "stale inputs: US.NVDA quote is timestamped 6s in the future"),
        ("US.NVDA", 0, 46, "stale inputs: account received 46s ago (limit 45s)"),
        ("US.MSFT", None, 0, "stale inputs: no quote received for US.MSFT"),
    ],
)
def test_stale_inputs_block_risk_increase(
    store: StateStore,
    symbol: str,
    quote_age_s: int | None,
    account_age_s: int,
    reason: str | None,
) -> None:
    """Limits are inclusive, receipts over 5s in the future (a clock step back) count as stale,
    and a quote stored without a receipt time counts as never received."""
    at = T0 + timedelta(minutes=1)
    received_at = None if quote_age_s is None else at - timedelta(seconds=quote_age_s)
    store.upsert_quotes([_quote(symbol, 100.0, at)], received_at=received_at)
    cash = store.cash()
    assert cash is not None
    store.publish_account([], [], cash, at=at - timedelta(seconds=account_age_s))

    ev = RiskEngine(store).evaluate_plan(_target(symbol), tradable_symbols={symbol}, at=at)

    assert ev.rejection_reason == reason
    assert (ev.verdict is PlanVerdict.APPROVED) is (reason is None)


def test_stale_inputs_allow_reductions(store: StateStore) -> None:
    """With every input stale, trims, KEEPs and EXITs still pass; only adds are blocked."""
    held = Position(symbol="US.NVDA", qty=1000, avg_cost=100, market_value=1e5)
    cash = CashBalance(
        cash=900_000, buying_power=1_800_000, total_assets=1_000_000, market_value=1e5
    )
    store.publish_account([], [held], cash, at=T0)
    engine = RiskEngine(store)
    at = T0 + timedelta(minutes=5)
    tradable = {"US.NVDA"}

    add = engine.evaluate_plan(_target("US.NVDA", 0.15), tradable_symbols=tradable, at=at)
    trim = engine.evaluate_plan(_target("US.NVDA", 0.05), tradable_symbols=tradable, at=at)
    keep = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            confidence=0.7,
            thesis="Hold.",
            invalidation="Below 96.",
            reason="Keep.",
        ),
        tradable_symbols=tradable,
        at=at,
    )
    exit_ = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.EXIT,
            urgency=Urgency.IMMEDIATE,
            confidence=1.0,
            thesis="Exit.",
            invalidation="Reversal.",
            reason="Exit.",
        ),
        tradable_symbols=tradable,
        at=at,
    )

    assert add.rejection_reason is not None and add.rejection_reason.startswith("stale inputs")
    assert [ev.verdict for ev in (trim, keep, exit_)] == [PlanVerdict.APPROVED] * 3


def test_reissued_exit_keeps_plan(store: StateStore) -> None:
    """Re-submitting an EXIT keeps the working plan unless it raises urgency."""
    engine = RiskEngine(store)
    held = Position(symbol="US.NVDA", qty=1000, avg_cost=100, market_value=1e5)
    cash = CashBalance(
        cash=900_000, buying_power=1_800_000, total_assets=1_000_000, market_value=1e5
    )
    store.publish_account([], [held], cash, at=T0)

    def exit_with(urgency: Urgency) -> int:
        update = PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.EXIT,
            urgency=urgency,
            confidence=1.0,
            thesis="Exit.",
            invalidation="Reversal.",
            reason="Exit.",
        )
        ev = engine.evaluate_plan(update, tradable_symbols={"US.NVDA"}, at=T0)
        assert ev.verdict is PlanVerdict.APPROVED and ev.plan is not None
        return ev.plan.plan_id

    normal = exit_with(Urgency.NORMAL)
    assert exit_with(Urgency.NORMAL) == normal
    assert exit_with(Urgency.PASSIVE) == normal
    immediate = exit_with(Urgency.IMMEDIATE)
    assert immediate != normal
    assert exit_with(Urgency.NORMAL) == immediate


def test_plan_records_run_and_adjustments(store: StateStore) -> None:
    ev = RiskEngine(store).evaluate_plan(
        _target("US.NVDA", 0.25),
        tradable_symbols={"US.NVDA"},
        at=T0,
        originating_run_id=3,
    )

    assert ev.plan is not None and ev.plan.originating_run_id == 3
    assert ev.plan.adjustments == ("clamped weight 0.250 -> 0.150 (symbol cap)",)
    assert ev.plan.adjustments == ev.adjustments


MON_1100 = datetime(2026, 11, 16, 16, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("at", "quote_at", "prev_close", "day_start"),
    [
        # First evaluation during the session: the day runs from the prior close (100).
        (MON_1100, MON_1100, 100.0, 1_000_000.0),
        # Before the open prev_close may lag a session, so the live mark (95) is used.
        (datetime(2026, 11, 16, 13, 0, tzinfo=UTC), None, 100.0, 995_000.0),
        # After the close the session is over: the live mark, so it cannot halt a past day.
        (datetime(2026, 11, 16, 23, 0, tzinfo=UTC), None, 100.0, 995_000.0),
        # A quote not refreshed since Friday: its last price is the prior close.
        (MON_1100, datetime(2026, 11, 13, 21, 0, tzinfo=UTC), 100.0, 995_000.0),
        # An unusable prev_close falls back to the live mark.
        (MON_1100, MON_1100, 0.0, 995_000.0),
    ],
)
def test_first_daily_evaluation_baseline(
    tmp_path: Path, at: datetime, quote_at: datetime | None, prev_close: float, day_start: float
) -> None:
    store = StateStore(tmp_path / "drover.db")
    store.publish_account(
        [],
        [Position(symbol="US.NVDA", qty=1_000, avg_cost=90.0, market_value=100_000)],
        CashBalance(
            cash=900_000, buying_power=1_800_000, total_assets=1_000_000, market_value=100_000
        ),
        at=at,
        snapshot=True,
    )
    quote = _quote("US.NVDA", 95.0, quote_at or at).model_copy(update={"prev_close": prev_close})
    store.upsert_quotes([quote], received_at=at)

    state, _ = RiskEngine(store).update_risk_mode(at=at)

    assert state.day_start_equity == day_start
    assert state.session_peak_equity == day_start


def test_position_lag_keeps_broker_equity(store: StateStore) -> None:
    engine = RiskEngine(store)
    engine.update_risk_mode(at=T0)
    at = T0 + timedelta(seconds=15)
    # The broker balance includes a recent fill that is absent from the positions response.
    store.publish_account(
        [],
        [Position(symbol="US.NVDA", qty=1000, avg_cost=163, market_value=163_000)],
        CashBalance(
            cash=789_820, buying_power=1_000_000, total_assets=992_420, market_value=202_600
        ),
        at=at,
    )
    store.upsert_quotes([_quote("US.NVDA", 163.0, at)], received_at=at)

    state, trigger = engine.update_risk_mode(at=at)
    assert (state.mode, trigger) == (PortfolioRiskMode.NORMAL, None)


def test_quoted_loss_records_halt(store: StateStore) -> None:
    engine = RiskEngine(store)
    engine.update_risk_mode(at=T0)
    account_at = T0 + timedelta(seconds=10)
    quote_at = account_at + timedelta(seconds=2)
    store.publish_account(
        [],
        [
            Position(symbol="US.NVDA", qty=1_000, avg_cost=163, market_value=163_000),
            Position(symbol="US.NEW", qty=100, avg_cost=100, market_value=10_000),
        ],
        CashBalance(cash=827_000, buying_power=1e6, total_assets=1e6, market_value=173_000),
        at=account_at,
    )
    store.upsert_quotes([_quote("US.NVDA", 125, quote_at)], received_at=quote_at)

    state, _ = engine.update_risk_mode(at=quote_at)
    assert state.mode is PortfolioRiskMode.HALTED
    [transition] = store.risk_transitions(account_at, quote_at + timedelta(seconds=1))
    assert (
        transition.at,
        transition.previous_mode,
        transition.mode,
        transition.reason,
        transition.equity,
        transition.day_start_equity,
        transition.broker_equity,
        transition.account_received_at,
        transition.cash_received_at,
        transition.oldest_held_quote_at,
        transition.missing_held_quotes,
    ) == (
        quote_at,
        PortfolioRiskMode.NORMAL,
        PortfolioRiskMode.HALTED,
        "day_loss_limit",
        962_000,
        1_000_000,
        1_000_000,
        account_at,
        account_at,
        quote_at,
        1,
    )


@pytest.mark.parametrize("later_market_value", [99_900.0, 99_960.0])
def test_balance_mark_avoids_double_loss(store: StateStore, later_market_value: float) -> None:
    engine = RiskEngine(store)
    engine.update_risk_mode(at=T0)
    at = T0 + timedelta(seconds=15)
    # Positions mark the shares earlier than the balance. The latest quote agrees
    # with the newer broker balance, which has already absorbed that price move.
    store.publish_account(
        [],
        [Position(symbol="US.NVDA", qty=1_000, avg_cost=100, market_value=100_000)],
        CashBalance(
            cash=965_020 - later_market_value,
            buying_power=1_000_000,
            total_assets=965_020,
            market_value=later_market_value,
        ),
        at=at,
    )
    store.upsert_quotes([_quote("US.NVDA", later_market_value / 1_000, at)], received_at=at)

    state, _ = engine.update_risk_mode(at=at)
    assert state.mode is PortfolioRiskMode.DEFENSIVE
    [transition] = store.risk_transitions(at, at + timedelta(seconds=1))
    assert transition.equity == pytest.approx(965_020)


@pytest.mark.parametrize(
    ("price", "mode", "reason"),
    [
        (60, PortfolioRiskMode.HALTED, "day_loss_limit"),
        (99, PortfolioRiskMode.NORMAL, "baseline_reconciled"),
    ],
)
def test_late_reconciliation_restores_baseline(
    store: StateStore, price: int, mode: PortfolioRiskMode, reason: str
) -> None:
    reported = 1_000 * price
    equity = 900_000 + reported
    cash = CashBalance(
        cash=900_000, buying_power=900_000, total_assets=equity, market_value=reported
    )
    # Positions can lead the balance, too. Keep buys paused and retry the day baseline.
    lagged = Position(symbol="US.NVDA", qty=1_000, avg_cost=100, market_value=reported + 1_000)
    quote = _quote("US.NVDA", price).model_copy(update={"prev_close": 100})
    store.upsert_quotes([quote], received_at=T0)
    store.publish_account([], [lagged], cash, at=T0)
    engine = RiskEngine(store)
    first, _ = engine.update_risk_mode(at=T0)
    assert first.mode is PortfolioRiskMode.NORMAL
    assert first.day_start_equity == equity and first.day_start_provisional
    decision = engine.evaluate_plan(
        _target("US.AAPL", stop_price=195), tradable_symbols={"US.AAPL"}, at=T0
    )
    assert decision.rejection_reason is not None
    assert "broker market value is below reported positions" in decision.rejection_reason

    at = T0 + timedelta(seconds=15)
    reconciled = lagged.model_copy(update={"market_value": reported})
    store.publish_account([], [reconciled], cash, at=at)
    later, _ = RiskEngine(store).update_risk_mode(at=at)
    assert later.mode is mode
    assert later.day_start_equity == 1_000_000 and not later.day_start_provisional
    transitions = store.risk_transitions(T0, at + timedelta(seconds=1))
    assert [(t.reason, t.day_start_provisional) for t in transitions] == [
        ("initial", True),
        (reason, False),
    ]


def _order(
    order_id: str,
    symbol: str,
    side: OrderSide,
    qty: int,
    filled_qty: int,
    at: datetime,
    *,
    status: OrderStatus = OrderStatus.FILLED,
) -> Order:
    return Order(
        order_id=order_id,
        symbol=symbol,
        side=side,
        qty=qty,
        limit_price=100.0,
        status=status,
        status_code=2,
        filled_qty=filled_qty,
        avg_fill_price=100.0,
        ref=f"plan-{order_id}:1",
        created_at=at,
        updated_at=at,
    )


def _refresh_inputs(
    store: StateStore,
    symbols: tuple[str, ...],
    at: datetime,
    positions: list[Position] | None = None,
) -> None:
    held = positions or []
    mv = sum(p.market_value for p in held)
    store.publish_account(
        [],
        held,
        CashBalance(
            cash=1_000_000 - mv,
            buying_power=2_000_000 - mv,
            total_assets=1_000_000,
            market_value=mv,
        ),
        at=at,
        snapshot=False,
    )
    store.upsert_quotes([_quote(sym, 100.0, at=at) for sym in symbols], received_at=at)


def test_entry_pace_blocks_fourth_new_entry(store: StateStore) -> None:
    symbols = ("US.A", "US.B", "US.C", "US.D")
    engine = RiskEngine(
        store, RiskConfig(max_new_entries_per_window=3, entry_pace_window_minutes=15)
    )
    tradable = set(symbols)

    # 2 filled entries + 1 pending flat TARGET inside 15m exhaust the cap of 3.
    store.apply_orders(
        [
            _order("1", "US.A", OrderSide.BUY, 10, 10, T0 + timedelta(minutes=1)),
            _order("2", "US.B", OrderSide.BUY, 10, 10, T0 + timedelta(minutes=3)),
        ],
        synced_at=T0 + timedelta(minutes=3),
    )
    t3 = T0 + timedelta(minutes=5)
    _refresh_inputs(store, symbols, t3)
    third = engine.evaluate_plan(_target("US.C", 0.05), tradable_symbols=tradable, at=t3)
    t4 = T0 + timedelta(minutes=10)
    _refresh_inputs(store, symbols, t4)
    fourth = engine.evaluate_plan(_target("US.D", 0.05), tradable_symbols=tradable, at=t4)

    assert third.verdict is PlanVerdict.APPROVED
    assert fourth.verdict is PlanVerdict.REJECTED
    assert fourth.rejection_reason is not None
    assert "entry pace limit: 3 new entries in the last 15m (max 3)" in fourth.rejection_reason

    # Once the oldest entry (US.A at T0+1m) ages past 15m, the 4th new entry is allowed.
    t5 = T0 + timedelta(minutes=16)
    _refresh_inputs(store, symbols, t5)
    after_window = engine.evaluate_plan(_target("US.D", 0.05), tradable_symbols=tradable, at=t5)
    assert after_window.verdict is PlanVerdict.APPROVED


def test_entry_pace_allows_adds_revisions_and_exits(store: StateStore) -> None:
    symbols = ("US.NVDA", "US.AAPL", "US.A", "US.B", "US.C")
    tradable = set(symbols)
    cfg = RiskConfig(max_new_entries_per_window=3, entry_pace_window_minutes=15)
    engine = RiskEngine(store, cfg)

    # Partial fills on US.NVDA count once; carried US.AAPL from before the window does not count.
    store.apply_orders(
        [
            _order("0", "US.AAPL", OrderSide.BUY, 5, 5, T0 - timedelta(minutes=30)),
            _order(
                "1",
                "US.NVDA",
                OrderSide.BUY,
                10,
                5,
                T0 + timedelta(minutes=1),
                status=OrderStatus.PARTIALLY_FILLED,
            ),
            _order("2", "US.A", OrderSide.BUY, 5, 5, T0 + timedelta(minutes=2)),
        ],
        synced_at=T0 + timedelta(minutes=2),
    )
    store.apply_orders(
        [_order("1", "US.NVDA", OrderSide.BUY, 10, 10, T0 + timedelta(minutes=2, seconds=5))],
        synced_at=T0 + timedelta(minutes=2, seconds=5),
    )
    held = [
        Position(symbol="US.AAPL", qty=5, avg_cost=100.0, market_value=500.0),
        Position(symbol="US.NVDA", qty=10, avg_cost=100.0, market_value=1_000.0),
        Position(symbol="US.A", qty=5, avg_cost=100.0, market_value=500.0),
    ]
    t3 = T0 + timedelta(minutes=3)
    _refresh_inputs(store, symbols, t3, held)
    # 3rd new entry is US.B (pending flat TARGET) -> cap of 3 reached.
    assert (
        engine.evaluate_plan(_target("US.B", 0.05), tradable_symbols=tradable, at=t3).verdict
        is PlanVerdict.APPROVED
    )
    t4 = T0 + timedelta(minutes=4)
    _refresh_inputs(store, symbols, t4, held)
    assert (
        engine.evaluate_plan(_target("US.C", 0.05), tradable_symbols=tradable, at=t4).verdict
        is PlanVerdict.REJECTED
    )

    # Revising pending flat TARGET (US.B), adding to held (US.NVDA), KEEP, and EXIT stay allowed.
    revise_pending = engine.evaluate_plan(_target("US.B", 0.08), tradable_symbols=tradable, at=t4)
    add_held = engine.evaluate_plan(_target("US.NVDA", 0.10), tradable_symbols=tradable, at=t4)
    keep_flat = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.C",
            stance=PlanStance.KEEP,
            urgency=Urgency.NORMAL,
            confidence=0.6,
            thesis="Wait.",
            invalidation="None.",
            reason="Wait.",
        ),
        tradable_symbols=tradable,
        at=t4,
    )
    exit_held = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.A",
            stance=PlanStance.EXIT,
            urgency=Urgency.IMMEDIATE,
            confidence=1.0,
            thesis="Exit.",
            invalidation="Stop.",
            reason="Exit.",
        ),
        tradable_symbols=tradable,
        at=t4,
        bypass_min_hold=True,
    )
    assert revise_pending.verdict is PlanVerdict.APPROVED
    assert add_held.verdict is PlanVerdict.APPROVED
    assert keep_flat.verdict is PlanVerdict.APPROVED
    assert exit_held.verdict is PlanVerdict.APPROVED

    # max_new_entries_per_window=None disables pacing.
    uncapped = RiskEngine(store, RiskConfig(max_new_entries_per_window=None))
    assert (
        uncapped.evaluate_plan(_target("US.C", 0.05), tradable_symbols=tradable, at=t4).verdict
        is PlanVerdict.APPROVED
    )


def test_entry_pace_carried_adds_vs_close_and_reenter(store: StateStore) -> None:
    symbols = ("US.CARRIED", "US.A", "US.B", "US.C")
    tradable = set(symbols)
    engine = RiskEngine(
        store, RiskConfig(max_new_entries_per_window=3, entry_pace_window_minutes=15)
    )

    # US.CARRIED has no opening BUY fill in store, then adds 5 shares in-window -> 0 entries.
    # US.A buys -> sells to flat -> buys again inside the window -> counts as 2 entries.
    # US.B buys once -> total 3 entries; US.C 4th entry must be blocked.
    store.apply_orders(
        [
            _order("1", "US.CARRIED", OrderSide.BUY, 5, 5, T0 + timedelta(minutes=1)),
            _order("2", "US.A", OrderSide.BUY, 5, 5, T0 + timedelta(minutes=2)),
            _order("3", "US.A", OrderSide.SELL, 5, 5, T0 + timedelta(minutes=3)),
            _order("4", "US.A", OrderSide.BUY, 5, 5, T0 + timedelta(minutes=4)),
            _order("5", "US.B", OrderSide.BUY, 5, 5, T0 + timedelta(minutes=5)),
        ],
        synced_at=T0 + timedelta(minutes=5),
    )
    held = [
        Position(symbol="US.CARRIED", qty=15, avg_cost=100.0, market_value=1_500.0),
        Position(symbol="US.A", qty=5, avg_cost=100.0, market_value=500.0),
        Position(symbol="US.B", qty=5, avg_cost=100.0, market_value=500.0),
    ]
    t6 = T0 + timedelta(minutes=6)
    _refresh_inputs(store, symbols, t6, held)
    blocked = engine.evaluate_plan(_target("US.C", 0.05), tradable_symbols=tradable, at=t6)
    assert blocked.verdict is PlanVerdict.REJECTED
    assert blocked.rejection_reason is not None
    assert "3 new entries" in blocked.rejection_reason

    # Adding further to US.CARRIED (unrecorded opening fill) is still allowed at the cap.
    add_carried = engine.evaluate_plan(
        _target("US.CARRIED", 0.05), tradable_symbols=tradable, at=t6
    )
    assert add_carried.verdict is PlanVerdict.APPROVED


@pytest.mark.parametrize(
    ("prev_close", "open_price", "last_price", "expected_weight"),
    [
        # Day gain +13% (>12%) clamps 10% -> 3%.
        (100.0, 113.0, 113.0, 0.03),
        # Intraday gain +9% (>8%) clamps 10% -> 3%.
        (100.0, 100.0, 109.0, 0.03),
        # Constructive +5% move keeps full 10%.
        (100.0, 102.0, 105.0, 0.10),
    ],
)
def test_extension_cap_clamps_new_entries(
    store: StateStore,
    prev_close: float,
    open_price: float,
    last_price: float,
    expected_weight: float,
) -> None:
    quote = Quote(
        symbol="US.NVDA",
        last_price=last_price,
        prev_close=prev_close,
        open=open_price,
        high=last_price,
        low=open_price,
        volume=100_000,
        ts=T0,
    )
    store.upsert_quotes([quote], received_at=T0)
    ev = RiskEngine(store).evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=last_price * 0.96),
        tradable_symbols={"US.NVDA"},
        at=T0,
    )

    assert ev.verdict is PlanVerdict.APPROVED and ev.plan is not None
    assert ev.plan.approved_weight == pytest.approx(expected_weight)
    if expected_weight < 0.10:
        assert any("extended move cap" in adj for adj in ev.adjustments)


def test_extension_cap_blocks_adds_allows_trims_and_can_disable(store: StateStore) -> None:
    held = Position(symbol="US.NVDA", qty=500, avg_cost=100.0, market_value=56_500.0)
    cash = CashBalance(
        cash=943_500.0, buying_power=1_887_000.0, total_assets=1_000_000.0, market_value=56_500.0
    )
    store.publish_account([], [held], cash, at=T0)
    ext_quote = Quote(
        symbol="US.NVDA",
        last_price=113.0,
        prev_close=100.0,
        open=113.0,
        high=113.0,
        low=112.0,
        volume=100_000,
        ts=T0,
    )
    store.upsert_quotes([ext_quote], received_at=T0)
    engine = RiskEngine(store)

    # Already held at ~5.65% (>= 3% cap): adding is rejected rather than forcing a trim.
    add = engine.evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=108.0),
        tradable_symbols={"US.NVDA"},
        at=T0,
    )
    assert add.verdict is PlanVerdict.REJECTED
    assert add.rejection_reason == "extended move cap blocks adding above current weight"

    # Trimming an extended holding remains allowed.
    trim = engine.evaluate_plan(
        _target("US.NVDA", 0.02, stop_price=108.0),
        tradable_symbols={"US.NVDA"},
        at=T0,
        bypass_min_hold=True,
    )
    assert trim.verdict is PlanVerdict.APPROVED and trim.plan is not None
    assert trim.plan.approved_weight == pytest.approx(0.02)

    # Disabling both thresholds lifts the cap.
    uncapped = RiskEngine(
        store,
        RiskConfig(max_extended_day_gain_pct=None, max_extended_intraday_gain_pct=None),
    )
    allowed = uncapped.evaluate_plan(
        _target("US.NVDA", 0.10, stop_price=108.0),
        tradable_symbols={"US.NVDA"},
        at=T0,
    )
    assert allowed.verdict is PlanVerdict.APPROVED and allowed.plan is not None
    assert allowed.plan.approved_weight == pytest.approx(0.10)


def test_reentry_cooldown_blocks_until_elapsed(store: StateStore) -> None:
    sell_at = T0 + timedelta(minutes=5)
    store.apply_orders(
        [
            _order("1", "US.NVDA", OrderSide.BUY, 10, 10, T0),
            _order("2", "US.NVDA", OrderSide.SELL, 10, 10, sell_at),
            _order("3", "US.AAPL", OrderSide.BUY, 10, 10, sell_at),
        ],
        synced_at=sell_at,
    )
    engine = RiskEngine(store)

    within = sell_at + timedelta(minutes=25)
    _refresh_inputs(store, ("US.NVDA", "US.AAPL"), within)
    blocked = engine.evaluate_plan(
        _target("US.NVDA", 0.05), tradable_symbols={"US.NVDA", "US.AAPL"}, at=within
    )
    assert blocked.verdict is PlanVerdict.REJECTED
    assert blocked.rejection_reason is not None and "re-entry cooldown" in blocked.rejection_reason

    # BUY-only fill on US.AAPL does not trigger re-entry cooldown; adding is allowed.
    aapl_add = engine.evaluate_plan(
        _target("US.AAPL", 0.05, stop_price=97.0),
        tradable_symbols={"US.NVDA", "US.AAPL"},
        at=within,
    )
    assert aapl_add.verdict is PlanVerdict.APPROVED

    # Disabling cooldown allows re-entry immediately.
    no_cooldown = RiskEngine(store, RiskConfig(reentry_cooldown_minutes=None))
    assert (
        no_cooldown.evaluate_plan(
            _target("US.NVDA", 0.05), tradable_symbols={"US.NVDA"}, at=within
        ).verdict
        is PlanVerdict.APPROVED
    )

    after = sell_at + timedelta(minutes=45)
    _refresh_inputs(store, ("US.NVDA",), after)
    allowed = engine.evaluate_plan(_target("US.NVDA", 0.05), tradable_symbols={"US.NVDA"}, at=after)
    assert allowed.verdict is PlanVerdict.APPROVED


def test_overnight_cushion_gate(store: StateStore) -> None:
    held = [Position(symbol="US.NVDA", qty=500, avg_cost=100.0, market_value=50_500.0)]
    _refresh_inputs(store, ("US.NVDA", "US.AAPL"), T0, held)
    store.upsert_quotes(
        [_quote("US.NVDA", 101.0, T0), _quote("US.AAPL", 100.0, T0)], received_at=T0
    )
    engine = RiskEngine(store)

    keep_thin = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            stop_price=97.0,
            hold_overnight=True,
            confidence=0.8,
            thesis="Hold.",
            invalidation="Below 97.",
            reason="Overnight test.",
        ),
        tradable_symbols={"US.NVDA", "US.AAPL"},
        at=T0,
    )
    assert keep_thin.verdict is PlanVerdict.APPROVED and keep_thin.plan is not None
    assert keep_thin.plan.hold_overnight is False
    assert any("cleared hold_overnight" in adj for adj in keep_thin.adjustments)

    target_thin = engine.evaluate_plan(
        _target("US.NVDA", 0.08, stop_price=97.0, hold_overnight=True),
        tradable_symbols={"US.NVDA", "US.AAPL"},
        at=T0,
    )
    assert target_thin.verdict is PlanVerdict.APPROVED and target_thin.plan is not None
    assert target_thin.plan.hold_overnight is False

    # Flat new entry keeps hold_overnight=True.
    flat_new = engine.evaluate_plan(
        _target("US.AAPL", 0.05, stop_price=97.0, hold_overnight=True),
        tradable_symbols={"US.NVDA", "US.AAPL"},
        at=T0,
    )
    assert flat_new.verdict is PlanVerdict.APPROVED and flat_new.plan is not None
    assert flat_new.plan.hold_overnight is True

    # With >= +1.5% profit cushion, hold_overnight=True is preserved.
    t1 = T0 + timedelta(minutes=5)
    _refresh_inputs(store, ("US.NVDA",), t1, held)
    store.upsert_quotes([_quote("US.NVDA", 101.6, t1)], received_at=t1)
    keep_green = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            stop_price=97.0,
            hold_overnight=True,
            confidence=0.8,
            thesis="Hold.",
            invalidation="Below 97.",
            reason="Overnight green.",
        ),
        tradable_symbols={"US.NVDA"},
        at=t1,
    )
    assert keep_green.verdict is PlanVerdict.APPROVED and keep_green.plan is not None
    assert keep_green.plan.hold_overnight is True


def test_keep_stop_and_tp_discipline(store: StateStore) -> None:
    held = [Position(symbol="US.NVDA", qty=500, avg_cost=100.0, market_value=50_250.0)]
    _refresh_inputs(store, ("US.NVDA",), T0, held)
    store.upsert_quotes([_quote("US.NVDA", 100.5, T0)], received_at=T0)
    engine = RiskEngine(store)

    # Seed prior plan with structural stop 97.0 and TP 110.0.
    seed = engine.evaluate_plan(
        _target("US.NVDA", 0.05, stop_price=97.0, take_profit_price=110.0),
        tradable_symbols={"US.NVDA"},
        at=T0,
    )
    assert seed.verdict is PlanVerdict.APPROVED

    # Premature tight stop (99.5, 1.0% buffer < 1.5%) and lowered TP (101.0, +1.0% < +2.0%)
    # are rejected in place and preserved at prior values while uPnL is +0.5% (< +2.0%).
    tight = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            stop_price=99.5,
            take_profit_price=101.0,
            confidence=0.7,
            thesis="Hold.",
            invalidation="Below 99.5.",
            reason="Tighten early.",
        ),
        tradable_symbols={"US.NVDA"},
        at=T0,
    )
    assert tight.verdict is PlanVerdict.APPROVED and tight.plan is not None
    assert tight.plan.stop_price == 97.0
    assert tight.plan.take_profit_price == 110.0
    assert any("preserved stop_price 97.0" in adj for adj in tight.adjustments)
    assert any("preserved take_profit_price 110.0" in adj for adj in tight.adjustments)

    # Tightening outside the 1.5% buffer (98.0 is 2.49% below 100.5) is allowed.
    wide_trail = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            stop_price=98.0,
            take_profit_price=102.5,
            confidence=0.7,
            thesis="Hold.",
            invalidation="Below 98.0.",
            reason="Trail outside noise.",
        ),
        tradable_symbols={"US.NVDA"},
        at=T0,
    )
    assert wide_trail.verdict is PlanVerdict.APPROVED and wide_trail.plan is not None
    assert wide_trail.plan.stop_price == 98.0
    assert wide_trail.plan.take_profit_price == 102.5

    # Once uPnL >= +2.0% (102.5), tightening inside 1.5% buffer (101.5) is allowed.
    t1 = T0 + timedelta(minutes=5)
    _refresh_inputs(store, ("US.NVDA",), t1, held)
    store.upsert_quotes([_quote("US.NVDA", 102.5, t1)], received_at=t1)
    green_trail = engine.evaluate_plan(
        PlanUpdate(
            symbol="US.NVDA",
            stance=PlanStance.KEEP,
            stop_price=101.5,
            take_profit_price=102.0,
            confidence=0.8,
            thesis="Hold winner.",
            invalidation="Below 101.5.",
            reason="Trail winner.",
        ),
        tradable_symbols={"US.NVDA"},
        at=t1,
    )
    assert green_trail.verdict is PlanVerdict.APPROVED and green_trail.plan is not None
    assert green_trail.plan.stop_price == 101.5
    assert green_trail.plan.take_profit_price == 102.0
