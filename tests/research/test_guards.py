import re
from datetime import UTC, datetime, timedelta

import pytest

from drover.core.models import Fill, OrderSide, PlanStance, Position, SymbolPlan, Urgency
from drover.research.guards import (
    Guard,
    RoundTrip,
    apply_guard,
    build_round_trips,
    entry_pace,
    pause_after_stops,
    sector_limit,
)

OPEN = datetime(2026, 11, 19, 14, 30, tzinfo=UTC)  # 09:30 ET
STOP_REASON = "Lane 0 stop_loss triggered at 95.0 (level 96.0)."
BUY, SELL = OrderSide.BUY, OrderSide.SELL


def _at(minute: float) -> datetime:
    return OPEN + timedelta(minutes=minute)


def _fill(
    symbol: str, side: OrderSide, qty: int, price: float, minute: float, plan_id: int = 1
) -> Fill:
    return Fill(
        order_id=f"o-{symbol}-{minute}",
        symbol=symbol,
        side=side,
        qty=qty,
        price=price,
        ts=_at(minute),
        ref=f"plan-{plan_id}:1",
    )


def _plan(plan_id: int, reason: str) -> SymbolPlan:
    return SymbolPlan(
        plan_id=plan_id,
        symbol="US.AMD",
        stance=PlanStance.EXIT,
        approved_weight=0.0,
        urgency=Urgency.IMMEDIATE,
        confidence=1.0,
        thesis="t",
        invalidation="i",
        reason=reason,
        updated_at=OPEN,
    )


def _trip(
    symbol: str,
    entry: float,
    exit_: float | None = None,
    *,
    stopped: bool = False,
    carried: bool = False,
) -> RoundTrip:
    return RoundTrip(
        symbol=symbol,
        entry_at=_at(entry),
        exit_at=None if exit_ is None else _at(exit_),
        qty=10,
        pnl=-1.0,
        stopped=stopped,
        carried=carried,
    )


def _held(symbol: str, qty: int, avg_cost: float) -> Position:
    return Position(symbol=symbol, qty=qty, avg_cost=avg_cost, market_value=0.0)


def _blocked(guard: Guard, admitted: list[RoundTrip], entry: float, symbol: str = "US.X") -> bool:
    return guard(admitted, _trip(symbol, entry))


# Round trips


def test_partial_sells_stay_one_trip() -> None:
    fills = [
        _fill("US.AMD", BUY, 10, 100.0, 1),
        _fill("US.AMD", BUY, 5, 102.0, 2),
        _fill("US.AMD", SELL, 8, 104.0, 3),
        _fill("US.AMD", SELL, 7, 101.0, 4),
    ]

    (trip,) = build_round_trips(fills, [], {})

    assert (trip.entry_at, trip.exit_at, trip.qty) == (_at(1), _at(4), 15)
    assert trip.pnl == pytest.approx(8 * 104 + 7 * 101 - 10 * 100 - 5 * 102)
    assert not trip.stopped


def test_reentry_makes_second_trip() -> None:
    fills = [
        _fill("US.AMD", BUY, 10, 100.0, 1),
        _fill("US.NVDA", BUY, 4, 50.0, 2),
        _fill("US.AMD", SELL, 10, 99.0, 3),
        _fill("US.NVDA", SELL, 4, 52.0, 4),
        _fill("US.AMD", BUY, 3, 98.0, 5),
        _fill("US.AMD", SELL, 3, 100.0, 6),
    ]

    trips = build_round_trips(fills, [], {})

    assert [(t.symbol, t.entry_at, t.exit_at, t.qty) for t in trips] == [
        ("US.AMD", _at(1), _at(3), 10),
        ("US.NVDA", _at(2), _at(4), 4),
        ("US.AMD", _at(5), _at(6), 3),
    ]
    assert [t.pnl for t in trips] == pytest.approx([-10.0, 8.0, 6.0])


def test_open_trip_marked_to_market() -> None:
    fills = [_fill("US.AMD", BUY, 10, 100.0, 1), _fill("US.AMD", SELL, 4, 103.0, 2)]

    (trip,) = build_round_trips(fills, [], {"US.AMD": 97.0, "US.NVDA": 1.0})

    assert (trip.exit_at, trip.qty, trip.stopped) == (None, 10, False)
    assert trip.pnl == pytest.approx(4 * 103 + 6 * 97 - 10 * 100)


def test_missing_mark_raises() -> None:
    fills = [_fill("US.AMD", BUY, 10, 100.0, 1)]

    with pytest.raises(ValueError, match=r"US\.AMD"):
        build_round_trips(fills, [], {"US.NVDA": 1.0})


@pytest.mark.parametrize(
    ("closing_plan", "stopped"),
    [(7, True), (8, False), (9, False)],  # stop plan, agent exit, plan not in the revisions
)
def test_stopped_from_closing_plan(closing_plan: int, stopped: bool) -> None:
    plans = [_plan(6, "Agent: open."), _plan(7, STOP_REASON), _plan(8, "Agent: exit.")]
    fills = [
        _fill("US.AMD", BUY, 10, 100.0, 1, plan_id=6),
        _fill("US.AMD", SELL, 4, 99.0, 2, plan_id=7),  # a stop's partial fill does not close
        _fill("US.AMD", SELL, 6, 98.0, 3, plan_id=closing_plan),
    ]

    (trip,) = build_round_trips(fills, plans, {})

    assert trip.stopped is stopped


@pytest.mark.parametrize(
    "fills",
    [
        [_fill("US.AMD", SELL, 1, 100.0, 1)],
        [_fill("US.AMD", BUY, 5, 100.0, 1), _fill("US.AMD", SELL, 6, 100.0, 2)],
    ],
    ids=["no-position", "oversold"],
)
def test_unbacked_sell_raises(fills: list[Fill]) -> None:
    with pytest.raises(ValueError, match=re.escape(fills[-1].order_id)):
        build_round_trips(fills, [], {})


def test_bad_closing_ref_raises() -> None:
    closing = _fill("US.AMD", SELL, 10, 100.0, 2).model_copy(update={"ref": "manual"})

    with pytest.raises(ValueError, match=re.escape(closing.order_id)):
        build_round_trips([_fill("US.AMD", BUY, 10, 100.0, 1), closing], [], {})


@pytest.mark.parametrize(("closing_plan", "stopped"), [(7, True), (8, False)])
def test_carried_trip_closes_today(closing_plan: int, stopped: bool) -> None:
    plans = [_plan(7, STOP_REASON), _plan(8, "Agent: exit.")]
    fills = [_fill("US.AMD", SELL, 10, 95.0, 20, plan_id=closing_plan)]

    (trip,) = build_round_trips(
        fills, plans, {}, opening=[_held("US.AMD", 10, 100.0)], opened_at=_at(0)
    )

    assert (trip.carried, trip.entry_at, trip.exit_at, trip.qty) == (True, _at(0), _at(20), 10)
    assert trip.pnl == pytest.approx(10 * 95 - 10 * 100)
    assert trip.stopped is stopped


def test_buy_joins_carried_then_reentry_is_new() -> None:
    fills = [
        _fill("US.AMD", BUY, 5, 104.0, 5),
        _fill("US.AMD", SELL, 15, 103.0, 10),
        _fill("US.AMD", BUY, 4, 102.0, 20),
    ]
    opening = [_held("US.AMD", 10, 100.0), _held("US.NVDA", 0, 50.0)]  # NVDA: closed, at zero

    carried, reentry = build_round_trips(
        fills, [], {"US.AMD": 101.0}, opening=opening, opened_at=_at(0)
    )

    assert (carried.carried, carried.qty, carried.exit_at) == (True, 15, _at(10))
    assert carried.pnl == pytest.approx(15 * 103 - 10 * 100 - 5 * 104)
    assert (reentry.carried, reentry.entry_at, reentry.exit_at) == (False, _at(20), None)
    assert reentry.pnl == pytest.approx(4 * (101 - 102))


def test_carried_open_is_marked() -> None:
    (trip,) = build_round_trips(
        [], [], {"US.AMD": 97.0}, opening=[_held("US.AMD", 10, 100.0)], opened_at=_at(0)
    )

    assert (trip.carried, trip.exit_at, trip.pnl) == (True, None, pytest.approx(-30.0))


@pytest.mark.parametrize(
    ("opening", "opened_at", "message"),
    [
        ([_held("US.AMD", -5, 100.0)], _at(0), "US.AMD is short"),
        ([_held("US.AMD", 5, 100.0)], None, "opened_at"),
    ],
    ids=["short", "no-open-time"],
)
def test_bad_opening_raises(
    opening: list[Position], opened_at: datetime | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_round_trips([], [], {"US.AMD": 1.0}, opening=opening, opened_at=opened_at)


# Guards


@pytest.mark.parametrize(("stops", "blocked"), [(1, False), (2, True), (3, True)])
def test_stops_block_at_threshold(stops: int, blocked: bool) -> None:
    admitted = [_trip("US.A", 0, 10 + i, stopped=True) for i in range(stops)]
    admitted.append(_trip("US.B", 0, 5))  # closed but not stopped: never counts

    assert _blocked(pause_after_stops(2, None), admitted, 300) is blocked


def test_later_stop_not_counted() -> None:
    """A stop that exits after the candidate's entry has not happened yet."""
    admitted = [_trip("US.A", 0, 10, stopped=True), _trip("US.B", 0, 31, stopped=True)]
    guard = pause_after_stops(2, None)

    assert not _blocked(guard, admitted, 30)
    assert _blocked(guard, admitted, 31)


@pytest.mark.parametrize(("entry", "blocked"), [(19, False), (25, True), (39.9, True), (40, False)])
def test_stop_pause_expires(entry: float, blocked: bool) -> None:
    """Stops at minutes 10 and 20 with a 30-minute pause: blocked until the first ages out."""
    admitted = [_trip("US.A", 0, 10, stopped=True), _trip("US.B", 0, 20, stopped=True)]

    assert _blocked(pause_after_stops(2, timedelta(minutes=30)), admitted, entry) is blocked


@pytest.mark.parametrize(
    ("entries", "blocked"),
    [([1, 5], False), ([1, 5, 9], True), ([-6, 5, 9], False)],  # -6 is outside the window
)
def test_pace_blocks_at_threshold(entries: list[float], blocked: bool) -> None:
    admitted = [_trip("US.A", e) for e in entries]

    assert _blocked(entry_pace(3, timedelta(minutes=15)), admitted, 9) is blocked


SECTORS = {"US.AMD": "semis", "US.NVDA": "semis", "US.AVGO": "semis", "US.CRWD": "cyber"}


@pytest.mark.parametrize(
    ("admitted", "blocked"),
    [
        ([_trip("US.AMD", 0), _trip("US.NVDA", 1)], True),
        ([_trip("US.AMD", 0), _trip("US.CRWD", 1)], False),  # other sector
        ([_trip("US.AMD", 0), _trip("US.NVDA", 1, 10)], False),  # closed by the entry
        ([_trip("US.AMD", 0), _trip("US.NVDA", 1, 11)], True),  # still open at the entry
        ([_trip("US.AMD", 0), _trip("US.TSLA", 1)], False),  # unmapped admitted trip
    ],
)
def test_sector_limit_counts_open(admitted: list[RoundTrip], blocked: bool) -> None:
    assert _blocked(sector_limit(2, SECTORS), admitted, 10, "US.AVGO") is blocked


def test_sector_ignores_unmapped_candidate() -> None:
    admitted = [_trip("US.TSLA", 0), _trip("US.RIVN", 1)]

    assert not _blocked(sector_limit(1, SECTORS), admitted, 10, "US.LCID")


def test_pace_ignores_carried() -> None:
    admitted = [_trip("US.A", 0, carried=True), _trip("US.B", 0, carried=True), _trip("US.C", 1)]
    guard = entry_pace(2, timedelta(minutes=15))

    assert not _blocked(guard, admitted, 5)
    assert _blocked(guard, [*admitted, _trip("US.D", 2)], 5)


def test_sector_counts_carried() -> None:
    admitted = [_trip("US.AMD", 0, carried=True), _trip("US.NVDA", 1)]

    assert _blocked(sector_limit(2, SECTORS), admitted, 10, "US.AVGO")


def test_carried_stop_counts() -> None:
    admitted = [
        _trip("US.A", 0, 10, stopped=True, carried=True),
        _trip("US.B", 1, 20, stopped=True),
    ]

    assert _blocked(pause_after_stops(2, None), admitted, 30)


# apply_guard


def test_blocked_trip_not_counted_later() -> None:
    """With one entry per 10 minutes: minute 0 admitted, 5 blocked, 12 admitted only because
    the blocked minute-5 entry is not part of the admitted history."""
    trips = [_trip("US.C", 12), _trip("US.A", 0), _trip("US.B", 5), _trip("US.D", 15)]

    outcome = apply_guard(trips, entry_pace(1, timedelta(minutes=10)))

    assert [t.symbol for t in outcome.admitted] == ["US.A", "US.C"]
    assert [t.symbol for t in outcome.blocked] == ["US.B", "US.D"]


def test_outcome_splits_pnl() -> None:
    trips = [
        _trip("US.A", 0, 10, stopped=True).model_copy(update={"pnl": -100.0}),
        _trip("US.B", 11, 20, stopped=True).model_copy(update={"pnl": -50.0}),
        _trip("US.C", 21).model_copy(update={"pnl": -30.0}),
        _trip("US.D", 22).model_copy(update={"pnl": 40.0}),
    ]

    outcome = apply_guard(trips, pause_after_stops(2, None))

    assert [t.symbol for t in outcome.blocked] == ["US.C", "US.D"]
    assert (outcome.pnl, outcome.blocked_pnl) == (-150.0, 10.0)


def test_carried_seen_by_entry_at_open() -> None:
    """An entry filled exactly at the open is judged with the carried holding already held,
    whatever order the trips arrive in."""
    trips = [_trip("US.NVDA", 0, 5), _trip("US.AMD", 0, carried=True)]

    outcome = apply_guard(trips, sector_limit(1, SECTORS))

    assert [t.symbol for t in outcome.admitted] == ["US.AMD"]
    assert [t.symbol for t in outcome.blocked] == ["US.NVDA"]


def test_carried_admitted_not_in_pnl() -> None:
    """A guard that blocks everything still admits the carried trip, and the carried trip's
    stop still counts toward the later decision; only today's entries make up the P&L."""
    trips = [
        _trip("US.A", 0, 10, stopped=True, carried=True).model_copy(update={"pnl": -100.0}),
        _trip("US.B", 1, 12).model_copy(update={"pnl": 20.0}),
        _trip("US.C", 15).model_copy(update={"pnl": -30.0}),
    ]

    everything = apply_guard(trips, lambda admitted, candidate: True)
    after_stop = apply_guard(trips, pause_after_stops(1, None))

    assert [t.symbol for t in everything.admitted] == ["US.A"]
    assert (everything.pnl, everything.blocked_pnl) == (0.0, -10.0)
    assert [t.symbol for t in after_stop.admitted] == ["US.A", "US.B"]
    assert (after_stop.pnl, after_stop.blocked_pnl) == (20.0, -30.0)


def test_agent_stop_reason_not_counted_as_stop() -> None:
    fills = [
        _fill("US.AMD", BUY, 10, 100.0, 1, plan_id=1),
        _fill("US.AMD", SELL, 10, 99.0, 2, plan_id=2),
        _fill("US.NVDA", BUY, 10, 100.0, 3, plan_id=3),
        _fill("US.NVDA", SELL, 10, 99.0, 4, plan_id=4),
    ]
    plans = [
        _plan(2, STOP_REASON).model_copy(update={"originating_run_id": 42}),
        _plan(4, STOP_REASON).model_copy(update={"symbol": "US.NVDA", "stance": PlanStance.KEEP}),
    ]

    trips = build_round_trips(fills, plans, {})

    assert [trip.stopped for trip in trips] == [False, False]
