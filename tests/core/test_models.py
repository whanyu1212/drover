from datetime import UTC, date, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from drover.core.models import (
    BookLevel,
    OrderBookSnapshot,
    OrderRequest,
    OrderSide,
    PlanStance,
    PlanUpdate,
    ScreenFilter,
    SymbolPlan,
    Urgency,
    WatchlistCandidate,
    WatchlistEntry,
    WatchlistSubmission,
)

T0 = datetime(2026, 11, 16, 15, 0, tzinfo=UTC)

TARGET_PLAN: dict[str, Any] = {
    "symbol": "US.NVDA",
    "stance": "TARGET",
    "target_weight": 0.12,
    "urgency": "IMMEDIATE",
    "limit_band": (141.8, 143.0),
    "stop_price": 138.8,
    "take_profit_price": 152.0,
    "watch_levels": (146.5, 150.0),
    "hold_overnight": False,
    "confidence": 0.8,
    "thesis": "Cleared opening range high on 4x volume with sector confirmation.",
    "invalidation": "15m close back below 140.5 or hard stop at 138.8.",
    "reason": "Open 12% position on confirmed breakout.",
}


def test_accepts_valid_stances() -> None:
    target = PlanUpdate.model_validate(
        {
            **TARGET_PLAN,
            "stop_price": 0.2,
            "limit_band": (0.5, 0.5),
            "watch_levels": (0.5, 146.5),
        }
    )
    keep = PlanUpdate.model_validate(
        {
            **TARGET_PLAN,
            "stance": "KEEP",
            "target_weight": None,
            "limit_band": None,
            "hold_overnight": True,
        }
    )
    exit_plan = PlanUpdate.model_validate(
        {
            **TARGET_PLAN,
            "stance": "EXIT",
            "target_weight": None,
            "limit_band": None,
            "stop_price": None,
            "take_profit_price": None,
        }
    )

    assert (target.stance, target.urgency) == (PlanStance.TARGET, Urgency.IMMEDIATE)
    assert (keep.stance, keep.target_weight, keep.hold_overnight) == (PlanStance.KEEP, None, True)
    assert exit_plan.stance is PlanStance.EXIT


@pytest.mark.parametrize(
    "overrides",
    [
        {"target_weight": None},
        {"target_weight": 0.0},
        {"target_weight": 1.2},
        {"stop_price": None},
        {"stance": "KEEP", "target_weight": 0.10},
        {"stance": "EXIT", "target_weight": 0.05},
        {"stance": "EXIT", "target_weight": 0.0, "hold_overnight": True},
        {"limit_band": (145.0, 142.0)},
        {"limit_band": (0.0, 142.0)},
        {"stop_price": 141.8, "limit_band": (141.8, 143.0)},
        {"stop_price": 148.0, "take_profit_price": 148.0, "limit_band": None},
        {"watch_levels": (145.0, -1.0)},
        {"watch_levels": (145.0, float("nan"))},
        {"watch_levels": (float("inf"),)},
        {"limit_band": (float("nan"), 143.0)},
        {"limit_band": (141.8, float("inf"))},
        {"stop_price": float("inf"), "limit_band": None, "take_profit_price": None},
        {"take_profit_price": float("inf")},
        {"confidence": 1.5},
        {"thesis": ""},
        {"invalidation": ""},
        {"reason": ""},
    ],
)
def test_rejects_inconsistent_plan_update(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PlanUpdate.model_validate({**TARGET_PLAN, **overrides})


def test_order_book_spread_bps() -> None:
    book = OrderBookSnapshot(
        symbol="US.AAPL",
        bids=(BookLevel(price=199.90, volume=500),),
        asks=(BookLevel(price=200.10, volume=400),),
        ts=T0,
    )
    one_sided = OrderBookSnapshot(
        symbol="US.AAPL", bids=(BookLevel(price=199.90, volume=500),), ts=T0
    )

    assert book.spread_bps == pytest.approx(10.0)
    assert one_sided.spread_bps is None


def test_rejects_negative_watchlist_level() -> None:
    with pytest.raises(ValidationError):
        WatchlistEntry(
            symbol="US.AAPL",
            thesis="Breakout candidate.",
            watch_levels=(185.0, 0.0),
            screen_score=0.8,
        )


@pytest.mark.parametrize(
    "overrides",
    [{"limit_price": 1.005}, {"ref": "x" * 101}, {"qty": 0}],
)
def test_rejects_bad_order_request(overrides: dict[str, Any]) -> None:
    request: dict[str, Any] = {
        "symbol": "US.AAPL",
        "side": OrderSide.BUY,
        "qty": 1,
        "limit_price": 1.0,
        "ref": "plan-1:1",
    }
    with pytest.raises(ValidationError):
        OrderRequest.model_validate({**request, **overrides})


@pytest.mark.parametrize(
    "overrides",
    [
        {"min_price": 50.0, "max_price": 20.0},
        {"min_market_cap": 5e9, "max_market_cap": 1e9},
        {"min_change_1d_pct": 5.0, "max_change_1d_pct": 2.0},
    ],
)
def test_rejects_inverted_screen_filter_bounds(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ScreenFilter.model_validate(overrides)


def test_watchlist_candidate_validates_prefix_and_stop_below_ceiling() -> None:
    # Stop sitting between pullback level (137.5) and breakout level (142.0) is valid.
    candidate = WatchlistCandidate(
        symbol="US.NVDA",
        thesis="Breakout above 142 or pullback support at 137.5.",
        watch_levels=(142.0, 137.5),
        stop_price=138.8,
        screen_score=0.88,
    )
    entry = candidate.to_entry()
    assert isinstance(entry, WatchlistEntry)
    assert (entry.symbol, entry.stop_price, entry.watch_levels) == (
        "US.NVDA",
        138.8,
        (142.0, 137.5),
    )
    sub = WatchlistSubmission(entries=(candidate,), summary="Semis leader")
    assert len(sub.entries) == 1

    with pytest.raises(ValidationError):
        WatchlistCandidate(
            symbol="NVDA",
            thesis="Missing US prefix.",
            watch_levels=(142.0,),
            screen_score=0.8,
        )
    with pytest.raises(ValidationError):
        WatchlistCandidate(
            symbol="US.NVDA",
            thesis="Stop above watch ceiling.",
            watch_levels=(142.0, 137.5),
            stop_price=142.0,
            screen_score=0.8,
        )


@pytest.mark.parametrize(
    ("updated_at", "hold", "session"),
    [
        (datetime(2026, 11, 16, 13, 0, tzinfo=UTC), True, date(2026, 11, 16)),  # Mon pre-open
        # A pre-close review that finishes just after the close still covers that close.
        (datetime(2026, 11, 16, 21, 0, 20, tzinfo=UTC), True, date(2026, 11, 16)),
        (datetime(2026, 11, 14, 15, 0, tzinfo=UTC), True, date(2026, 11, 16)),  # Saturday
        (datetime(2026, 11, 26, 15, 0, tzinfo=UTC), True, date(2026, 11, 27)),  # Thanksgiving
        (datetime(2026, 11, 16, 13, 0, tzinfo=UTC), False, None),
    ],
)
def test_overnight_approval_session(updated_at: datetime, hold: bool, session: date | None) -> None:
    """An approval covers the close of its New York trading date, or the next session's."""
    plan = SymbolPlan(
        plan_id=1,
        symbol="US.NVDA",
        stance=PlanStance.KEEP,
        stop_price=135.0,
        hold_overnight=hold,
        confidence=0.8,
        thesis="t",
        invalidation="i",
        reason="r",
        updated_at=updated_at,
    )

    assert plan.overnight_session == session
