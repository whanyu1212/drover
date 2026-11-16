from datetime import UTC, datetime
from typing import Any

import pytest

from drover.agent.decision import (
    DECISION_TOOLS,
    SUBMIT_PLAN,
    SymbolContext,
    build_prompt,
    decision_role,
    submit_plan_tool,
)
from drover.core.models import (
    Bar,
    BarInterval,
    CashBalance,
    PendingTrigger,
    PlanStance,
    PlanUpdate,
    PortfolioRiskMode,
    Position,
    Quote,
    SymbolPlan,
    TriggerType,
    Urgency,
    WatchlistEntry,
)

CLOSE = datetime(2026, 11, 13, 21, 0, tzinfo=UTC)

TARGET: dict[str, Any] = {
    "symbol": "US.AAPL",
    "stance": "TARGET",
    "target_weight": 0.12,
    "urgency": "IMMEDIATE",
    "limit_band": [355.8, 357.0],
    "stop_price": 352.0,
    "watch_levels": [360.0],
    "hold_overnight": False,
    "confidence": 0.75,
    "thesis": "Cleared 356 consolidation on rising volume with QQQ leading.",
    "invalidation": "15m close back below 355.0.",
    "reason": "Open 12% position above 356 watch level.",
}


def test_role_exposes_only_mediated_drover_tools() -> None:
    assert SUBMIT_PLAN in DECISION_TOOLS
    assert not {name for name in DECISION_TOOLS if "sim_trade" in name or "trading" in name}


def test_lane_budgets_match_spec() -> None:
    lane1 = decision_role({"US.AAPL"}, lane=1)
    lane2 = decision_role({"US.AAPL"}, lane=2)

    assert (lane1.max_turns, lane1.timeout_s) == (12, 75.0)
    assert (lane2.max_turns, lane2.timeout_s) == (6, 30.0)


@pytest.mark.parametrize(
    ("tool", "args", "denied"),
    [
        ("get_market_context", {"symbols": ["US.AAPL", "US.SPY", "US.SOXX"]}, False),
        ("get_market_context", {"symbols": [f"US.S{i}" for i in range(10)]}, False),
        ("get_market_context", {"symbols": [f"US.S{i}" for i in range(11)]}, True),
        ("get_order_book", {"symbol": "US.NVDA"}, False),
        ("get_market_context", {"symbols": ["HK.00700"]}, True),
        ("get_market_context", {"symbols": ["US.AAPL"], "count": 100}, False),
        ("get_market_context", {"symbols": ["US.AAPL"], "count": 150}, True),
        ("submit_plan", {"symbol": "US.AAPL"}, False),
        ("submit_plan", {"symbol": "US.SPY"}, True),
    ],
)
def test_reads_allow_any_us_symbol_while_plans_require_tradable(
    tool: str, args: dict[str, Any], denied: bool
) -> None:
    role = decision_role({"US.AAPL"})

    assert (role.check_args(tool, args) is not None) is denied


async def test_submit_plan_replaces_same_symbol_within_run() -> None:
    accepted: list[PlanUpdate] = []
    rejected: list[str] = []
    submit = submit_plan_tool(accepted, rejected)

    first = await submit.handler(TARGET)
    revised = await submit.handler(
        {
            **TARGET,
            "stance": "KEEP",
            "target_weight": None,
            "limit_band": None,
            "stop_price": 353.5,
            "reason": "Keep flat and tighten watch.",
        }
    )

    assert not first.get("is_error") and not revised.get("is_error")
    assert "Recorded TARGET 12.0% US.AAPL" in first["content"][0]["text"]
    assert "Recorded KEEP US.AAPL." in revised["content"][0]["text"]
    assert len(accepted) == 1
    assert (accepted[0].stance, accepted[0].stop_price) == (PlanStance.KEEP, 353.5)
    assert rejected == []


async def test_invalid_plan_submission_explained() -> None:
    accepted: list[PlanUpdate] = []
    rejected: list[str] = []
    submit = submit_plan_tool(accepted, rejected)

    reply = await submit.handler({**TARGET, "stop_price": None})

    assert reply["is_error"] is True
    assert "stop_price" in reply["content"][0]["text"]
    assert accepted == []
    assert len(rejected) == 1


def test_prompt_renders_regime_triggers_and_prior_plan() -> None:
    aapl_quote = Quote(
        symbol="US.AAPL",
        last_price=356.27,
        prev_close=354.88,
        open=357.96,
        high=360.83,
        low=355.75,
        volume=40_027_467,
        ts=CLOSE,
    )
    spy_quote = Quote(
        symbol="US.SPY",
        last_price=755.50,
        prev_close=750.00,
        open=751.0,
        high=756.0,
        low=750.5,
        volume=50_000_000,
        ts=CLOSE,
    )
    bar = Bar(
        symbol="US.AAPL",
        interval=BarInterval.M15,
        end=CLOSE,
        open=356.04,
        high=356.94,
        low=355.75,
        close=356.27,
        volume=9_289_916,
    )
    trigger = PendingTrigger(
        type=TriggerType.PRICE_BREAK,
        symbol="US.AAPL",
        ts=CLOSE,
        details={"level": 356.0},
    )
    prior = SymbolPlan(
        plan_id=7,
        symbol="US.AAPL",
        stance=PlanStance.TARGET,
        requested_weight=0.10,
        approved_weight=0.10,
        urgency=Urgency.NORMAL,
        stop_price=351.0,
        watch_levels=(356.0, 360.0),
        hold_overnight=False,
        confidence=0.7,
        thesis="Accumulating above 355 base.",
        invalidation="Loss of 351.",
        reason="Initial entry.",
        updated_at=CLOSE,
    )
    cash = CashBalance(
        cash=900_000, buying_power=1_800_000, total_assets=1_000_000, market_value=100_000
    )
    held = Position(symbol="US.AAPL", qty=280, avg_cost=355.0, market_value=99_755.6)

    prompt = build_prompt(
        [
            SymbolContext(
                symbol="US.AAPL",
                quote=aapl_quote,
                bars=[bar],
                triggers=[trigger],
                prior_plan=prior,
            ),
            SymbolContext(
                symbol="US.NVDA",
                quote=None,
                watchlist_entry=WatchlistEntry(
                    symbol="US.NVDA",
                    thesis="Break above 142.",
                    watch_levels=(142.0,),
                    stop_price=138.0,
                    screen_score=0.88,
                ),
            ),
        ],
        at=CLOSE,
        cash=cash,
        positions=[held],
        regime_quotes=[spy_quote],
        risk_mode=PortfolioRiskMode.DEFENSIVE,
    )

    assert "Risk mode: DEFENSIVE" in prompt
    assert "gross exposure 10.0% (1 positions)" in prompt
    assert "Market regime: SPY 755.50 (+0.73%)" in prompt
    assert "(+0.39% vs 354.88)" in prompt
    assert "PRICE_BREAK@Fri 13 Nov 16:00 ET {'level': 356.0}" in prompt
    assert "Position: 280 shares @ avg 355.00 (mv $99,755.60, weight 10.0%)" in prompt
    assert "Active plan (#7): stance=TARGET, approved_weight=0.1, stop=351.0" in prompt
    assert "Accumulating above 355 base." in prompt
    assert "Position: flat (0 shares)" in prompt
    assert (
        "Watchlist thesis (score 0.88, watch [142.0], seed stop 138.0): Break above 142." in prompt
    )
