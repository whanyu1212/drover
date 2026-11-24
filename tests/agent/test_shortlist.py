from datetime import UTC, datetime
from typing import Any

import pytest

from drover.agent.decision import DECISION_TOOLS, SUBMIT_PLAN, decision_role
from drover.agent.runtime import AgentRole, PermissionGate, drover_tool
from drover.agent.shortlist import (
    SHORTLIST_SYSTEM_PROMPT,
    SHORTLIST_TOOLS,
    SUBMIT_WATCHLIST,
    build_shortlist_prompt,
    shortlist_role,
    submit_watchlist_tool,
)
from drover.agent.tools import GET_ORDER_BOOK, GET_SECTOR_MOVERS, RUN_BACKTEST, SCREEN_MARKET
from drover.core.models import (
    CashBalance,
    MacroEvent,
    PortfolioRiskMode,
    Position,
    Quote,
    SectorMover,
    WatchlistEntry,
    WatchlistSubmission,
)
from drover.screener.ranker import RankedCandidate

OPEN_0845 = datetime(2026, 11, 16, 13, 45, tzinfo=UTC)


def _candidate_payload(symbol: str, score: float = 0.85, stop: float = 95.0) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "thesis": f"Strong relative volume breakout candidate in {symbol}.",
        "watch_levels": [105.0, 98.0],
        "stop_price": stop,
        "screen_score": score,
    }


def test_shortlist_role_toolset_and_limits() -> None:
    role: AgentRole = shortlist_role()

    assert role.name == "shortlist"
    assert (role.max_turns, role.timeout_s) == (12, 180.0)
    assert {SCREEN_MARKET, GET_SECTOR_MOVERS, RUN_BACKTEST, SUBMIT_WATCHLIST} <= SHORTLIST_TOOLS
    assert GET_ORDER_BOOK not in SHORTLIST_TOOLS
    assert SUBMIT_PLAN not in SHORTLIST_TOOLS
    assert RUN_BACKTEST not in DECISION_TOOLS

    from drover.agent.runtime import AgentRun

    run = AgentRun()
    gate = PermissionGate(role, run)
    dec_gate = PermissionGate(decision_role(["US.NVDA"]), run)
    assert gate.decide(drover_tool(GET_ORDER_BOOK), {"symbol": "US.NVDA"}) is not None
    assert gate.decide(drover_tool(SUBMIT_PLAN), {"symbol": "US.NVDA"}) is not None
    assert gate.decide(drover_tool(SCREEN_MARKET), {"limit": 20}) is None
    assert (
        gate.decide(drover_tool(RUN_BACKTEST), {"symbol": "US.NVDA", "preset": "orb_breakout"})
        is None
    )
    assert (
        gate.decide(drover_tool(RUN_BACKTEST), {"symbol": "HK.00700", "preset": "orb_breakout"})
        is not None
    )
    assert (
        dec_gate.decide(drover_tool(RUN_BACKTEST), {"symbol": "US.NVDA", "preset": "orb_breakout"})
        is not None
    )
    assert gate.decide(drover_tool("get_market_context"), {"symbols": ["HK.00700"]}) is not None


@pytest.mark.parametrize(
    ("entries", "denied"),
    [
        ([_candidate_payload(f"US.S{i}") for i in range(8)], False),
        ([_candidate_payload(f"US.S{i}") for i in range(7)], True),
        ([_candidate_payload(f"US.S{i}") for i in range(13)], True),
        ([_candidate_payload(f"US.S{i}") for i in range(7)] + [_candidate_payload("NVDA")], True),
        ([_candidate_payload(f"US.S{i}") for i in range(7)] + [_candidate_payload("US.SPY")], True),
    ],
)
def test_shortlist_role_gates_submit_watchlist_bounds(
    entries: list[dict[str, Any]], denied: bool
) -> None:
    role = shortlist_role(min_picks=8, max_picks=12)

    assert (role.check_args(SUBMIT_WATCHLIST, {"entries": entries}) is not None) is denied


async def test_submit_watchlist_tool_validates_and_rejects_duplicates() -> None:
    accepted: list[WatchlistSubmission] = []
    rejected: list[str] = []
    submit = submit_watchlist_tool(accepted, rejected, min_picks=2, max_picks=4)

    bad_dup = await submit.handler(
        {"entries": [_candidate_payload("US.NVDA"), _candidate_payload("US.NVDA")]}
    )
    bad_stop = await submit.handler(
        {
            "entries": [
                _candidate_payload("US.NVDA", stop=110.0),
                _candidate_payload("US.AMD"),
            ]
        }
    )
    good = await submit.handler(
        {
            "entries": [_candidate_payload("US.NVDA", 0.91), _candidate_payload("US.AMD", 0.84)],
            "summary": "Semis leadership",
        }
    )

    assert bad_dup["is_error"] is True and "duplicate" in bad_dup["content"][0]["text"]
    assert bad_stop["is_error"] is True and "stop_price" in bad_stop["content"][0]["text"]
    assert not good.get("is_error")
    assert len(rejected) == 2
    assert len(accepted) == 1
    assert [e.symbol for e in accepted[0].entries] == ["US.NVDA", "US.AMD"]


def test_build_shortlist_prompt_renders_candidates_sectors_and_pins() -> None:
    prompt = build_shortlist_prompt(
        phase="post_open",
        at=OPEN_0845,
        universe_count=1036,
        candidates=[
            RankedCandidate(
                symbol="US.NVDA",
                name="NVIDIA",
                last_price=156.14,
                move_pct=3.45,
                change_20d_pct=12.5,
                rvol=2.8,
                range_pct=4.1,
                avg_turnover_20d=40e9,
                market_cap=3.76e12,
                sector_name="Semiconductors",
                sector_change_pct=2.2,
                screen_score=0.92,
                seed_watch_levels=(159.0, 153.5),
                seed_stop_price=151.0,
            )
        ],
        sector_movers=[
            SectorMover(
                plate_code="US.SEMI",
                plate_name="Semiconductors",
                change_pct=2.2,
                turnover=12e9,
                leaders=("US.NVDA", "US.AMD"),
            )
        ],
        prior_watchlist=[
            WatchlistEntry(
                symbol="US.NVDA",
                thesis="Held semiconductor leader.",
                watch_levels=(155.0,),
                stop_price=150.0,
                screen_score=0.88,
            )
        ],
        pinned_symbols=("US.NVDA",),
        positions=[Position(symbol="US.NVDA", qty=500, avg_cost=152.0, market_value=78_070.0)],
        cash=CashBalance(
            cash=921_930.0,
            buying_power=1_843_860.0,
            total_assets=1_000_000.0,
            market_value=78_070.0,
        ),
        regime_quotes=[
            Quote(
                symbol="US.SPY",
                last_price=600.0,
                prev_close=595.0,
                open=596.0,
                high=601.0,
                low=595.0,
                volume=10_000_000,
                ts=OPEN_0845,
            )
        ],
        macro_events=[
            MacroEvent(
                title="Initial Jobless Claims",
                scheduled_at=OPEN_0845,
                importance="3/3",
                actual="195K",
                forecast="200K",
                previous="202K",
            )
        ],
        risk_mode=PortfolioRiskMode.NORMAL,
    )

    assert "Run: SCREEN:POST_OPEN" in prompt
    assert "POST_OPEN RULE:" in prompt
    assert "replace at most 4 flat symbols" in prompt
    assert "Pinned symbols (holdings / open orders): US.NVDA" in prompt
    assert "US.NVDA [PINNED]" in prompt
    assert "Initial Jobless Claims" in prompt
    assert "Semiconductors (US.SEMI): +2.20%" in prompt
    assert "US.NVDA (NVIDIA): last $156.14 (+3.45%)" in prompt


def test_build_shortlist_prompt_renders_bootstrap_mode() -> None:
    prompt = build_shortlist_prompt(
        phase="post_open",
        at=OPEN_0845,
        universe_count=100,
        bootstrap=True,
        candidates=[
            RankedCandidate(
                symbol="US.NVDA",
                name="NVIDIA",
                last_price=156.14,
                move_pct=3.45,
                change_20d_pct=12.5,
                rvol=2.8,
                range_pct=4.1,
                avg_turnover_20d=40e9,
                market_cap=3.76e12,
                screen_score=0.92,
                seed_watch_levels=(159.0,),
                seed_stop_price=151.0,
            )
        ],
    )

    assert "Run: SCREEN:POST_OPEN_BOOTSTRAP" in prompt
    assert "BOOTSTRAP RULE:" in prompt
    assert "replace at most" not in prompt


def test_shortlist_prompts_include_diversification_and_pre_open_freshness() -> None:
    assert "Diversify across sectors and themes" in SHORTLIST_SYSTEM_PROMPT
    assert "do not anchor on yesterday's flat watchlist" in SHORTLIST_SYSTEM_PROMPT

    prompt = build_shortlist_prompt(
        phase="pre_open",
        at=OPEN_0845,
        universe_count=100,
        candidates=[],
    )
    assert "PRE_OPEN RULE:" in prompt
    assert "Diversify across sectors" in prompt
    assert "replace stale or gapping-down flat prior picks freely" in prompt
