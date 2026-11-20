from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from drover.core.budget import BUDGET_ALERT_KIND, CreditBudget
from drover.core.models import AgentRunRecord
from drover.core.store import StateStore

# Tuesday 17 Nov 2026, 10:00 ET.
T0 = datetime(2026, 11, 17, 15, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path: Path) -> StateStore:
    return StateStore(tmp_path / "drover.db")


def _spend(store: StateStore, credits: float | None, at: datetime = T0) -> None:
    store.record_agent_run(
        AgentRunRecord(
            lane=2,
            role="decision",
            prompt="p",
            accepted_count=0,
            duration_s=1.0,
            credits=credits,
            started_at=at,
        )
    )


def _alerts(store: StateStore) -> list[tuple[str, bool]]:
    return [
        (e.symbol, e.resolved_at is None)
        for e in store.dashboard_state().execution_events
        if e.kind == BUDGET_ALERT_KIND
    ]


def test_uncapped_never_blocks(store: StateStore) -> None:
    _spend(store, 1000.0)

    assert CreditBudget(store, None).blocked(T0) is None


def test_counts_only_todays_spend(store: StateStore) -> None:
    """Spend resets at New York midnight; failed runs reporting no credits count as zero."""
    _spend(store, 5.0, T0 - timedelta(days=1))
    _spend(store, 0.6)
    _spend(store, None)

    assert store.credits_since(datetime(2026, 11, 17, 5, 0, tzinfo=UTC)) == pytest.approx(0.6)
    assert CreditBudget(store, 1.0).blocked(T0) is None


def test_blocks_once_spent_and_alerts_once(store: StateStore) -> None:
    budget = CreditBudget(store, 1.0)
    _spend(store, 0.7)
    assert budget.blocked(T0) is None
    _spend(store, 0.5)  # the run that crosses the cap still counts

    first = budget.blocked(T0)
    again = budget.blocked(T0 + timedelta(minutes=5))

    assert first == "agent credit budget of 1 used up (1.20 spent today)"
    assert again is not None
    assert _alerts(store) == [("2026-11-17", True)]


def test_next_day_resumes_and_settles_alert(store: StateStore) -> None:
    budget = CreditBudget(store, 1.0)
    _spend(store, 1.0)
    assert budget.blocked(T0) is not None

    assert budget.blocked(T0 + timedelta(days=1)) is None
    assert _alerts(store) == [("2026-11-17", False)]


def test_reserve_blocks_routine_work_first(store: StateStore) -> None:
    """Routine work stops at the limit less the reserve; reviews may spend the reserve."""
    budget = CreditBudget(store, 10.0, review_reserve=2.0)
    _spend(store, 8.5)

    routine = budget.blocked(T0)

    assert routine == "agent credit budget of 10 down to the 2 kept for reviews (8.50 spent today)"
    assert budget.blocked(T0, review=True) is None
    _spend(store, 1.5)
    assert (
        budget.blocked(T0, review=True) == "agent credit budget of 10 used up (10.00 spent today)"
    )
