"""Daily cap on agent credits (spec: "Set a daily credit budget; on exhaustion stop
discretionary agent work while deterministic risk handling continues").

Spend is the sum of `agent_runs.credits` since New York midnight, across the Decision and
Shortlist agents. Runs that report no credits (failed or timed out) count as zero, so the cap
can under-count them. The check runs before each agent call, so the run that crosses the cap
still completes and spend can end slightly above it.

A slice of the cap is kept for reviews: routine work stops once spend reaches the cap less the
reserve, and the pre-close and risk reviews may spend the rest.
"""

import logging
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from drover.core.models import ExecutionEvent
from drover.core.store import StateStore

logger = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
BUDGET_ALERT_KIND = "AGENT_BUDGET_EXHAUSTED"


class CreditBudget:
    """Answers whether agent work may run now, alerting once per day when it may not."""

    def __init__(
        self, store: StateStore, daily_limit: float | None, review_reserve: float = 0.0
    ) -> None:
        self._store = store
        self._limit = daily_limit
        self._review_reserve = review_reserve

    def blocked(self, at: datetime, *, review: bool = False) -> str | None:
        """Why agent calls are refused at `at`, or None when within budget (or uncapped).

        Args:
            at: The time of the call.
            review: Whether the call is a review allowed to spend the reserve.
        """
        if self._limit is None:
            return None
        day = at.astimezone(NEW_YORK).date()
        self._settle_earlier_alerts(day, at)
        spent = self._store.credits_since(datetime.combine(day, time(0), tzinfo=NEW_YORK))
        if spent < self._limit - (0.0 if review else self._review_reserve):
            return None
        if spent >= self._limit:
            detail = f"agent credit budget of {self._limit:g} used up"
        else:
            detail = (
                f"agent credit budget of {self._limit:g} down to the "
                f"{self._review_reserve:g} kept for reviews"
            )
        if (day.isoformat(), detail) not in self._store.unresolved_events(BUDGET_ALERT_KIND):
            logger.warning("%s (%.2f spent on %s); agent work paused", detail, spent, day)
            # The alert's symbol is the session date, so each day gets its own alert.
            self._store.record_execution_event(
                ExecutionEvent(kind=BUDGET_ALERT_KIND, symbol=day.isoformat(), detail=detail, at=at)
            )
        return f"{detail} ({spent:.2f} spent today)"

    def _settle_earlier_alerts(self, day: date, at: datetime) -> None:
        stale = {
            symbol
            for symbol, _ in self._store.unresolved_events(BUDGET_ALERT_KIND)
            if symbol != day.isoformat()
        }
        if stale:
            self._store.resolve_events(BUDGET_ALERT_KIND, stale, at=at)
