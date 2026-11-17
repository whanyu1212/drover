"""Input-freshness gate for risk increases (spec chapter 02, data freshness).

Ages are measured from when Drover received data, not from the exchange time of the last
trade: a thinly traded symbol can show an old trade while polling is healthy, and the gate
exists to stop new exposure when Drover's own view of the market or account has gone quiet.

The verdict is derived from stored receipt times rather than a persisted latch. Every account
refresh publishes orders, positions and cash in one transaction with one timestamp, so an
account that is fresh again has necessarily been completely reconciled since it went stale.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Self

from drover.core.store import StateStore
from drover.risk.config import RiskConfig


@dataclass(frozen=True)
class InputFreshness:
    """When quotes and the account were last received, judged against configured limits."""

    at: datetime
    quote_received_at: Mapping[str, datetime]
    account_updated_at: datetime | None
    max_quote_age_s: float
    max_account_age_s: float

    @classmethod
    def from_store(cls, store: StateStore, config: RiskConfig, *, at: datetime) -> Self:
        return cls(
            at=at,
            quote_received_at=store.quote_receipts(),
            account_updated_at=store.last_account_update(),
            max_quote_age_s=config.max_quote_age_s,
            max_account_age_s=config.max_account_age_s,
        )

    @property
    def account_stale_reason(self) -> str | None:
        """Why the whole portfolio is degraded, or None when the account is fresh."""
        if self.account_updated_at is None:
            return "account has not been refreshed"
        age = _age_s(self.at, self.account_updated_at)
        if age > self.max_account_age_s:
            return f"account refreshed {age:.0f}s ago (limit {self.max_account_age_s:.0f}s)"
        return None

    def quote_stale_reason(self, symbol: str) -> str | None:
        received = self.quote_received_at.get(symbol)
        if received is None:
            return f"no quote received for {symbol}"
        age = _age_s(self.at, received)
        if age > self.max_quote_age_s:
            return f"{symbol} quote received {age:.0f}s ago (limit {self.max_quote_age_s:.0f}s)"
        return None

    def risk_increase_block(self, symbol: str) -> str | None:
        """Why adding exposure to `symbol` is blocked, or None when inputs are fresh."""
        reason = self.account_stale_reason or self.quote_stale_reason(symbol)
        return f"stale inputs: {reason}" if reason is not None else None


def _age_s(at: datetime, received: datetime) -> float:
    # The core stamps and reads receipts with one clock, so a negative age is only rounding.
    return max(0.0, (at - received).total_seconds())
