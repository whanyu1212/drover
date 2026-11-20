"""Input-freshness gate for risk increases (spec chapter 02, data freshness).

Ages are measured from when Drover received data, not from the exchange time of the last
trade: a thinly traded symbol can show an old trade while polling is healthy, and the gate
exists to stop new exposure when Drover's own view of the market or account has gone quiet.

The verdict is derived from stored receipt times rather than a persisted latch. Only the
ingestor's full account refresh (every order since the last sync, positions and cash in one
transaction) stamps the account time, so an account that is fresh again has been completely
reconciled since it went stale.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Self

from drover.core.models import RiskInputs
from drover.core.store import StateStore
from drover.risk.config import RiskConfig

STALE_INPUTS_PREFIX = "stale inputs: "
# Receipts stamped further ahead than this mean the host clock stepped back; ages measured
# against them would read as fresh until the clock caught up, so they count as stale.
_FUTURE_TOLERANCE_S = 5.0


@dataclass(frozen=True)
class InputFreshness:
    """When quotes and the account were last received, judged against configured limits."""

    at: datetime
    quote_received_at: Mapping[str, datetime]
    account_updated_at: datetime | None
    max_quote_age_s: float
    max_account_age_s: float
    unreported_market_value: float = 0.0

    @classmethod
    def from_inputs(cls, inputs: RiskInputs, config: RiskConfig, *, at: datetime) -> Self:
        """Assess ages and missing exposure from the same snapshot used to size risk."""
        broker_mv = inputs.cash.market_value if inputs.cash is not None else 0.0
        gap = broker_mv - sum(position.market_value for position in inputs.positions)
        # Broker marks from separate calls can differ slightly. Allow 5 bps of broker
        # market value (at least $1) for that drift before treating exposure as unreported.
        unreported = gap if gap > max(1.0, broker_mv * 0.0005) else 0.0
        return cls(
            at=at,
            quote_received_at=inputs.quote_receipts,
            account_updated_at=inputs.account_received_at,
            max_quote_age_s=config.max_quote_age_s,
            max_account_age_s=config.max_account_age_s,
            unreported_market_value=unreported,
        )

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
        age = _age_problem("account", self.at, self.account_updated_at, self.max_account_age_s)
        if age is None and self.unreported_market_value > 0:
            return (
                "broker market value exceeds reported positions by "
                f"{self.unreported_market_value:,.2f}; waiting for reconciliation"
            )
        return age

    def quote_stale_reason(self, symbol: str) -> str | None:
        received = self.quote_received_at.get(symbol)
        if received is None:
            return f"no quote received for {symbol}"
        return _age_problem(f"{symbol} quote", self.at, received, self.max_quote_age_s)

    def risk_increase_block(self, symbol: str) -> str | None:
        """Why adding exposure to `symbol` is blocked, or None when inputs are fresh."""
        reason = self.account_stale_reason or self.quote_stale_reason(symbol)
        return f"{STALE_INPUTS_PREFIX}{reason}" if reason is not None else None


def _age_problem(label: str, at: datetime, received: datetime, limit_s: float) -> str | None:
    age = (at - received).total_seconds()
    if age < -_FUTURE_TOLERANCE_S:
        return f"{label} is timestamped {-age:.0f}s in the future"
    if age > limit_s:
        return f"{label} received {age:.0f}s ago (limit {limit_s:.0f}s)"
    return None
