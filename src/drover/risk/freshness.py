"""Input-freshness gate for risk increases (spec chapter 02, data freshness).

Ages are measured from when Drover received data, not from the exchange time of the last
trade: a thinly traded symbol can show an old trade while polling is healthy, and the gate
exists to stop new exposure when Drover's own view of the market or account has gone quiet.

The verdict is derived from stored receipt times rather than a persisted latch. Only the
ingestor's full account refresh (every order since the last sync, positions and cash in one
transaction) stamps the account time, so an account that is fresh again has been completely
reconciled since it went stale.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Self

from drover.core.models import CashBalance, Position, RiskInputs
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
    position_value_gap: float = 0.0
    day_start_provisional: bool = False

    @classmethod
    def from_inputs(cls, inputs: RiskInputs, config: RiskConfig, *, at: datetime) -> Self:
        """Assess ages and missing exposure from the same snapshot used to size risk."""
        return cls(
            at=at,
            quote_received_at=inputs.quote_receipts,
            account_updated_at=inputs.account_received_at,
            max_quote_age_s=config.max_quote_age_s,
            max_account_age_s=config.max_account_age_s,
            position_value_gap=unreconciled_market_value(inputs.cash, inputs.positions),
            day_start_provisional=inputs.day_start_provisional,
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
        if age is None and self.position_value_gap:
            relation = "exceeds" if self.position_value_gap > 0 else "is below"
            return (
                f"broker market value {relation} reported positions by "
                f"{abs(self.position_value_gap):,.2f}; waiting for reconciliation"
            )
        if age is None and self.day_start_provisional:
            return "daily risk baseline is still provisional; waiting for the risk update"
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


def unreconciled_market_value(cash: CashBalance | None, positions: Sequence[Position]) -> float:
    """Signed difference between broker and position market values beyond ordinary drift."""
    if cash is None:
        return 0.0
    gap = cash.market_value - sum(position.market_value for position in positions)
    # The broker can mark balance and positions at slightly different prices. Allow
    # 5 bps of invested value (at least $1) before treating the response as unreconciled.
    return gap if abs(gap) > max(1.0, abs(cash.market_value) * 0.0005) else 0.0


def _age_problem(label: str, at: datetime, received: datetime, limit_s: float) -> str | None:
    age = (at - received).total_seconds()
    if age < -_FUTURE_TOLERANCE_S:
        return f"{label} is timestamped {-age:.0f}s in the future"
    if age > limit_s:
        return f"{label} received {age:.0f}s ago (limit {limit_s:.0f}s)"
    return None
