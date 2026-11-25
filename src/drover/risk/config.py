"""Bounded risk and execution parameters loaded from `strategy_config.json` (spec section 8)."""

import hashlib
import json
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RiskConfig(BaseModel):
    """Deterministic risk, hysteresis and order-execution limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_symbol_weight: float = Field(default=0.15, gt=0.0, le=1.0)
    max_gross_exposure: float = Field(default=1.00, gt=0.0, le=1.0)
    defensive_day_loss_pct: float = Field(default=0.02, gt=0.0, lt=1.0)
    defensive_drawdown_pct: float = Field(default=0.025, gt=0.0, lt=1.0)
    halted_day_loss_pct: float = Field(default=0.035, gt=0.0, lt=1.0)
    max_stop_distance_pct: float = Field(default=0.05, gt=0.0, lt=0.5)
    no_trade_band_weight: float = Field(default=0.015, ge=0.0, lt=0.2)
    min_hold_minutes: int = Field(default=20, ge=0)
    max_orders_per_min: int = Field(default=8, gt=0)
    max_orders_per_day: int = Field(default=90, gt=0)
    max_new_entries_per_window: int | None = Field(default=3, gt=0)
    entry_pace_window_minutes: int = Field(default=15, gt=0)
    max_extended_day_gain_pct: float | None = Field(default=0.12, gt=0.0, lt=5.0)
    max_extended_intraday_gain_pct: float | None = Field(default=0.08, gt=0.0, lt=5.0)
    extended_entry_max_weight: float = Field(default=0.03, gt=0.0, le=1.0)
    reentry_cooldown_minutes: int | None = Field(default=45, ge=0)
    min_overnight_profit_pct: float | None = Field(default=0.015, ge=-1.0, lt=1.0)
    overnight_unprofitable_max_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    min_stop_tighten_profit_pct: float | None = Field(default=0.02, ge=0.0, lt=1.0)
    min_stop_buffer_pct: float = Field(default=0.015, gt=0.0, lt=0.2)
    # Slices of the order caps that only risk reductions may use, so entries can never spend
    # the room exits need; entries keep 5/min and 60/day. Moomoo allows 15 placements per 30s
    # per account, well above these.
    reserved_exit_orders_per_min: int = Field(default=3, ge=0)
    reserved_exit_orders_per_day: int = Field(default=30, ge=0)
    # Daily cap on agent credits across the Decision and Shortlist agents; None records spend
    # without capping it. Once used up, agent work pauses while deterministic risk continues.
    max_daily_credits: float | None = Field(default=None, gt=0)
    # Slice of the daily credits that only the pre-close review and risk reviews may use, so
    # routine evaluations cannot use up the budget before the overnight decisions. A review
    # costs well under 0.5 credits.
    reserved_review_credits: float = Field(default=0.5, ge=0)
    sanity_collar_pct: float = Field(default=0.01, gt=0.0, le=0.10)
    marketable_offset_pct: float = Field(default=0.0015, ge=0.0, le=0.05)
    passive_offset_pct: float = Field(default=0.001, ge=0.0, le=0.05)
    immediate_reprice_after_s: float = Field(default=20.0, gt=0.0)
    normal_repeg_after_s: float = Field(default=45.0, gt=0.0)
    passive_expire_after_s: float = Field(default=900.0, gt=0.0)
    # Provisional limits pending regular-session polling measurements (nominal polls 5s/15s).
    max_quote_age_s: float = Field(default=15.0, gt=0.0)
    max_account_age_s: float = Field(default=45.0, gt=0.0)
    kill_switch_path: Path | None = None

    @model_validator(mode="after")
    def _ordered_thresholds(self) -> Self:
        if self.defensive_day_loss_pct >= self.halted_day_loss_pct:
            raise ValueError("defensive_day_loss_pct must be smaller than halted_day_loss_pct")
        if self.max_symbol_weight > self.max_gross_exposure:
            raise ValueError("max_symbol_weight cannot exceed max_gross_exposure")
        if self.marketable_offset_pct > self.sanity_collar_pct:
            raise ValueError("marketable_offset_pct cannot exceed sanity_collar_pct")
        if self.reserved_exit_orders_per_min >= self.max_orders_per_min:
            raise ValueError("reserved_exit_orders_per_min must be smaller than max_orders_per_min")
        if self.reserved_exit_orders_per_day >= self.max_orders_per_day:
            raise ValueError("reserved_exit_orders_per_day must be smaller than max_orders_per_day")
        if (
            self.max_daily_credits is not None
            and self.reserved_review_credits >= self.max_daily_credits
        ):
            raise ValueError("reserved_review_credits must be smaller than max_daily_credits")
        if (
            self.max_extended_day_gain_pct is not None
            or self.max_extended_intraday_gain_pct is not None
        ) and self.extended_entry_max_weight > self.max_symbol_weight:
            raise ValueError("extended_entry_max_weight cannot exceed max_symbol_weight")
        if (
            self.min_overnight_profit_pct is not None
            and self.overnight_unprofitable_max_weight > self.max_symbol_weight
        ):
            raise ValueError("overnight_unprofitable_max_weight cannot exceed max_symbol_weight")
        return self

    def config_hash(self) -> str:
        """Short deterministic hash stamped onto every approved `SymbolPlan`."""
        canonical = json.dumps(
            self.model_dump(mode="json", exclude={"kill_switch_path"}), sort_keys=True
        )
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    @classmethod
    def from_json_file(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text())


DEFAULT_RISK_CONFIG = RiskConfig()
# Pre-entry-pace and pre-guardrail defaults preserved for v1 replay fixtures.
LEGACY_V1_RISK_CONFIG = RiskConfig(
    max_new_entries_per_window=None,
    max_extended_day_gain_pct=None,
    max_extended_intraday_gain_pct=None,
    reentry_cooldown_minutes=None,
    min_overnight_profit_pct=None,
    min_stop_tighten_profit_pct=None,
)
