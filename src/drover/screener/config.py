"""Configuration for the two-pass US universe screener and watchlist rotation."""

from pydantic import BaseModel, ConfigDict, Field, model_validator

from drover.core.ingestion import DEFAULT_REGIME_SYMBOLS


class ScreenerConfig(BaseModel):
    """Bounds and factor screening thresholds for Lane 1 `SCREEN` runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_price: float = Field(default=10.0, gt=0)
    min_market_cap: float = Field(default=2_000_000_000.0, ge=0)
    min_avg_turnover_20d: float = Field(default=50_000_000.0, ge=0)
    universe_limit: int = Field(default=300, ge=10, le=600)
    shortlist_candidates: int = Field(default=25, ge=1, le=50)
    max_candidates_per_sector: int = Field(default=3, ge=1, le=50)
    min_watchlist_size: int = Field(default=8, ge=1, le=20)
    max_watchlist_size: int = Field(default=12, ge=1, le=20)
    max_post_open_replacements: int = Field(default=4, ge=0, le=20)
    excluded_symbols: frozenset[str] = DEFAULT_REGIME_SYMBOLS

    @model_validator(mode="after")
    def _ordered_watchlist_bounds(self) -> "ScreenerConfig":
        if self.min_watchlist_size > self.max_watchlist_size:
            raise ValueError("min_watchlist_size cannot exceed max_watchlist_size")
        return self


DEFAULT_SCREENER_CONFIG = ScreenerConfig()
