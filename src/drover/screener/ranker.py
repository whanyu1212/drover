"""Two-pass deterministic quant ranker and watchlist rotation reconciler."""

import logging
from collections.abc import Collection, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from drover.broker.base import BrokerAdapter, BrokerAuthError, BrokerError
from drover.core.models import (
    MarketSnapshot,
    RankedCandidate,
    ScreenedStock,
    ScreenFilter,
    ScreenSortField,
    SectorMover,
    WatchlistEntry,
)
from drover.screener.config import DEFAULT_SCREENER_CONFIG, ScreenerConfig

logger = logging.getLogger(__name__)


class ScreenPassResult(BaseModel):
    """Output of the zero-credit quantitative universe screen."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: Literal["pre_open", "post_open"]
    universe_count: int
    candidates: tuple[RankedCandidate, ...]
    sector_movers: tuple[SectorMover, ...]
    snapshot_prices: dict[str, float] = Field(default_factory=dict)


async def run_quant_screen(
    broker: BrokerAdapter,
    config: ScreenerConfig = DEFAULT_SCREENER_CONFIG,
    *,
    phase: Literal["pre_open", "post_open"] = "pre_open",
) -> ScreenPassResult:
    """Filter liquid US equities, fetch snapshots and sectors, and rank the top contenders."""
    screened = await broker.screen_stocks(
        ScreenFilter(
            min_price=config.min_price,
            min_market_cap=config.min_market_cap,
            min_avg_turnover_20d=config.min_avg_turnover_20d,
            sort_by=ScreenSortField.TURNOVER_1D,
            limit=config.universe_limit,
        )
    )
    if not screened:
        return ScreenPassResult(phase=phase, universe_count=0, candidates=(), sector_movers=())

    sector_movers: list[SectorMover] = []
    try:
        sector_movers = await broker.get_sector_movers(
            limit=8,
            leaders_per_sector=min(10, max(6, config.max_candidates_per_sector * 2)),
            pre_market=(phase == "pre_open"),
        )
    except BrokerAuthError:
        raise
    except BrokerError:
        logger.warning("sector mover query failed during %s screen", phase, exc_info=True)

    leader_sector: dict[str, SectorMover] = {}
    for mover in sector_movers:
        for leader in mover.leaders:
            leader_sector.setdefault(leader, mover)

    screened_by_sym = {
        stock.symbol: stock for stock in screened if stock.symbol not in config.excluded_symbols
    }
    if not screened_by_sym:
        return ScreenPassResult(
            phase=phase,
            universe_count=len(screened),
            candidates=(),
            sector_movers=tuple(sector_movers),
        )

    snapshots = await broker.get_market_snapshots(list(screened_by_sym))
    pre_session_active = phase == "pre_open" and any(
        snap.pre_price is not None and snap.pre_price > 0 for snap in snapshots
    )
    rows: list[_RawRow] = []
    for snap in snapshots:
        stock = screened_by_sym.get(snap.symbol)
        if stock is None:
            continue
        row = _build_row(
            stock,
            snap,
            leader_sector.get(snap.symbol),
            pre_session_active=pre_session_active,
            config=config,
        )
        if row is not None:
            rows.append(row)

    if not rows:
        return ScreenPassResult(
            phase=phase,
            universe_count=len(screened),
            candidates=(),
            sector_movers=tuple(sector_movers),
        )

    ranked = _select_diverse_candidates(
        _score_rows(rows),
        limit=config.shortlist_candidates,
        max_per_sector=config.max_candidates_per_sector,
    )
    return ScreenPassResult(
        phase=phase,
        universe_count=len(screened),
        candidates=tuple(ranked),
        sector_movers=tuple(sector_movers),
        snapshot_prices={row.symbol: round(row.effective_price, 4) for row in rows},
    )


def candidates_to_watchlist(
    candidates: Sequence[RankedCandidate], *, count: int
) -> list[WatchlistEntry]:
    """Convert top quantitative candidates into deterministic `WatchlistEntry` seeds."""
    entries: list[WatchlistEntry] = []
    for cand in candidates[: max(0, count)]:
        sector_note = (
            f"; sector {cand.sector_name} {cand.sector_change_pct:+.2f}%"
            if cand.sector_name is not None and cand.sector_change_pct is not None
            else ""
        )
        thesis = (
            f"Quant seed: {cand.move_pct:+.2f}% move, {cand.rvol:.2f}x participation, "
            f"{cand.range_pct:.2f}% range, 20d {cand.change_20d_pct:+.2f}%{sector_note}."
        )
        entries.append(
            WatchlistEntry(
                symbol=cand.symbol,
                thesis=thesis,
                watch_levels=cand.seed_watch_levels,
                stop_price=cand.seed_stop_price,
                screen_score=cand.screen_score,
            )
        )
    return entries


def reconcile_watchlist(
    proposed: Sequence[WatchlistEntry],
    *,
    prior_watchlist: Sequence[WatchlistEntry],
    pinned_symbols: Collection[str],
    quotes_by_symbol: Mapping[str, float],
    phase: Literal["pre_open", "post_open"],
    bootstrap: bool = False,
    config: ScreenerConfig = DEFAULT_SCREENER_CONFIG,
    fallback_candidates: Sequence[RankedCandidate] = (),
) -> list[WatchlistEntry]:
    """Enforce pinned holdings, size bounds, valid stops and `<=4` post-open rotation."""
    pinned_set = frozenset(pinned_symbols)
    proposed_by_sym = _dedupe_entries(
        proposed,
        quotes_by_symbol=quotes_by_symbol,
        excluded=config.excluded_symbols - pinned_set,
    )
    prior_by_sym = _dedupe_entries(
        prior_watchlist,
        quotes_by_symbol=quotes_by_symbol,
        excluded=frozenset(),
    )
    fallback_by_sym = _dedupe_entries(
        candidates_to_watchlist(fallback_candidates, count=len(fallback_candidates)),
        quotes_by_symbol=quotes_by_symbol,
        excluded=config.excluded_symbols - pinned_set,
    )

    pinned_entries: dict[str, WatchlistEntry] = {}
    for sym in sorted(pinned_set):
        pinned_entries[sym] = (
            proposed_by_sym.get(sym)
            or prior_by_sym.get(sym)
            or fallback_by_sym.get(sym)
            or WatchlistEntry(
                symbol=sym,
                thesis="Pinned active holding or working order.",
                screen_score=1.0,
            )
        )

    flat_cap = max(0, config.max_watchlist_size - len(pinned_entries))
    flat_floor = max(0, config.min_watchlist_size - len(pinned_entries))
    prior_flat = [entry for sym, entry in prior_by_sym.items() if sym not in pinned_entries]
    proposed_flat = sorted(
        (entry for sym, entry in proposed_by_sym.items() if sym not in pinned_entries),
        key=lambda e: (-e.screen_score, e.symbol),
    )

    if phase == "post_open" and not bootstrap and prior_flat:
        selected_flat = _reconcile_post_open_flat(
            prior_flat=prior_flat,
            proposed_by_sym=proposed_by_sym,
            proposed_flat=proposed_flat,
            fallback_by_sym=fallback_by_sym,
            pinned=pinned_entries,
            flat_cap=flat_cap,
            flat_floor=flat_floor,
            max_replacements=config.max_post_open_replacements,
        )
    else:
        selected_flat = _reconcile_unrestricted_flat(
            proposed_flat=proposed_flat,
            fallback_by_sym=fallback_by_sym,
            pinned=pinned_entries,
            flat_cap=flat_cap,
            flat_floor=flat_floor,
        )

    combined = [*pinned_entries.values(), *selected_flat]
    return sorted(combined, key=lambda e: (-e.screen_score, e.symbol))


class _RawRow:
    __slots__ = (
        "avg_turnover_20d",
        "change_20d_pct",
        "effective_price",
        "liquidity_raw",
        "market_cap",
        "momentum_raw",
        "move_pct",
        "name",
        "range_pct",
        "rvol",
        "sector",
        "seed_stop",
        "seed_watch",
        "symbol",
    )

    def __init__(
        self,
        *,
        symbol: str,
        name: str,
        effective_price: float,
        move_pct: float,
        change_20d_pct: float,
        rvol: float,
        range_pct: float,
        avg_turnover_20d: float,
        market_cap: float,
        sector: SectorMover | None,
        momentum_raw: float,
        liquidity_raw: float,
        seed_watch: tuple[float, ...],
        seed_stop: float,
    ) -> None:
        self.symbol = symbol
        self.name = name
        self.effective_price = effective_price
        self.move_pct = move_pct
        self.change_20d_pct = change_20d_pct
        self.rvol = rvol
        self.range_pct = range_pct
        self.avg_turnover_20d = avg_turnover_20d
        self.market_cap = market_cap
        self.sector = sector
        self.momentum_raw = momentum_raw
        self.liquidity_raw = liquidity_raw
        self.seed_watch = seed_watch
        self.seed_stop = seed_stop


def _build_row(
    stock: ScreenedStock,
    snap: MarketSnapshot,
    sector: SectorMover | None,
    *,
    pre_session_active: bool,
    config: ScreenerConfig,
) -> _RawRow | None:
    if not snap.equity_valid or snap.suspended or snap.sec_status != "NORMAL":
        return None

    if pre_session_active:
        effective_price, move_pct, range_pct, rvol, session_high, session_low = _pre_market_metrics(
            stock, snap
        )
    else:
        effective_price, move_pct, range_pct, rvol, session_high, session_low = (
            _cash_session_metrics(stock, snap)
        )

    if effective_price < config.min_price:
        return None
    if range_pct <= 0 and not pre_session_active:
        range_pct = stock.amplitude_1d_pct

    market_cap = snap.market_cap if snap.market_cap is not None else stock.market_cap
    # Reward constructive intraday + 20d trend while tapering parabolic gaps and penalising crashes.
    capped_move = _move_momentum_score(move_pct)
    capped_20d = max(min(stock.change_20d_pct, 40.0), -25.0)
    crash_penalty = 8.0 if move_pct < -8.0 else 0.0
    momentum_raw = (0.7 * capped_move) + (0.3 * capped_20d) - crash_penalty

    seed_watch, seed_stop = _seed_levels(
        effective_price,
        range_pct=range_pct,
        session_high=session_high,
        session_low=session_low,
    )
    return _RawRow(
        symbol=stock.symbol,
        name=snap.name or stock.name,
        effective_price=effective_price,
        move_pct=move_pct,
        change_20d_pct=stock.change_20d_pct,
        rvol=rvol,
        range_pct=range_pct,
        avg_turnover_20d=stock.avg_turnover_20d,
        market_cap=market_cap,
        sector=sector,
        momentum_raw=momentum_raw,
        liquidity_raw=stock.avg_turnover_20d,
        seed_watch=seed_watch,
        seed_stop=seed_stop,
    )


def _pre_market_metrics(
    stock: ScreenedStock, snap: MarketSnapshot
) -> tuple[float, float, float, float, float | None, float | None]:
    if snap.pre_price is None or snap.pre_price <= 0:
        # Pre-market session has active prints on peers; keep dormant symbols from inheriting
        # prior-day cash-session RVOL/moves on an incompatible scale.
        effective_price = snap.last_price if snap.last_price > 0 else stock.last_price
        return effective_price, 0.0, 0.0, 0.0, None, None
    effective_price = snap.pre_price
    move_pct = (
        snap.pre_change_pct
        if snap.pre_change_pct is not None
        else _pct_move(effective_price, snap.prev_close, stock.change_1d_pct)
    )
    range_pct = snap.pre_amplitude_pct or _hl_range_pct(
        snap.pre_high, snap.pre_low, snap.prev_close, effective_price
    )
    rvol = (
        snap.pre_turnover / stock.avg_turnover_20d
        if snap.pre_turnover > 0 and stock.avg_turnover_20d > 0
        else 0.0
    )
    return effective_price, move_pct, range_pct, rvol, snap.pre_high, snap.pre_low


def _cash_session_metrics(
    stock: ScreenedStock, snap: MarketSnapshot
) -> tuple[float, float, float, float, float | None, float | None]:
    effective_price = snap.last_price if snap.last_price > 0 else stock.last_price
    move_pct = _pct_move(effective_price, snap.prev_close, stock.change_1d_pct)
    range_pct = snap.amplitude_pct or _hl_range_pct(
        snap.high, snap.low, snap.prev_close, effective_price
    )
    rvol = _first_positive_ratio(
        (0.0, 0.0),
        snap.volume_ratio,
        (snap.turnover, stock.avg_turnover_20d),
        (stock.turnover_1d, stock.avg_turnover_20d),
    )
    session_high = snap.high if snap.high > 0 else None
    session_low = snap.low if snap.low > 0 else None
    return effective_price, move_pct, range_pct, rvol, session_high, session_low


def _pct_move(price: float, prev_close: float, fallback: float) -> float:
    return ((price / prev_close) - 1.0) * 100.0 if prev_close > 0 else fallback


def _first_positive_ratio(
    primary: tuple[float, float],
    volume_ratio: float,
    *fallbacks: tuple[float, float],
) -> float:
    if primary[0] > 0 and primary[1] > 0:
        return primary[0] / primary[1]
    if volume_ratio > 0:
        return volume_ratio
    for num, denom in fallbacks:
        if num > 0 and denom > 0:
            return num / denom
    return 1.0


def _hl_range_pct(
    high: float | None, low: float | None, prev_close: float, fallback_price: float
) -> float:
    if high is None or low is None or high < low:
        return 0.0
    denom = prev_close if prev_close > 0 else fallback_price
    return ((high - low) / denom) * 100.0 if denom > 0 else 0.0


def _seed_levels(
    price: float,
    *,
    range_pct: float,
    session_high: float | None,
    session_low: float | None,
) -> tuple[tuple[float, ...], float]:
    pad = max(range_pct * 0.35, 0.8) / 100.0
    if session_high is not None and price < session_high <= price * 1.06:
        breakout = round(session_high, 2)
    else:
        breakout = round(price * (1.0 + pad), 2)
    if session_low is not None and price * 0.94 <= session_low < price:
        support = round(session_low, 2)
    else:
        support = round(price * (1.0 - pad), 2)
    levels = tuple(dict.fromkeys(lvl for lvl in (breakout, support) if lvl > 0))
    if not levels:
        levels = (round(price * 1.01, 2),)
    stop_dist = min(max((range_pct / 100.0) * 0.6, 0.015), 0.04)
    stop_price = round(min(price * (1.0 - stop_dist), price - 0.01), 2)
    return levels, max(stop_price, 0.01)


def _percentile_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    pos = 0
    while pos < n:
        end = pos + 1
        while end < n and indexed[end][1] == indexed[pos][1]:
            end += 1
        avg_rank = ((pos + end - 1) / 2.0) / (n - 1)
        for idx in range(pos, end):
            ranks[indexed[idx][0]] = avg_rank
        pos = end
    return ranks


def _score_rows(rows: Sequence[_RawRow]) -> list[RankedCandidate]:
    part_ranks = _percentile_ranks([r.rvol for r in rows])
    mom_ranks = _percentile_ranks([r.momentum_raw for r in rows])
    range_ranks = _percentile_ranks([r.range_pct for r in rows])
    liq_ranks = _percentile_ranks([r.liquidity_raw for r in rows])

    scored: list[RankedCandidate] = []
    for idx, row in enumerate(rows):
        sector_boost = 0.0
        if row.sector is not None:
            sector_boost = 1.0 if row.sector.change_pct > 0 else 0.5
        liq_and_sector = 0.6 * liq_ranks[idx] + 0.4 * sector_boost
        composite = (
            0.35 * part_ranks[idx]
            + 0.30 * mom_ranks[idx]
            + 0.20 * range_ranks[idx]
            + 0.15 * liq_and_sector
        )
        if row.move_pct < -8.0:
            composite = max(0.0, composite - 0.40)
        score = round(0.10 + 0.89 * min(max(composite, 0.0), 1.0), 4)
        scored.append(
            RankedCandidate(
                symbol=row.symbol,
                name=row.name,
                last_price=round(row.effective_price, 4),
                move_pct=round(row.move_pct, 4),
                change_20d_pct=round(row.change_20d_pct, 4),
                rvol=round(row.rvol, 4),
                range_pct=round(row.range_pct, 4),
                avg_turnover_20d=row.avg_turnover_20d,
                market_cap=row.market_cap,
                sector_name=row.sector.plate_name if row.sector else None,
                sector_change_pct=row.sector.change_pct if row.sector else None,
                screen_score=score,
                seed_watch_levels=row.seed_watch,
                seed_stop_price=row.seed_stop,
            )
        )
    scored.sort(key=lambda c: (-c.screen_score, c.symbol))
    return scored


def _move_momentum_score(move_pct: float) -> float:
    """Reward constructive moves up to +8% and taper parabolic gaps above +8%."""
    if move_pct <= 8.0:
        return max(move_pct, -10.0)
    return max(0.0, 8.0 - 0.5 * (move_pct - 8.0))


def _select_diverse_candidates(
    scored: Sequence[RankedCandidate],
    *,
    limit: int,
    max_per_sector: int,
) -> list[RankedCandidate]:
    """Select up to `limit` candidates while capping any named sector, then backfill if short."""
    selected: list[RankedCandidate] = []
    overflow: list[RankedCandidate] = []
    sector_counts: dict[str, int] = {}
    for cand in scored:
        if cand.sector_name is not None:
            count = sector_counts.get(cand.sector_name, 0)
            if count >= max_per_sector:
                overflow.append(cand)
                continue
            sector_counts[cand.sector_name] = count + 1
        selected.append(cand)
        if len(selected) >= limit:
            return selected
    needed = limit - len(selected)
    if needed > 0:
        selected.extend(overflow[:needed])
    return selected


def _sanitize_entry(entry: WatchlistEntry, quotes_by_symbol: Mapping[str, float]) -> WatchlistEntry:
    last_price = quotes_by_symbol.get(entry.symbol)
    if (
        entry.stop_price is not None
        and last_price is not None
        and last_price > 0
        and entry.stop_price >= last_price
    ):
        return entry.model_copy(update={"stop_price": None})
    return entry


def _dedupe_entries(
    entries: Sequence[WatchlistEntry],
    *,
    quotes_by_symbol: Mapping[str, float],
    excluded: Collection[str],
) -> dict[str, WatchlistEntry]:
    result: dict[str, WatchlistEntry] = {}
    for raw in entries:
        if raw.symbol in excluded:
            continue
        clean = _sanitize_entry(raw, quotes_by_symbol)
        existing = result.get(clean.symbol)
        if existing is None or clean.screen_score > existing.screen_score:
            result[clean.symbol] = clean
    return result


def _reconcile_unrestricted_flat(
    *,
    proposed_flat: Sequence[WatchlistEntry],
    fallback_by_sym: Mapping[str, WatchlistEntry],
    pinned: Mapping[str, WatchlistEntry],
    flat_cap: int,
    flat_floor: int,
) -> list[WatchlistEntry]:
    chosen = {entry.symbol: entry for entry in proposed_flat[:flat_cap]}
    _backfill_flat(
        chosen,
        fallback_by_sym=fallback_by_sym,
        pinned=pinned,
        flat_cap=flat_cap,
        flat_floor=flat_floor,
    )
    return list(chosen.values())


def _reconcile_post_open_flat(
    *,
    prior_flat: Sequence[WatchlistEntry],
    proposed_by_sym: Mapping[str, WatchlistEntry],
    proposed_flat: Sequence[WatchlistEntry],
    fallback_by_sym: Mapping[str, WatchlistEntry],
    pinned: Mapping[str, WatchlistEntry],
    flat_cap: int,
    flat_floor: int,
    max_replacements: int,
) -> list[WatchlistEntry]:
    prior_syms = {entry.symbol for entry in prior_flat}
    kept_reendorsed = sorted(
        (proposed_by_sym[entry.symbol] for entry in prior_flat if entry.symbol in proposed_by_sym),
        key=lambda e: (-e.screen_score, e.symbol),
    )
    kept_other = sorted(
        (entry for entry in prior_flat if entry.symbol not in proposed_by_sym),
        key=lambda e: (-e.screen_score, e.symbol),
    )
    kept_pool = [*kept_reendorsed, *kept_other]

    must_keep_count = min(flat_cap, max(0, len(prior_flat) - max_replacements))
    mandatory_kept = kept_pool[:must_keep_count]
    open_slots = max(0, flat_cap - len(mandatory_kept))

    optional_kept = kept_pool[must_keep_count:]
    new_pool = [entry for entry in proposed_flat if entry.symbol not in prior_syms][
        :max_replacements
    ]
    competitive = sorted(
        [*optional_kept, *new_pool],
        key=lambda e: (-e.screen_score, e.symbol),
    )[:open_slots]

    chosen: dict[str, WatchlistEntry] = {
        entry.symbol: entry for entry in [*mandatory_kept, *competitive]
    }
    _backfill_flat(
        chosen,
        fallback_by_sym=fallback_by_sym,
        pinned=pinned,
        flat_cap=flat_cap,
        flat_floor=flat_floor,
        prior_syms=prior_syms,
        max_replacements=max_replacements,
    )
    return list(chosen.values())


def _backfill_flat(
    chosen: dict[str, WatchlistEntry],
    *,
    fallback_by_sym: Mapping[str, WatchlistEntry],
    pinned: Mapping[str, WatchlistEntry],
    flat_cap: int,
    flat_floor: int,
    prior_syms: Collection[str] | None = None,
    max_replacements: int | None = None,
) -> None:
    if len(chosen) >= flat_floor:
        return
    new_count = sum(1 for sym in chosen if sym not in prior_syms) if prior_syms is not None else 0
    extras = sorted(
        (e for sym, e in fallback_by_sym.items() if sym not in pinned and sym not in chosen),
        key=lambda e: (-e.screen_score, e.symbol),
    )
    for entry in extras:
        if len(chosen) >= flat_floor or len(chosen) >= flat_cap:
            break
        is_new = prior_syms is not None and entry.symbol not in prior_syms
        if is_new and max_replacements is not None and new_count >= max_replacements:
            continue
        chosen[entry.symbol] = entry
        if is_new:
            new_count += 1
