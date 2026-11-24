"""Counterfactual entry guards over one session's recorded fills.

The fills are grouped into per-symbol round trips (flat to flat). A guard then decides, entry by
entry in time order, whether it would have blocked each trip given the trips it had already let
through that day. A blocked entry simply removes its round trip and that trip's P&L.

This is a counterfactual over what actually filled, not a replay. Knock-on effects are ignored:
the cash a blocked trip would have freed, the different decisions the agent might have made, and
any later trips that only happened because of the blocked one all stay exactly as recorded.

A position held at the open was entered on an earlier day, so it becomes a carried trip: it shapes
the guards' view of the book (open positions per sector, stops taken today) but is never blocked,
and its P&L is left out of the day's totals, which cover today's entries only.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict

from drover.core.models import Fill, OrderSide, Position, SymbolPlan
from drover.research.attribution import STOP_EXIT_PREFIX, is_core_exit

_PLAN_REF = re.compile(r"plan-(\d+):\d+")


class RoundTrip(BaseModel):
    """One symbol's position from flat to flat (or to the end of the fills, if still held)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    symbol: str
    entry_at: datetime  # the first buy fill, or the session open for a carried trip
    exit_at: datetime | None  # the fill that brought the position back to zero; None if open
    qty: int  # peak shares held
    pnl: float  # sell proceeds - buy cost, plus the open shares at their mark
    stopped: bool  # closed by a deterministic Lane 0 stop
    carried: bool = False  # held at the open, so entered on an earlier day

    def is_open_at(self, at: datetime) -> bool:
        """Whether the position was held at `at`."""
        return self.entry_at <= at and (self.exit_at is None or self.exit_at > at)


class GuardOutcome(BaseModel):
    """The trips a guard let through and the ones it would have blocked.

    Carried trips are always in `admitted` but count toward neither P&L total.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    admitted: tuple[RoundTrip, ...]
    blocked: tuple[RoundTrip, ...]

    @property
    def pnl(self) -> float:
        """The P&L of today's admitted entries; carried trips are excluded."""
        return sum(trip.pnl for trip in self.admitted if not trip.carried)

    @property
    def blocked_pnl(self) -> float:
        """The P&L the blocked trips actually made."""
        return sum(trip.pnl for trip in self.blocked)


type Guard = Callable[[Sequence[RoundTrip], RoundTrip], bool]
"""Given the trips admitted so far and a candidate entry, True when the entry is blocked."""


@dataclass
class _OpenTrip:
    symbol: str
    entry_at: datetime
    held: int = 0
    peak: int = 0
    cash: float = 0.0  # sell proceeds - buy cost so far
    carried: bool = False

    def apply(self, fill: Fill) -> None:
        sign = 1 if fill.side is OrderSide.BUY else -1
        self.held += sign * fill.qty
        self.peak = max(self.peak, self.held)
        self.cash -= sign * fill.qty * fill.price

    def to_trip(self, *, exit_at: datetime | None, pnl: float, stopped: bool) -> RoundTrip:
        return RoundTrip(
            symbol=self.symbol,
            entry_at=self.entry_at,
            exit_at=exit_at,
            qty=self.peak,
            pnl=pnl,
            stopped=stopped,
            carried=self.carried,
        )


def build_round_trips(
    fills: Sequence[Fill],
    plan_revisions: Sequence[SymbolPlan],
    marks: Mapping[str, float],
    *,
    opening: Sequence[Position] = (),
    opened_at: datetime | None = None,
) -> list[RoundTrip]:
    """Group long-only fills into round trips, ordered by entry time.

    Args:
        fills: one session's fills.
        plan_revisions: the plans the fills' refs point at, to tell stop exits apart.
        marks: a price per symbol, used only for trips still open after the last fill.
        opening: positions held at the open; each with shares starts a carried trip at its
            average cost, which today's buys join until it is flat. Rows at zero are ignored.
        opened_at: the carried trips' entry time (the session open); required with `opening`.

    Raises:
        ValueError: an opening position is short, `opening` is given without `opened_at`, a sell
            exceeds the open position, a closing fill's ref names no plan, or a trip is still
            open and its symbol has no mark.
    """
    stop_plan_ids = {
        plan.plan_id
        for plan in plan_revisions
        if is_core_exit(plan) and plan.reason.startswith(STOP_EXIT_PREFIX)
    }
    open_trips = _carried_trips(opening, opened_at)
    trips: list[RoundTrip] = []
    for fill in sorted(fills, key=lambda f: f.ts):
        trip = open_trips.get(fill.symbol)
        if fill.side is OrderSide.BUY:
            if trip is None:
                trip = open_trips[fill.symbol] = _OpenTrip(fill.symbol, fill.ts)
            trip.apply(fill)
            continue
        if trip is None or fill.qty > trip.held:
            held = trip.held if trip else 0
            raise ValueError(
                f"sell fill on order {fill.order_id} for {fill.qty} {fill.symbol} exceeds "
                f"the open position of {held}"
            )
        trip.apply(fill)
        if trip.held == 0:
            stopped = _plan_id(fill) in stop_plan_ids
            trips.append(trip.to_trip(exit_at=fill.ts, pnl=trip.cash, stopped=stopped))
            del open_trips[fill.symbol]
    for trip in open_trips.values():
        mark = marks.get(trip.symbol)
        if mark is None:
            raise ValueError(f"no mark for {trip.symbol}, which is still open after the last fill")
        trips.append(trip.to_trip(exit_at=None, pnl=trip.cash + trip.held * mark, stopped=False))
    return sorted(trips, key=lambda t: t.entry_at)


def _carried_trips(opening: Sequence[Position], opened_at: datetime | None) -> dict[str, _OpenTrip]:
    if not opening:
        return {}
    if opened_at is None:
        raise ValueError("opening positions need opened_at, the session open")
    trips: dict[str, _OpenTrip] = {}
    for position in opening:
        if position.qty < 0:
            raise ValueError(f"opening position in {position.symbol} is short ({position.qty})")
        if position.qty == 0:
            continue
        trips[position.symbol] = _OpenTrip(
            position.symbol,
            opened_at,
            held=position.qty,
            peak=position.qty,
            cash=-position.qty * position.avg_cost,
            carried=True,
        )
    return trips


def _plan_id(fill: Fill) -> int:
    match = _PLAN_REF.fullmatch(fill.ref)
    if match is None:
        raise ValueError(f"fill on order {fill.order_id} has ref {fill.ref!r}, not plan-<id>:<n>")
    return int(match.group(1))


def pause_after_stops(count: int, pause: timedelta | None) -> Guard:
    """Block entries once `count` admitted trips, carried ones included, have been stopped out.

    With `pause=None` the block lasts for the rest of the day. With a `pause`, only stops whose
    exit falls within `(entry - pause, entry]` count, so the block lifts as they age out.
    """

    def blocked(admitted: Sequence[RoundTrip], candidate: RoundTrip) -> bool:
        at = candidate.entry_at
        recent = [
            trip.exit_at
            for trip in admitted
            if trip.stopped and trip.exit_at is not None and trip.exit_at <= at
        ]
        if pause is not None:
            recent = [exit_at for exit_at in recent if exit_at > at - pause]
        return len(recent) >= count

    return blocked


def entry_pace(max_entries: int, window: timedelta) -> Guard:
    """Block an entry when `max_entries` of today's entries fall within `(entry - window, entry]`.

    Carried trips were entered on an earlier day and do not count.
    """

    def blocked(admitted: Sequence[RoundTrip], candidate: RoundTrip) -> bool:
        at = candidate.entry_at
        recent = sum(
            1 for trip in admitted if not trip.carried and at - window < trip.entry_at <= at
        )
        return recent >= max_entries

    return blocked


def sector_limit(max_open: int, sectors: Mapping[str, str]) -> Guard:
    """Block an entry when `max_open` admitted trips in its sector are open at its entry.

    Carried trips count as open positions. Symbols missing from `sectors` are never blocked by
    this guard.
    """

    def blocked(admitted: Sequence[RoundTrip], candidate: RoundTrip) -> bool:
        sector = sectors.get(candidate.symbol)
        if sector is None:
            return False
        at = candidate.entry_at
        held = sum(
            1 for trip in admitted if sectors.get(trip.symbol) == sector and trip.is_open_at(at)
        )
        return held >= max_open

    return blocked


def apply_guard(trips: Sequence[RoundTrip], guard: Guard) -> GuardOutcome:
    """Walk the trips in entry order; a blocked trip does not count toward later decisions.

    A carried trip is always admitted, since a guard cannot block an entry made on an earlier day.
    At equal entry times carried trips go first, so an entry filled at the open is judged
    against the holdings already there.
    """
    admitted: list[RoundTrip] = []
    blocked: list[RoundTrip] = []
    for trip in sorted(trips, key=lambda t: (t.entry_at, not t.carried)):
        (blocked if not trip.carried and guard(admitted, trip) else admitted).append(trip)
    return GuardOutcome(admitted=tuple(admitted), blocked=tuple(blocked))
