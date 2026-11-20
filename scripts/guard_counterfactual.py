"""Which of a session's entries would an entry guard have blocked, and what would it have saved?

Reads one recorded session from a state database (read-only), groups its fills into round trips
and, for each candidate guard, removes the round trips it would have blocked. This is a
counterfactual over the recorded fills, not a replay: freed cash and different agent decisions
are ignored. Trips still open at the close are marked at the last quote received by then.

Known limit: a session that starts with a position already held is refused, because round trips
are built from a flat start. Opening holdings come from the last account observation received
by the open.
"""

import argparse
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time, timedelta
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from drover.core import market_calendar
from drover.core.market_calendar import NEW_YORK, Session
from drover.core.models import SessionActivity
from drover.core.store import StateStore
from drover.research.guards import (
    Guard,
    RoundTrip,
    apply_guard,
    build_round_trips,
    entry_pace,
    pause_after_stops,
    sector_limit,
)

_SECTORS = TypeAdapter(dict[str, str])


def _candidate_guards(sectors: Mapping[str, str] | None) -> list[tuple[str, Guard]]:
    guards: list[tuple[str, Guard]] = [
        ("stop for the day after 2 stops", pause_after_stops(2, None)),
        ("stop for the day after 3 stops", pause_after_stops(3, None)),
        ("pause 30m after 2 stops", pause_after_stops(2, timedelta(minutes=30))),
        ("max 3 entries per 15m", entry_pace(3, timedelta(minutes=15))),
        ("max 4 entries per 30m", entry_pace(4, timedelta(minutes=30))),
    ]
    if sectors is not None:
        guards += [
            ("max 2 open per sector", sector_limit(2, sectors)),
            ("max 3 open per sector", sector_limit(3, sectors)),
        ]
    return guards


def _read_session(
    path: Path, session: Session
) -> tuple[SessionActivity, dict[str, float], list[str] | None]:
    """The session's activity, last quotes by the close, and the symbols held at the open.

    The holdings are None when no account observation was recorded by the open.
    """
    # The whole New York date, as the session report reads it: a fill found while the close
    # cancels orders carries the broker's update time, which can be later than the close.
    day_start = datetime.combine(session.day, time(0), tzinfo=NEW_YORK)
    store = StateStore(path, read_only=True)
    try:
        activity = store.session_activity(day_start, day_start + timedelta(days=1))
        observations = store.account_history(as_of=session.open)
        held = (
            sorted(p.symbol for p in observations[-1].positions if p.qty != 0)
            if observations
            else None
        )
        marks: dict[str, float] = {}
        for symbol in {fill.symbol for fill in activity.fills}:
            quotes = [q for q in store.quote_history(symbol) if q.received_at <= session.close]
            if quotes:
                marks[symbol] = quotes[-1].quote.last_price
    finally:
        store.close()
    return activity, marks, held


def _ending(trip: RoundTrip) -> str:
    if trip.exit_at is None:
        return "open"
    return "stop" if trip.stopped else "other"


def _print_report(
    session_date: date,
    fill_count: int,
    trips: Sequence[RoundTrip],
    guards: Sequence[tuple[str, Guard]],
) -> None:
    actual = sum(trip.pnl for trip in trips)
    print(f"Session {session_date}: {len(trips)} round trips from {fill_count} fills")
    print()
    print(f"{'entry ET':<9}{'symbol':<10}{'qty':>6}{'pnl':>12}  ended")
    for trip in trips:
        entry = trip.entry_at.astimezone(NEW_YORK).strftime("%H:%M:%S")
        print(f"{entry:<9}{trip.symbol:<10}{trip.qty:>6}{trip.pnl:>12,.2f}  {_ending(trip)}")
    print(f"{'actual day P&L':<25}{actual:>12,.2f}")
    print()
    print(
        f"{'guard':<32}{'blocked':>8}{'blocked P&L':>13}{'day P&L':>12}{'vs actual':>12}"
        "  blocked symbols"
    )
    for name, guard in guards:
        outcome = apply_guard(trips, guard)
        symbols = ", ".join(trip.symbol for trip in outcome.blocked) or "-"
        print(
            f"{name:<32}{len(outcome.blocked):>8}{outcome.blocked_pnl:>13,.2f}"
            f"{outcome.pnl:>12,.2f}{outcome.pnl - actual:>+12,.2f}  {symbols}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="recorded state database")
    parser.add_argument(
        "--session-date",
        type=date.fromisoformat,
        required=True,
        help="New York session date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--sectors", type=Path, help='JSON object mapping symbols to sectors, e.g. {"US.AMD": ...}'
    )
    args = parser.parse_args()

    sectors: dict[str, str] | None = None
    if args.sectors is not None:
        try:
            sectors = _SECTORS.validate_json(args.sectors.read_bytes())
        except (OSError, ValidationError) as err:
            parser.exit(1, f"{args.sectors}: not a JSON object of symbol to sector: {err}\n")
    if not args.db.is_file():
        parser.exit(1, f"{args.db}: no such database\n")
    try:
        session = market_calendar.session_for(args.session_date)
    except market_calendar.UnsupportedCalendarDateError as err:
        parser.exit(1, f"{args.session_date}: {err}\n")
    if session is None:
        parser.exit(1, f"{args.session_date} is not a trading session\n")

    activity, marks, held = _read_session(args.db, session)
    if held is None:
        parser.exit(
            1,
            f"{args.session_date}: no account observation was recorded by the open, so a flat "
            "start cannot be confirmed\n",
        )
    if held:
        parser.exit(
            1,
            f"{args.session_date}: positions held at the open in {', '.join(held)}; sessions "
            "that start with a holding are not supported\n",
        )
    try:
        trips = build_round_trips(activity.fills, activity.plan_revisions, marks)
    except ValueError as err:
        parser.exit(1, f"{args.session_date}: {err}\n")
    _print_report(session.day, len(activity.fills), trips, _candidate_guards(sectors))


if __name__ == "__main__":
    main()
