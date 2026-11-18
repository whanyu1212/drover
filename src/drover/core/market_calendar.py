"""Versioned NYSE regular-session calendar (spec chapter 02, session calendar).

One table of holidays and 1:00 p.m. early closes drives every session decision: trading days,
the open and close, and the pre-close overnight gate (close minus 15 minutes). Dates outside
the table raise `UnsupportedCalendarDateError` instead of being guessed as weekday sessions,
so an expired calendar stops the core rather than trading a holiday.

Sources: 2026-2028 from NYSE's "Holidays & Trading Hours" table
(https://www.nyse.com/markets/hours-calendars, read 17 Nov 2026), cross-checked against the
monthly trading-day counts in NYSE's Trading_Days.pdf. 2025 holidays are carried from the
repository's earlier list and its early closes were added from NYSE's 2025 schedule; neither
was re-fetched from NYSE. Extend the table and bump
`CALENDAR_VERSION` before `COVERAGE_END`.
"""

import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

NEW_YORK = ZoneInfo("America/New_York")
CALENDAR_VERSION = "nyse-2025-2028.1"
COVERAGE_START = date(2025, 1, 1)
COVERAGE_END = date(2028, 12, 31)
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)
PRE_CLOSE_LEAD = timedelta(minutes=15)

_HOLIDAYS: frozenset[date] = frozenset(
    {
        # 2025 (carried over; includes the Jan 9 National Day of Mourning closure)
        date(2025, 1, 1),
        date(2025, 1, 9),
        date(2025, 1, 20),
        date(2025, 2, 17),
        date(2025, 4, 18),
        date(2025, 5, 26),
        date(2025, 6, 19),
        date(2025, 7, 4),
        date(2025, 9, 1),
        date(2025, 11, 27),
        date(2025, 12, 25),
        # 2026
        date(2026, 1, 1),
        date(2026, 1, 19),
        date(2026, 2, 16),
        date(2026, 4, 3),
        date(2026, 5, 25),
        date(2026, 6, 19),
        date(2026, 7, 3),  # Independence Day observed
        date(2026, 9, 7),
        date(2026, 11, 26),
        date(2026, 12, 25),
        # 2027
        date(2027, 1, 1),
        date(2027, 1, 18),
        date(2027, 2, 15),
        date(2027, 3, 26),
        date(2027, 5, 31),
        date(2027, 6, 18),  # Juneteenth observed
        date(2027, 7, 5),  # Independence Day observed
        date(2027, 9, 6),
        date(2027, 11, 25),
        date(2027, 12, 24),  # Christmas observed
        # 2028: New Year's Day falls on a Saturday and is not observed.
        date(2028, 1, 17),
        date(2028, 2, 21),
        date(2028, 4, 14),
        date(2028, 5, 29),
        date(2028, 6, 19),
        date(2028, 7, 4),
        date(2028, 9, 4),
        date(2028, 11, 23),
        date(2028, 12, 25),
    }
)

_EARLY_CLOSES: frozenset[date] = frozenset(
    {
        # 2025 (not re-fetched from NYSE)
        date(2025, 7, 3),
        date(2025, 11, 28),
        date(2025, 12, 24),
        # 2026
        date(2026, 11, 27),
        date(2026, 12, 24),
        # 2027
        date(2027, 11, 26),
        # 2028
        date(2028, 7, 3),
        date(2028, 11, 24),
    }
)


class UnsupportedCalendarDateError(ValueError):
    """A date outside the versioned calendar; trading on it would mean guessing."""


@dataclass(frozen=True)
class Session:
    """One NYSE regular session in New York time."""

    day: date
    open: datetime
    close: datetime

    @property
    def pre_close_start(self) -> datetime:
        """Start of the overnight gate and pre-close review: close minus 15 minutes."""
        return self.close - PRE_CLOSE_LEAD

    @property
    def early_close(self) -> bool:
        return self.close.time() == EARLY_CLOSE


def session_for(day: date) -> Session | None:
    """The regular session on `day`, or None on weekends and holidays.

    Raises:
        UnsupportedCalendarDateError: `day` is outside the calendar's coverage.
    """
    _require_covered(day)
    if day.weekday() >= 5 or day in _HOLIDAYS:
        return None
    close = EARLY_CLOSE if day in _EARLY_CLOSES else REGULAR_CLOSE
    return Session(
        day=day,
        open=datetime.combine(day, REGULAR_OPEN, tzinfo=NEW_YORK),
        close=datetime.combine(day, close, tzinfo=NEW_YORK),
    )


def session_at(at: datetime) -> Session | None:
    """The session on the New York date of `at` (whether or not it is open at `at`)."""
    return session_for(at.astimezone(NEW_YORK).date())


def is_trading_day(day: date) -> bool:
    return session_for(day) is not None


def previous_trading_day(day: date) -> date:
    cursor = day - timedelta(days=1)
    while not is_trading_day(cursor):
        cursor -= timedelta(days=1)
    return cursor


def session_on_or_after(at: datetime) -> Session:
    """The session on `at`'s New York date, or the next one when that date is not trading.

    Raises:
        UnsupportedCalendarDateError: the search runs past the calendar's coverage.
    """
    day = at.astimezone(NEW_YORK).date()
    while (session := session_for(day)) is None:
        day += timedelta(days=1)
    return session


def latest_completed_session(at: datetime) -> date:
    """The most recent session whose close is at or before `at`."""
    session = session_at(at)
    if session is not None and at >= session.close:
        return session.day
    return previous_trading_day(at.astimezone(NEW_YORK).date())


def ensure_coverage(
    today: date,
    *,
    horizon: timedelta = timedelta(days=30),
    warn_within: timedelta = timedelta(days=60),
) -> None:
    """Refuse to run unless the calendar covers today and the next `horizon`.

    Logs a warning once coverage ends within `warn_within`, so the next year's dates can be
    added before the core has to stop.

    Raises:
        UnsupportedCalendarDateError: today or the horizon falls outside coverage.
    """
    _require_covered(today)
    _require_covered(today + horizon)
    if COVERAGE_END - today <= warn_within:
        logger.warning(
            "market calendar %s covers only through %s; extend it before then",
            CALENDAR_VERSION,
            COVERAGE_END,
        )


def _require_covered(day: date) -> None:
    if not COVERAGE_START <= day <= COVERAGE_END:
        raise UnsupportedCalendarDateError(
            f"{day} is outside market calendar {CALENDAR_VERSION} "
            f"({COVERAGE_START} to {COVERAGE_END})"
        )
