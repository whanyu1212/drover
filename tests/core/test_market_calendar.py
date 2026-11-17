import logging
from datetime import UTC, date, datetime, time

import pytest

from drover.core import market_calendar
from drover.core.market_calendar import NEW_YORK, UnsupportedCalendarDateError

# US cash equities trading days per month, from NYSE's Trading_Days.pdf.
_NYSE_MONTHLY_COUNTS = {
    2026: [20, 19, 22, 21, 20, 21, 22, 21, 21, 22, 20, 22],
    2027: [19, 19, 22, 22, 20, 21, 21, 22, 21, 21, 21, 22],
    2028: [20, 20, 23, 19, 22, 21, 20, 23, 20, 22, 21, 20],
}


def test_2025_trading_day_total() -> None:
    days = (
        date.fromordinal(n)
        for n in range(date(2025, 1, 1).toordinal(), date(2026, 1, 1).toordinal())
    )
    assert sum(market_calendar.is_trading_day(day) for day in days) == 250


def test_early_closes_are_covered_sessions() -> None:
    for day in market_calendar._EARLY_CLOSES:  # pyright: ignore[reportPrivateUsage]
        session = market_calendar.session_for(day)
        assert session is not None and session.early_close, day


@pytest.mark.parametrize("year", sorted(_NYSE_MONTHLY_COUNTS))
def test_matches_nyse_trading_day_counts(year: int) -> None:
    counts = [0] * 12
    day = date(year, 1, 1)
    while day.year == year:
        counts[day.month - 1] += market_calendar.is_trading_day(day)
        day = date.fromordinal(day.toordinal() + 1)

    assert counts == _NYSE_MONTHLY_COUNTS[year]


@pytest.mark.parametrize(
    ("day", "close"),
    [
        (date(2026, 11, 25), time(16, 0)),
        (date(2026, 11, 27), time(13, 0)),  # day after Thanksgiving
        (date(2026, 12, 24), time(13, 0)),  # Christmas Eve
        (date(2028, 7, 3), time(13, 0)),  # before Independence Day
        (date(2027, 11, 26), time(13, 0)),
        (date(2028, 11, 24), time(13, 0)),
        (date(2025, 7, 3), time(13, 0)),
        (date(2025, 11, 28), time(13, 0)),
        (date(2025, 12, 24), time(13, 0)),
        # Full days on dates that can look like early closes.
        (date(2026, 7, 2), time(16, 0)),
        (date(2027, 7, 2), time(16, 0)),
        (date(2027, 12, 23), time(16, 0)),
        (date(2028, 12, 22), time(16, 0)),
    ],
)
def test_session_close_and_gate(day: date, close: time) -> None:
    session = market_calendar.session_for(day)

    assert session is not None
    assert (session.open.time(), session.close.time()) == (time(9, 30), close)
    assert session.pre_close_start.time() == time(close.hour - 1, 45)
    assert session.early_close is (close == time(13, 0))


@pytest.mark.parametrize(
    ("day", "trading"),
    [
        (date(2026, 11, 26), False),  # Thanksgiving
        (date(2027, 1, 1), False),  # year rollover lands on a holiday
        (date(2027, 1, 4), True),
        (date(2027, 12, 24), False),  # Christmas observed
        (date(2027, 12, 31), True),  # New Year's 2028 is a Saturday and not observed early
        (date(2028, 1, 3), True),
        (date(2026, 11, 28), False),  # Saturday
    ],
)
def test_trading_days(day: date, trading: bool) -> None:
    assert market_calendar.is_trading_day(day) is trading


@pytest.mark.parametrize(
    ("day", "utc_offset"),
    [
        (date(2026, 3, 6), 5),
        (date(2026, 3, 9), 4),
        (date(2026, 10, 30), 4),
        (date(2026, 11, 2), 5),
    ],
)
def test_session_follows_dst(day: date, utc_offset: int) -> None:
    session = market_calendar.session_for(day)

    assert session is not None
    utc = [t.astimezone(UTC).time() for t in (session.open, session.pre_close_start, session.close)]
    assert utc == [time(9 + utc_offset, 30), time(15 + utc_offset, 45), time(16 + utc_offset, 0)]


@pytest.mark.parametrize("day", [date(2024, 12, 31), date(2029, 1, 2)])
def test_rejects_uncovered_dates(day: date) -> None:
    with pytest.raises(UnsupportedCalendarDateError, match=str(day)):
        market_calendar.session_for(day)


@pytest.mark.parametrize("day", [date(2025, 1, 1), date(2028, 12, 31)])
def test_covers_both_edges(day: date) -> None:
    assert market_calendar.session_for(day) is None  # a holiday and a Sunday, not an error


@pytest.mark.parametrize(
    ("at_ny", "expected"),
    [
        (datetime(2026, 11, 27, 12, 59), date(2026, 11, 25)),
        (datetime(2026, 11, 27, 13, 0), date(2026, 11, 27)),
        (datetime(2026, 11, 30, 9, 0), date(2026, 11, 27)),
        (datetime(2027, 1, 4, 8, 0), date(2026, 12, 31)),
    ],
)
def test_latest_completed_session(at_ny: datetime, expected: date) -> None:
    at = at_ny.replace(tzinfo=NEW_YORK)

    assert market_calendar.latest_completed_session(at) == expected


def test_coverage_check(caplog: pytest.LogCaptureFixture) -> None:
    market_calendar.ensure_coverage(date(2026, 11, 17))
    assert caplog.records == []

    with caplog.at_level(logging.WARNING):
        market_calendar.ensure_coverage(date(2028, 11, 1))
    assert "covers only through 2028-12-31" in caplog.text

    with pytest.raises(UnsupportedCalendarDateError):
        market_calendar.ensure_coverage(date(2028, 12, 15))  # 30-day horizon runs past coverage
