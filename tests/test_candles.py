"""Candle resampling — the arithmetic behind the report's period selector.

Hand-derivable throughout, in the style of `test_technicals.py`: every expected
value here can be checked by reading the fixture, which is the only kind of
expectation worth having about an aggregation.
"""

from datetime import date, timedelta

import pytest

from stockscore.compute.candles import resample
from stockscore.evidence import PriceBar


def bar(day: date, *, o: float, h: float, low: float, c: float, v: float = 100.0) -> PriceBar:
    return PriceBar(date=day, open=o, high=h, low=low, close=c, volume=v)


#: Mon 2026-08-03 .. Fri 2026-08-07, then Mon 2026-08-10 .. Wed 2026-08-12.
#: Two ISO weeks, the second deliberately partial.
WEEK1 = [
    bar(date(2026, 8, 3), o=100, h=105, low=99, c=104, v=10),
    bar(date(2026, 8, 4), o=104, h=108, low=103, c=107, v=20),
    bar(date(2026, 8, 5), o=107, h=110, low=95, c=96, v=30),  # the week's low
    bar(date(2026, 8, 6), o=96, h=112, low=96, c=111, v=40),  # the week's high
    bar(date(2026, 8, 7), o=111, h=111, low=106, c=109, v=50),
]
WEEK2 = [
    bar(date(2026, 8, 10), o=109, h=115, low=108, c=114, v=60),
    bar(date(2026, 8, 11), o=114, h=116, low=112, c=113, v=70),
    bar(date(2026, 8, 12), o=113, h=118, low=111, c=117, v=80),
]


def test_daily_is_the_identity_case():
    assert resample(WEEK1, "1d") == WEEK1


def test_a_week_aggregates_open_first_close_last_and_the_extremes_across():
    (candle,) = resample(WEEK1, "1w")

    assert candle.open == 100  # Monday's open
    assert candle.close == 109  # Friday's close
    assert candle.high == 112  # Thursday's spike
    assert candle.low == 95  # Wednesday's dip
    assert candle.volume == 150  # 10+20+30+40+50


def test_iso_weeks_split_on_monday():
    assert len(resample(WEEK1 + WEEK2, "1w")) == 2


def test_a_partial_trailing_week_is_kept_not_dropped():
    """It holds the most recent price, which is the one the reader came for."""
    _, latest = resample(WEEK1 + WEEK2, "1w")

    assert latest.close == 117
    assert latest.volume == 210  # 60+70+80, three days, not five


def test_a_candle_is_dated_its_last_real_trading_day():
    """`resample("W")` in pandas would label this 2026-08-16, a Sunday that has
    not happened. A bar dated in the future is a quiet lie about when the price
    was true — the exact failure mode this codebase exists to prevent."""
    _, partial = resample(WEEK1 + WEEK2, "1w")

    assert partial.date == date(2026, 8, 12)  # Wednesday, the last day that traded


def test_a_short_week_is_still_one_candle():
    """A holiday-shortened week must not become two, and must not borrow a day
    from its neighbour."""
    tuesday_to_thursday = WEEK1[1:4]

    (candle,) = resample(tuesday_to_thursday, "1w")

    assert candle.date == date(2026, 8, 6)
    assert candle.open == 104


def test_months_split_on_the_calendar_not_every_thirty_days():
    july = [bar(date(2026, 7, 30), o=90, h=91, low=89, c=90)]
    august = WEEK1 + WEEK2

    monthly = resample(july + august, "1mo")

    assert [c.date for c in monthly] == [date(2026, 7, 30), date(2026, 8, 12)]
    assert monthly[1].open == 100  # August opens at August's first open


def test_a_year_boundary_does_not_merge_two_januaries():
    """(year, month) rather than month alone — the bug you only see in
    January."""
    spanning = [
        bar(date(2025, 1, 15), o=10, h=11, low=9, c=10),
        bar(date(2026, 1, 15), o=20, h=21, low=19, c=20),
    ]

    assert len(resample(spanning, "1mo")) == 2


def test_isoweek_new_year_does_not_merge_two_years():
    """2025-12-29 is ISO week 2026-W01, and so is 2026-01-02 — the same ISO
    week, correctly one candle. `isocalendar()[:2]` carries the ISO year, which
    is why this works; `d.year` alone would split it."""
    across = [
        bar(date(2025, 12, 29), o=10, h=11, low=9, c=10),
        bar(date(2026, 1, 2), o=10, h=12, low=10, c=12),
    ]

    (candle,) = resample(across, "1w")

    assert candle.open == 10
    assert candle.close == 12


def test_input_order_does_not_matter():
    """Bars arrive from `db.load_bars` sorted, but an aggregation that silently
    depends on that is one refactor from being wrong."""
    assert resample(list(reversed(WEEK1)), "1w") == resample(WEEK1, "1w")


def test_no_bars_is_no_candles_not_an_error():
    assert resample([], "1w") == []


def test_one_bar_survives_as_a_one_day_candle():
    (candle,) = resample(WEEK1[:1], "1mo")

    assert candle == WEEK1[0]


def test_an_unknown_period_is_rejected_loudly():
    with pytest.raises(ValueError, match="1h"):
        resample(WEEK1, "1h")  # type: ignore[arg-type]


def test_five_years_of_dailies_reduce_to_a_plausible_number_of_candles():
    """Guards the whole point of the feature: monthly must actually thin the
    series, or the selector is decoration."""
    start = date(2021, 8, 17)
    daily = [
        bar(start + timedelta(days=i), o=100, h=101, low=99, c=100)
        for i in range(365 * 5)
        if (start + timedelta(days=i)).weekday() < 5
    ]

    assert len(resample(daily, "1mo")) == 61  # 5 years plus the partial month
    assert 260 <= len(resample(daily, "1w")) <= 262
