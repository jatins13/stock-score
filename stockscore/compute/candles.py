"""Daily bars → weekly or monthly candles. Pure, like everything in this package.

The report lets a reader switch the candle period, and this is where that
switch's arithmetic lives — not in `report.py`, which is a view and does no
arithmetic (doc 3 S2), and not in JavaScript, where it would be untestable by a
suite that prides itself on running offline in seconds.

Deliberately plain Python rather than `DataFrame.resample`. Two reasons, and the
second is the real one:

* the input is already a `list[PriceBar]`, so a frame round-trip buys nothing;
* `resample("W")` labels each group by the period *end*, which for an
  in-progress week emits a bar dated next Friday. A bar dated in the future is
  precisely the class of quiet lie this project is built to make impossible, so
  every aggregate here is labelled with the last date that actually traded.
"""

from collections.abc import Callable, Iterable
from datetime import date
from itertools import groupby
from typing import Literal

from stockscore.evidence import PriceBar

#: What the report's period selector offers. "1d" is the stored granularity and
#: therefore the identity case.
Period = Literal["1d", "1w", "1mo"]

#: A bar's group key. ISO week rather than "every 7th day" so weeks start on
#: Monday and a holiday-shortened week is still one candle.
_KEYS: dict[str, Callable[[date], tuple[int, ...]]] = {
    "1w": lambda d: d.isocalendar()[:2],
    "1mo": lambda d: (d.year, d.month),
}


def resample(bars: Iterable[PriceBar], period: Period = "1d") -> list[PriceBar]:
    """Aggregate daily OHLCV into `period` candles.

    open is the group's first open, close its last close, high/low the extremes
    across it, and volume the sum — the standard aggregation, and the only one
    that keeps a weekly candle honest about the range it spans.

    A partial trailing group (the week or month still in progress) is returned
    as a partial candle, dated its last real trading day. Dropping it would hide
    the most recent price, which is the one the reader came for.
    """
    ordered = sorted(bars, key=lambda b: b.date)
    if period == "1d":
        return ordered

    try:
        key = _KEYS[period]
    except KeyError:
        raise ValueError(f"unknown candle period {period!r}") from None

    return [_merge(list(group)) for _, group in groupby(ordered, key=lambda b: key(b.date))]


def _merge(group: list[PriceBar]) -> PriceBar:
    return PriceBar(
        # the last day that traded, never the period's nominal end
        date=group[-1].date,
        open=group[0].open,
        high=max(b.high for b in group),
        low=min(b.low for b in group),
        close=group[-1].close,
        volume=sum(b.volume for b in group),
    )
