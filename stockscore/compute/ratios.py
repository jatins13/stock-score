"""Fundamental ratios — YOUR CODE GOES HERE.

Week 1's job is narrower than it looks. You are not computing ratios from raw
statements yet; yfinance already gives most of them. The engineering worth doing
is the *None discipline*: a ratio the provider does not have must arrive at the
report as MISSING, never as 0.0.

That sounds pedantic until you notice a company with negative earnings has no
meaningful P/E, and a 0.0 there reads as "infinitely cheap" to any downstream
weighted sum. Doc 5 §05 is explicit: absent inputs return None so freshness and
coverage stay in charge, rather than being faked into the arithmetic.

`tests/test_ratios.py` specifies the behaviour.
"""

import math
from datetime import date
from typing import Any

from stockscore.evidence import Datum, Provenance

#: our name -> the key yfinance's `Ticker.info` uses.
#: Verified present for RELIANCE.NS: trailingPE, priceToBook, debtToEquity,
#: profitMargins, enterpriseToEbitda, revenueGrowth, earningsGrowth, marketCap.
#: Verified ABSENT (None) for RELIANCE.NS: returnOnEquity, currentRatio.
#: Both cases must work; the second is the one that catches bugs.
RATIO_KEYS: dict[str, str] = {
    "pe": "trailingPE",
    "forward_pe": "forwardPE",
    "pb": "priceToBook",
    "ev_ebitda": "enterpriseToEbitda",
    "roe": "returnOnEquity",
    "debt_to_equity": "debtToEquity",
    "profit_margin": "profitMargins",
    "operating_margin": "operatingMargins",
    "revenue_growth": "revenueGrowth",
    "earnings_growth": "earningsGrowth",
    "current_ratio": "currentRatio",
    "market_cap": "marketCap",
    "dividend_yield": "dividendYield",
}

#: Ratios that are meaningless when non-positive. A negative P/E means losses,
#: which is information — but it is not a valuation multiple, so it must not be
#: scored as one (doc 5 §05).
POSITIVE_ONLY: frozenset[str] = frozenset({"pe", "forward_pe", "pb", "ev_ebitda"})


# --------------------------------------------------------------------------
# --- implement these ---
# --------------------------------------------------------------------------


def extract(info: dict[str, Any], as_of: date, source: str = "yfinance") -> dict[str, Datum]:
    """Pull every ratio in `RATIO_KEYS` out of a provider `info` dict.

    Rules the tests enforce:
      * A key absent from `info`            -> absent from the result.
      * A key present but None              -> absent from the result.
      * A key in POSITIVE_ONLY that is <= 0 -> absent from the result.
      * A value that is not a real number   -> absent from the result.
        Two traps the tests check. (1) `float("inf")` is a perfectly valid float,
        so type-checking is not enough — use `math.isfinite`. (2) In Python
        `bool` is a SUBCLASS of `int`, so `isinstance(True, int)` is True and a
        stray `True` would sail through as the number 1.0.
      * Everything surviving -> Datum.of(float(value), Provenance(...)) with
        the given `source` and `as_of`.

    Note the shape of this: it is a filter, not a transform. Four small rules,
    and the whole "no fake zeros" guarantee falls out of them. This is the
    Pythonic version of a builder with validation — a dict comprehension plus a
    predicate, not a class.
    """
    # One Provenance shared by every Datum in this call, and that is the honest
    # model: these values all came out of the same fetch, so they genuinely have
    # the same source and the same as_of.
    prov = Provenance(source=source, as_of=as_of)

    # `key in info` and `is_usable(...)` are both guards in the `if` clause, so
    # a rejected value is never constructed — no partially-built Datum to clean
    # up, and the four rules stay in one readable place.
    return {
        name: Datum.of(float(info[key]), prov)
        for name, key in RATIO_KEYS.items()
        if key in info and is_usable(name, info[key])
    }


def is_usable(name: str, value: Any) -> bool:
    """True if `value` may become a `Datum` for the ratio called `name`.

    Factored out on purpose: it is the single place the four rules live, it is
    directly unit-testable without building a Provenance, and `extract` becomes
    a one-line comprehension over it.
    """
    # `bool` first: it is a subclass of `int`, so the isinstance below would
    # otherwise wave `True` through as the number 1.0.
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    # inf and nan are both legal floats and neither is a ratio.
    if not math.isfinite(value):
        return False
    return not (name in POSITIVE_ONLY and value <= 0)


def median(values: list[float]) -> float | None:
    """Median of `values`, or None if empty.

    Median and not mean, deliberately (doc 5 §05): one outlier peer must not be
    able to skew an anchor. Even-length lists average the two middle values.

    Write it yourself rather than importing `statistics.median` — it is four
    lines, and `sorted()` plus integer division plus a slice is a compact tour
    of the Python idioms you will use constantly.
    """
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    # odd length -> the middle element; even -> the mean of the two middles
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2
