"""Shared fixtures.

Everything here is synthetic and deterministic. No test in this suite touches
the network or the database — which is the payoff of doc 2 C5 (pure functions)
and C4 (one seam): you can replay the entire compute plane offline.

Python note (vs JUnit): a `@pytest.fixture` is `@Before` + dependency
injection in one. A test asks for a fixture by naming it as a parameter; there
is no annotation on the test itself.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from stockscore.evidence import (
    Datum,
    EvidenceStore,
    PriceBar,
    PriceBlock,
    Provenance,
)
from stockscore.instrument import equity


def make_frame(
    closes: list[float],
    *,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[float] | None = None,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    """Build an OHLCV frame shaped exactly like `sources.market.normalise_bars`
    returns: columns Open/High/Low/Close/Volume on a tz-naive DatetimeIndex."""
    n = len(closes)
    return pd.DataFrame(
        {
            "Open": closes,
            "High": highs if highs is not None else [c * 1.01 for c in closes],
            "Low": lows if lows is not None else [c * 0.99 for c in closes],
            "Close": closes,
            "Volume": volumes if volumes is not None else [1_000_000.0] * n,
        },
        index=pd.DatetimeIndex(pd.date_range(start, periods=n, freq="B"), name="Date"),
    )


@pytest.fixture
def ramp() -> pd.Series:
    """[1, 2, 3, 4, 5] — small enough to compute every expected value by hand."""
    return pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.fixture
def up14() -> pd.Series:
    """15 closes, 14 consecutive +1 deltas. An unbroken uptrend, so avg_loss is
    exactly 0 and RSI must be exactly 100."""
    return pd.Series([float(x) for x in range(100, 115)])


@pytest.fixture
def long_frame() -> pd.DataFrame:
    """300 business days of a gently trending, seeded random walk.

    300 rows because `sma_200` needs 200 and `all_technicals` must be able to
    produce every key. Seeded because a flaky indicator test is worse than none.
    """
    rng = np.random.default_rng(42)
    closes = 100 + np.cumsum(rng.normal(0.15, 1.2, 300))
    return make_frame([float(c) for c in closes])


@pytest.fixture
def reliance_info() -> dict[str, object]:
    """A real `Ticker.info` subset, captured from RELIANCE.NS.

    Kept verbatim including the Nones, because the Nones are what the ratio
    tests are actually about.
    """
    return {
        "longName": "Reliance Industries Limited",
        "sector": "Energy",
        "currency": "INR",
        "marketCap": 18_063_145_566_208,
        "trailingPE": 24.154905,
        "priceToBook": 1.9980692,
        "enterpriseToEbitda": 11.781,
        "debtToEquity": 36.653,
        "profitMargins": 0.066149995,
        "revenueGrowth": 0.297,
        "earningsGrowth": -0.224,
        "returnOnEquity": None,  # genuinely absent for this ticker
        "currentRatio": None,  # ditto
    }


@pytest.fixture
def sample_evidence() -> EvidenceStore:
    """A minimal but valid evidence store: price + one technical, nothing else.

    Exercises the interesting path — most dimensions MISSING, which is the
    normal case for an Indian mid-cap and the one doc 5 §02 is written for.
    """
    today = date(2026, 8, 7)
    bars = [
        PriceBar(
            date=today - timedelta(days=i),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0 + i,
            volume=1_000.0,
        )
        for i in range(4, -1, -1)
    ]
    prov = Provenance(source="yfinance", as_of=today)
    return EvidenceStore(
        instrument=equity("RELIANCE.NS", sector="Energy"),
        run_date=today,
        price=PriceBlock(bars=bars, prov=prov),
        technicals={"rsi_14": Datum.of(55.0, Provenance.computed(today))},
    )
