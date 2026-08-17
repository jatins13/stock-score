"""Shared fixtures.

Everything here is synthetic and deterministic. No test in this suite touches
the network or the database — which is the payoff of doc 2 C5 (pure functions)
and C4 (one seam): you can replay the entire compute plane offline.

Python note (vs JUnit): a `@pytest.fixture` is `@Before` + dependency
injection in one. A test asks for a fixture by naming it as a parameter; there
is no annotation on the test itself.
"""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from stockscore.config import Profile, Settings, load_profiles
from stockscore.evidence import (
    ConsensusBlock,
    Datum,
    EvidenceStore,
    Freshness,
    NewsItem,
    NewsSummary,
    PeerRow,
    PriceBar,
    PriceBlock,
    Provenance,
    QuarterFacts,
    SectionStatus,
)
from stockscore.instrument import equity


@pytest.fixture(autouse=True)
def _settings_ignore_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop `Settings()` reading the developer's `.env`.

    The suite already promises to touch no network and no database; reading the
    machine's own config is the same class of leak and fails the same way — at a
    distance, on someone else's machine. It surfaced when a `.env` set
    GEMINI_CHEAP_MODEL and a test asserting the shipped DEFAULT model started
    failing, which is a true statement about the .env and a useless one about
    the code under test.
    """
    monkeypatch.setattr(Settings, "model_config", {**Settings.model_config, "env_file": None})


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


TODAY = date(2026, 8, 7)


@pytest.fixture
def equity_profile() -> Profile:
    """The real scoring.yaml equity profile.

    Loaded from the shipped file rather than hand-built: the anchors ARE the
    thing under test in `test_scoring.py`, and a fixture that invented its own
    would test arithmetic while letting a broken config through.
    """
    return load_profiles()["equity"]


@pytest.fixture
def full_evidence() -> EvidenceStore:
    """A store with every dimension a v1 run can populate, and nothing else.

    Deliberately mid-range rather than flattering — a fixture where everything
    scores 100 cannot tell a working weighted sum from a broken one. Note
    `ownership_flows` is absent on purpose: it has weight in scoring.yaml and no
    producer, so it must renormalise out.
    """
    prov = Provenance(source="yfinance", as_of=TODAY)
    computed = Provenance.computed(TODAY)
    bars = [
        PriceBar(
            date=TODAY - timedelta(days=i),
            open=1300.0,
            high=1320.0,
            low=1290.0,
            close=1300.0,
            volume=5_000_000.0,
        )
        for i in range(9, -1, -1)
    ]
    return EvidenceStore(
        instrument=equity("RELIANCE.NS", sector="Energy", longName="Reliance Industries Limited"),
        run_date=TODAY,
        price=PriceBlock(bars=bars, prov=prov),
        fundamentals={
            "pe": Datum.of(24.0, prov),
            "pb": Datum.of(2.0, prov),
            "ev_ebitda": Datum.of(11.6, prov),
            "profit_margin": Datum.of(0.066, prov),
            "operating_margin": Datum.of(0.123, prov),
            "revenue_growth": Datum.of(0.297, prov),
            "earnings_growth": Datum.of(-0.224, prov),
            "debt_to_equity": Datum.of(36.653, prov),
        },
        technicals={
            "sma_200": Datum.of(1250.0, computed),
            "rsi_14": Datum.of(55.0, computed),
            "macd_hist": Datum.of(2.0, computed),
            "week52_position": Datum.of(60.0, computed),
            "volume_trend": Datum.of(1.1, computed),
        },
        consensus=ConsensusBlock(
            analyst_count=21,
            target_mean=Datum.of(1560.0, prov),
            recommendation_mean=Datum.of(2.0, prov),
        ),
        peers=[
            PeerRow(
                symbol="RELIANCE.NS",
                is_target=True,
                metrics={"pe": 24.0, "roe": None},
                percentiles={"pe": 25.0, "profit_margin": 75.0},
            ),
            PeerRow(symbol="ONGC.NS", metrics={"pe": 6.9, "roe": 0.14}),
        ],
        quarters=[
            QuarterFacts(period="Q4 FY26", revenue=240_000.0, margin_pct=7.1, eps=22.0),
            QuarterFacts(period="Q1 FY27", revenue=252_000.0, margin_pct=8.4, eps=24.5),
        ],
        news=[
            NewsItem(
                headline="Reliance refining margins hold up",
                url="https://example.com/a",
                published_at=datetime(2026, 8, 6, 9, 0, tzinfo=UTC),
                source="example",
            )
        ],
        news_summary=NewsSummary(
            score=0.3,
            themes=["refining margins"],
            summary="Coverage focused on refining margins.",
            prov=Provenance(source="llm:anthropic", as_of=date(2026, 8, 6)),
        ),
        coverage={
            dim: SectionStatus(state=Freshness.FRESH, as_of=TODAY)
            for dim in (
                "price",
                "fundamentals",
                "valuation",
                "technicals",
                "consensus",
                "peers",
                "results",
                "news",
            )
        },
    )
