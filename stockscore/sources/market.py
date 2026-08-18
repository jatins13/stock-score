"""yfinance adapter — the deterministic workhorse (doc 2 C6).

One import collapses four "sources": adjusted OHLCV, financial statements,
analyst recommendations/targets, and sector/industry. It is unofficial and
breaks occasionally, which is exactly why it is isolated in this one file — a
break is a one-file fix.

Every fetch is individually wrapped. `fetch()` returning a snapshot with three
errors and one populated field is a SUCCESS: the run degrades to the dimensions
it actually got.
"""

from datetime import date
from typing import Any

import pandas as pd
import yfinance as yf

from stockscore.sources.base import MarketSnapshot

#: Keys pulled from `Ticker.info`. Many are absent or None for Indian tickers
#: (verified: RELIANCE.NS returns None for returnOnEquity and currentRatio) —
#: absent must stay absent and never become 0.0.
INFO_KEYS: tuple[str, ...] = (
    "longName",
    "sector",
    "industry",
    "currency",
    "marketCap",
    "trailingPE",
    "forwardPE",
    "priceToBook",
    "enterpriseToEbitda",
    "returnOnEquity",
    "debtToEquity",
    "profitMargins",
    "operatingMargins",
    "revenueGrowth",
    "earningsGrowth",
    "currentRatio",
    "dividendYield",
    "fiftyTwoWeekHigh",
    "fiftyTwoWeekLow",
    # ownership. This list is a WHITELIST — a key absent from it never reaches
    # the analyzer no matter what the provider returned, which is why adding a
    # producer downstream is only ever half the change.
    "heldPercentInsiders",
    "heldPercentInstitutions",
)


class YFinanceMarketSource:
    """Implements `MarketSource` structurally — no `implements` clause needed."""

    name = "yfinance"

    def fetch(self, symbol: str, *, period: str = "5y") -> MarketSnapshot:
        snap = MarketSnapshot(symbol=symbol)
        ticker = yf.Ticker(symbol)

        bars = self._history(ticker, period, snap)
        if bars is not None and not bars.empty:
            snap.bars = bars
            snap.as_of = bars.index[-1].date()

        snap.info = self._info(ticker, snap)
        snap.consensus = self._consensus(ticker, snap)
        return snap

    # -- individually degradable pieces ------------------------------------

    def _history(self, ticker: yf.Ticker, period: str, snap: MarketSnapshot) -> pd.DataFrame | None:
        try:
            # auto_adjust=True gives split/bonus-adjusted closes, which is what
            # every indicator and the 5yr chart must be computed over.
            hist = ticker.history(period=period, auto_adjust=True)
        except Exception as exc:
            snap.errors.append(f"price: {type(exc).__name__}: {exc}")
            return None
        if hist is None or hist.empty:
            snap.errors.append("price: yfinance returned an empty frame")
            return None
        return normalise_bars(hist)

    def _info(self, ticker: yf.Ticker, snap: MarketSnapshot) -> dict[str, Any]:
        try:
            raw = ticker.info or {}
        except Exception as exc:
            snap.errors.append(f"fundamentals: {type(exc).__name__}: {exc}")
            return {}
        # Drop None rather than carry it: a missing ratio must be MISSING
        # coverage, not a zero that quietly drags a sub-score down.
        return {k: raw[k] for k in INFO_KEYS if raw.get(k) is not None}

    def _consensus(self, ticker: yf.Ticker, snap: MarketSnapshot) -> dict[str, Any]:
        """India coverage via Yahoo is patchy — degrade gracefully (doc 2 C6)."""
        out: dict[str, Any] = {}
        try:
            raw = ticker.info or {}
        except Exception as exc:
            snap.errors.append(f"consensus: {type(exc).__name__}: {exc}")
            return out

        mapping = {
            "analyst_count": "numberOfAnalystOpinions",
            "target_mean": "targetMeanPrice",
            "target_median": "targetMedianPrice",
            "recommendation_mean": "recommendationMean",
        }
        for our_key, yf_key in mapping.items():
            if raw.get(yf_key) is not None:
                out[our_key] = raw[yf_key]
        if not out:
            snap.errors.append("consensus: no analyst coverage returned for this symbol")
        return out


def normalise_bars(hist: pd.DataFrame) -> pd.DataFrame:
    """Make the frame safe to compute over, whatever yfinance hands back.

    Verified against pandas 3.0.5 / yfinance 1.5.2: `history()` returns columns
    ['Open','High','Low','Close','Volume','Dividends','Stock Splits'] on a
    tz-aware DatetimeIndex (datetime64[s, Asia/Kolkata] for .NS symbols). The
    timezone is dropped here so that `index[-1].date()` and every downstream
    `as_of` comparison is a plain calendar date in the exchange's own day —
    never a UTC conversion that silently shifts an Indian close to the previous
    day.
    """
    df = hist.loc[:, ["Open", "High", "Low", "Close", "Volume"]].copy()
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    return df.dropna(subset=["Close"]).sort_index()


def bars_to_frame(bars: list[Any]) -> pd.DataFrame:
    """PriceBar list (from Postgres) -> the same frame shape as yfinance gives.

    This is what makes the cache transparent: `compute/` cannot tell whether the
    bars came from the network or from `prices_eod`.
    """
    df = pd.DataFrame(
        {
            "Open": [b.open for b in bars],
            "High": [b.high for b in bars],
            "Low": [b.low for b in bars],
            "Close": [b.close for b in bars],
            "Volume": [b.volume for b in bars],
        },
        index=pd.DatetimeIndex([pd.Timestamp(b.date) for b in bars], name="Date"),
    )
    return df.sort_index()


def frame_to_bars(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Frame -> plain dicts ready for `PriceBar(**row)`."""
    out: list[dict[str, Any]] = []
    for ts, row in df.iterrows():
        day: date = ts.date() if hasattr(ts, "date") else pd.Timestamp(ts).date()
        out.append(
            {
                "date": day,
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": float(row["Volume"]),
            }
        )
    return out
