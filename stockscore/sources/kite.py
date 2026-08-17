"""Kite Connect adapter — the licensed, official Indian market feed.

doc 2 C6 isolates yfinance behind `sources/market.py` because it is unofficial
and breaks occasionally. Kite Connect is the flip side: official, from the
broker itself, and the same seam drops it in with zero changes to the analyzer,
compute, or report. That is seam S1 (doc 3 §06) doing its job.

What this adapter fills:

* `bars`     — daily OHLCV via `historical_data(interval="day")`. 5y is well
               within the API's per-call record limits.
* `info`     — longName + exchange/segment/instrument_type from the instrument
               master, plus currency. Sector/industry are NOT in the Kite
               master, so they stay absent and the report renders no-data.
* `consensus`— Kite Connect has no analyst targets; left empty so the run
               degrades to whatever the other sections provide (doc 2 C2).

Auth: a `KiteConnect` client is constructed from `kite_api_key` +
`kite_access_token` (settings / .env). The access token comes from the
OAuth login flow (`generate_session` with a request_token) — this adapter
assumes it is already present, exactly like yfinance assumes no auth at all.

Symbol convention: the rest of the codebase uses `RELIANCE.NS` (yfinance
style), but Kite uses `NSE:RELIANCE`. `split_symbol` translates. US symbols
(AAPL) fail cleanly: the exchange resolves to NASDAQ, the master lookup
records an error, and the run degrades instead of crashing.
"""

from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from stockscore.sources.base import MarketSnapshot
from stockscore.sources.market import normalise_bars

#: instrument_type for plain cash equities; everything else (F&O, indices) is
#: filtered out of the master lookup so a symbol resolves to the tradable share.
_INSTRUMENT_TYPE_EQUITY = "EQ"

#: Kite exchange name -> the currency of that exchange's cash equities.
_CURRENCY: dict[str, str] = {"NSE": "INR", "BSE": "INR"}


def split_symbol(symbol: str) -> tuple[str, str]:
    """`RELIANCE.NS` -> (`NSE`, `RELIANCE`); `RELIANCE.BO` -> (`BSE`, `RELIANCE`);
    bare `AAPL` -> (`NASDAQ`, `AAPL`).

    Kite's `tradingsymbol` has no exchange suffix, so the yfinance dot-suffix
    must be peeled off and mapped to the exchange name Kite's instrument
    master is keyed by.
    """
    if "." in symbol:
        base, _, suffix = symbol.rpartition(".")
        exchange = {"NS": "NSE", "BO": "BSE"}.get(suffix.upper(), suffix.upper())
        return exchange, base.upper()
    return "NASDAQ", symbol.upper()


def _period_to_days(period: str, default_days: int = 365 * 5) -> int:
    """`5y` -> 1826, `1mo` -> 31, `1d` -> 1. Unknown units fall back."""
    try:
        n, unit = int(period[:-1]), period[-1]
    except (TypeError, ValueError):
        return default_days
    return n * {"d": 1, "w": 7, "m": 30, "y": 365}.get(unit, 1)


class KiteMarketSource:
    """Implements `MarketSource` structurally — no `implements` clause needed.

    `client` may be injected (tests pass a fake); otherwise a live
    `kiteconnect.KiteConnect` is built from the given credentials.
    """

    name = "kite"

    def __init__(
        self,
        client: Any | None = None,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
    ) -> None:
        if client is None:
            from kiteconnect import KiteConnect

            if not api_key or not access_token:
                raise ValueError("KiteMarketSource needs api_key and access_token")
            client = KiteConnect(api_key=api_key)
            client.set_access_token(access_token)
        self._client = client
        self._instruments: dict[str, dict[str, dict[str, Any]]] = {}

    def fetch(self, symbol: str, *, period: str = "5y") -> MarketSnapshot:
        snap = MarketSnapshot(symbol=symbol)
        exchange, tradingsymbol = split_symbol(symbol)

        instrument = self._lookup(exchange, tradingsymbol, snap)
        if instrument is None:
            return snap

        snap.info = self._info(instrument)
        bars = self._history(instrument, period, snap)
        if bars is not None and not bars.empty:
            snap.bars = bars
            snap.as_of = bars.index[-1].date()
        return snap

    # -- pieces ------------------------------------------------------------

    def _instruments_for(self, exchange: str, snap: MarketSnapshot) -> dict[str, dict[str, Any]]:
        """The master for one exchange, cached. Never raises — a failure is a
        recorded degradation and an empty table (doc 2 C2)."""
        if exchange in self._instruments:
            return self._instruments[exchange]
        table: dict[str, dict[str, Any]] = {}
        try:
            rows = self._client.instruments(exchange)
        except Exception as exc:
            snap.errors.append(f"instruments: {type(exc).__name__}: {exc}")
        else:
            for row in rows:
                if row.get("instrument_type") != _INSTRUMENT_TYPE_EQUITY:
                    continue
                table[row["tradingsymbol"]] = row
        self._instruments[exchange] = table
        return table

    def _lookup(
        self, exchange: str, tradingsymbol: str, snap: MarketSnapshot
    ) -> dict[str, Any] | None:
        row = self._instruments_for(exchange, snap).get(tradingsymbol)
        if row is None:
            snap.errors.append(f"instruments: {tradingsymbol} not found on {exchange}")
        return row

    def _info(self, instrument: dict[str, Any]) -> dict[str, Any]:
        info: dict[str, Any] = {}
        if name := instrument.get("name"):
            info["longName"] = name
        for key in ("exchange", "segment", "instrument_type"):
            if value := instrument.get(key):
                info[key] = value
        if exchange := instrument.get("exchange"):
            currency = _CURRENCY.get(exchange)
            if currency:
                info["currency"] = currency
        return info

    def _history(
        self, instrument: dict[str, Any], period: str, snap: MarketSnapshot
    ) -> pd.DataFrame | None:
        to_date = datetime.now()
        from_date = to_date - timedelta(days=_period_to_days(period))
        try:
            candles = self._client.historical_data(
                instrument["instrument_token"],
                from_date,
                to_date,
                "day",
            )
        except Exception as exc:
            snap.errors.append(f"price: {type(exc).__name__}: {exc}")
            return None
        if not candles:
            snap.errors.append("price: kite returned no candles for this window")
            return None
        return normalise_bars(candles_to_frame(candles))


def candles_to_frame(candles: list[dict[str, Any]]) -> pd.DataFrame:
    """Kite's candle dicts (`date`/`open`/`high`/`low`/`close`/`volume`) ->
    the exact frame shape `sources.market.normalise_bars` produces, so `compute/`
    cannot tell the feeds apart. Kite dates come in tz-aware; normalise_bars
    drops the tz so `as_of` is a plain exchange calendar date.
    """
    return pd.DataFrame(
        {
            "Open": [c["open"] for c in candles],
            "High": [c["high"] for c in candles],
            "Low": [c["low"] for c in candles],
            "Close": [c["close"] for c in candles],
            "Volume": [c["volume"] for c in candles],
        },
        index=pd.DatetimeIndex([c["date"] for c in candles], name="Date"),
    )
