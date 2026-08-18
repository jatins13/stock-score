"""Spec for `sources/kite.py` — the Kite Connect adapter.

These tests run offline against a fake client, so they pin the CONTRACT of the
adapter, not the behaviour of Kite's API. If Kite changes something, you touch
one test fixture, not every downstream assertion.

The thing worth testing is what the rest of the pipeline relies on:

* `fetch` returns a `MarketSnapshot` whose `bars` are in the exact shape
  `normalise_bars` produces — so `compute/` cannot tell yfinance from Kite.
* `as_of` is the last bar's calendar date.
* Every partial failure lands in `errors` and never raises (doc 2 C2).
"""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from stockscore.sources.base import MarketSnapshot
from stockscore.sources.kite import (
    KiteMarketSource,
    candles_to_frame,
    split_symbol,
)

# --------------------------------------------------------------------------
# symbol translation — yfinance dot-suffix -> Kite (exchange, tradingsymbol)
# --------------------------------------------------------------------------


def test_split_symbol_maps_ns_and_bo_and_bare():
    assert split_symbol("RELIANCE.NS") == ("NSE", "RELIANCE")
    assert split_symbol("reliance.ns") == ("NSE", "RELIANCE")  # case-insensitive
    assert split_symbol("RELIANCE.BO") == ("BSE", "RELIANCE")
    assert split_symbol("INFY") == ("NASDAQ", "INFY")  # bare defaults to NASDAQ


# --------------------------------------------------------------------------
# candles_to_frame — Kite dicts -> the exact yfinance frame shape
# --------------------------------------------------------------------------


def test_candles_to_frame_produces_ohlcv_with_datetime_index():
    base = datetime(2024, 1, 1)
    candles = [
        {
            "date": base + timedelta(days=i),
            "open": 10.0,
            "high": 11.0,
            "low": 9.0,
            "close": 10.5,
            "volume": 1000,
        }
        for i in range(3)
    ]
    df = candles_to_frame(candles)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "Date"
    assert df.iloc[0]["Close"] == pytest.approx(10.5)


# --------------------------------------------------------------------------
# a fake KiteConnect client
# --------------------------------------------------------------------------


class FakeKiteClient:
    """Duck-typed stand-in for `kiteconnect.KiteConnect`. Anything the adapter
    calls must exist here, or the test fails — that is how the contract stays
    honest."""

    def __init__(self, instruments=None, candles=None, fail=None):
        self.instruments_data = instruments or []
        self.candles = candles
        self.fail = fail or {}
        self.instruments_calls = 0

    def instruments(self, exchange):
        self.instruments_calls += 1
        if "instruments" in self.fail:
            raise self.fail["instruments"]
        return self.instruments_data

    def historical_data(self, instrument_token, from_date, to_date, interval, **kwargs):
        if "historical_data" in self.fail:
            raise self.fail["historical_data"]
        return self.candles


def _reliance_instrument():
    return {
        "instrument_token": 738561,
        "tradingsymbol": "RELIANCE",
        "exchange": "NSE",
        "segment": "NSE",
        "instrument_type": "EQ",
        "name": "Reliance Industries Ltd",
    }


def _make_candles(n=5):
    base = datetime(2024, 1, 1)
    return [
        {
            "date": base + timedelta(days=i),
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "volume": 10_000,
        }
        for i in range(n)
    ]


def _source(client, **kw) -> KiteMarketSource:
    return KiteMarketSource(client=client, api_key="k", access_token="t")


# --------------------------------------------------------------------------
# fetch — the contract
# --------------------------------------------------------------------------


def test_fetch_returns_a_market_snapshot():
    client = FakeKiteClient(instruments=[_reliance_instrument()], candles=_make_candles())
    snap = _source(client).fetch("RELIANCE.NS")
    assert isinstance(snap, MarketSnapshot)
    assert snap.symbol == "RELIANCE.NS"
    assert not snap.errors


def test_fetch_populates_bars_in_normalised_shape():
    client = FakeKiteClient(instruments=[_reliance_instrument()], candles=_make_candles())
    snap = _source(client).fetch("RELIANCE.NS", period="5y")
    assert snap.bars is not None
    assert list(snap.bars.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert isinstance(snap.bars.index, pd.DatetimeIndex)
    assert snap.bars.index.tz is None  # normalise_bars drops the tz


def test_as_of_is_the_last_bars_date():
    client = FakeKiteClient(instruments=[_reliance_instrument()], candles=_make_candles(5))
    snap = _source(client).fetch("RELIANCE.NS")
    assert snap.as_of == snap.bars.index[-1].date()
    assert snap.as_of == pd.Timestamp(snap.bars.index[-1]).date()


def test_fetch_fills_info_from_instrument_master():
    client = FakeKiteClient(instruments=[_reliance_instrument()], candles=_make_candles())
    snap = _source(client).fetch("RELIANCE.NS")
    assert snap.info["longName"] == "Reliance Industries Ltd"
    assert snap.info["exchange"] == "NSE"
    assert snap.info["currency"] == "INR"


def test_fetch_passes_period_into_the_history_window():
    client = FakeKiteClient(instruments=[_reliance_instrument()], candles=_make_candles())
    calls: dict = {}

    def record_history(token, from_date, to_date, interval, **kw):
        calls["from"], calls["to"] = from_date, to_date
        return client.candles

    client.historical_data = record_history
    _source(client).fetch("RELIANCE.NS", period="5y")
    assert calls["from"] <= calls["to"]
    assert (calls["to"] - calls["from"]).days >= 365 * 5 - 2


# --------------------------------------------------------------------------
# graceful degradation — errors never become exceptions (doc 2 C2)
# --------------------------------------------------------------------------


def test_symbol_not_in_master_degrades_not_crashes():
    client = FakeKiteClient(instruments=[], candles=_make_candles())
    snap = _source(client).fetch("RELIANCE.NS")
    assert snap.bars is None
    assert any("not found" in e for e in snap.errors)


def test_instruments_failure_degrades():
    client = FakeKiteClient(
        instruments=[_reliance_instrument()],
        fail={"instruments": RuntimeError("network down")},
    )
    snap = _source(client).fetch("RELIANCE.NS")
    assert snap.bars is None
    assert any("instruments" in e for e in snap.errors)


def test_historical_data_failure_degrades():
    client = FakeKiteClient(
        instruments=[_reliance_instrument()],
        fail={"historical_data": RuntimeError("rate limited")},
    )
    snap = _source(client).fetch("RELIANCE.NS")
    assert snap.bars is None
    assert any("price" in e for e in snap.errors)


def test_empty_candles_degrades():
    client = FakeKiteClient(instruments=[_reliance_instrument()], candles=[])
    snap = _source(client).fetch("RELIANCE.NS")
    assert snap.bars is None
    assert any("no candles" in e for e in snap.errors)


def test_missing_credentials_raise_on_construction():
    # no client injected AND no api key/token -> fail loudly, not silently
    with pytest.raises(ValueError):
        KiteMarketSource(api_key=None, access_token=None)


def test_client_is_cached_between_fetches():
    client = FakeKiteClient(instruments=[_reliance_instrument()], candles=_make_candles())
    src = _source(client)
    src.fetch("RELIANCE.NS")
    src.fetch("RELIANCE.NS")
    assert client.instruments_calls == 1
