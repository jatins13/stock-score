"""The instrument model — doc 4 §01, §06.

The whole multi-asset "down-payment": an `asset_class` discriminator and an
`underlying_id` self-reference. Nothing in week 1 uses either, and that is
precisely the point — they are cheap now and a migration later.

Python note (vs Java): `StrEnum` members ARE strings, so
`AssetClass.EQUITY == "EQUITY"` is True and it serialises to JSON with no
converter. No `valueOf`, no `name()`.
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

#: yfinance ticker suffix -> full exchange name, for report filenames.
_EXCHANGE_SUFFIXES = {"NS": "NSE", "BO": "BSE"}


def report_stem(symbol: str) -> str:
    """Filename-safe stem: `RELIANCE.NS` -> `RELIANCE_NSE`, `AAPL` -> `AAPL`.

    yfinance suffixes are abbreviated (`.NS`, `.BO`); filenames spell the
    exchange out. Symbols without a suffix (US tickers, indices) pass through
    uppercased, and an unrecognised suffix stays as-is.
    """
    base, sep, suffix = symbol.rpartition(".")
    if not sep:
        return symbol.upper()
    return f"{base.upper()}_{_EXCHANGE_SUFFIXES.get(suffix.upper(), suffix.upper())}"


class AssetClass(StrEnum):
    EQUITY = "EQUITY"
    COMMODITY = "COMMODITY"
    FUTURE = "FUTURE"
    OPTION = "OPTION"


class Instrument(BaseModel):
    """One row in one table, whatever the asset (doc 4 §01)."""

    id: int | None = None
    symbol: str  # RELIANCE.NS, AAPL, GOLD, NIFTY24DEC24000CE
    asset_class: AssetClass = AssetClass.EQUITY
    market: str = "NSE"  # NSE | BSE | NASDAQ | MCX ...
    currency: str = "INR"
    underlying_id: int | None = None  # NULL for cash instruments
    meta: dict[str, Any] = Field(default_factory=dict)

    # meta examples:
    #   EQUITY -> {"sector": "Energy", "isin": "INE002A01018"}
    #   OPTION -> {"strike": 24000, "expiry": "2026-12-26", "opt_type": "CE"}

    @property
    def sector(self) -> str | None:
        return self.meta.get("sector")

    def __str__(self) -> str:
        return f"{self.symbol} ({self.asset_class}/{self.market})"


def equity(symbol: str, *, market: str = "NSE", **meta: Any) -> Instrument:
    """Convenience constructor for the only class week 1 supports."""
    return Instrument(symbol=symbol, asset_class=AssetClass.EQUITY, market=market, meta=meta)
