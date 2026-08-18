"""The MarketSource contract — seam S1.

Python note (vs Java): `Protocol` is a *structural* interface. A class does not
declare `implements MarketSource`; it just has the right methods and it type-
checks. This is duck typing with a compile-time (well, ruff/mypy-time) contract
— which is why doc 6 says "duck typing over interfaces" is the Python instinct
to grow.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable

import pandas as pd


@dataclass(slots=True)
class MarketSnapshot:
    """Raw, unopinionated payload from one provider.

    Deliberately NOT an EvidenceStore: this is the adapter's output shape, and
    keeping it separate is what lets a second provider exist without either one
    knowing about the evidence schema.
    """

    symbol: str
    as_of: date | None = None
    bars: pd.DataFrame | None = None  # Open/High/Low/Close/Volume, DatetimeIndex
    info: dict[str, Any] = field(default_factory=dict)
    consensus: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)  # degradations, never exceptions


@runtime_checkable
class MarketSource(Protocol):
    name: str

    def fetch(self, symbol: str, *, period: str = "5y") -> MarketSnapshot:
        """Fetch everything this provider can give for one symbol.

        Contract: NEVER raise for a partial failure. Record the problem in
        `errors` and leave the corresponding field unset — one dead dimension
        degrades the run, it does not crash it (doc 2 C2).
        """
        ...
