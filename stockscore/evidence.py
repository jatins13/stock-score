"""The EvidenceStore — THE seam (doc 2 C4, doc 3 S2).

Every module writes into this object; the scorer and the report only read from
it. Get this right and everything else is swappable around it.

Two hard rules encoded here as types, not as discipline:

1.  **Mandatory provenance** (doc 1 §07). Every number is a `Datum`, and a
    `Datum` cannot exist without a `Provenance`. There is no way to put a bare
    float into this store, so "where did this come from?" is always answerable.

2.  **Coverage is a status, not a boolean** (doc 5 §06 supersedes doc 2's
    `coverage: dict[str, bool]`). A section is never empty — it is fresh,
    stale-but-shown-with-an-age-badge, or an explicit no-data. That means the
    status has to carry `as_of`, or the report cannot render the badge.

Python note (vs Java): these are pydantic models, so they are your DTOs *and*
your validators *and* your JSON codec. No Jackson annotations, no builders, no
getters. `model_validate_json(...)` is `objectMapper.readValue(...)` with the
validation you'd have written by hand.
"""

from datetime import UTC, date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field

from stockscore.instrument import Instrument

# --------------------------------------------------------------------------
# Provenance — the thing that makes a number eligible for the report
# --------------------------------------------------------------------------


class Provenance(BaseModel):
    """{source, url, as_of, fetched_at} — doc 1 §07. No provenance, no ship."""

    source: str  # "yfinance", "computed", "NSE_BHAVCOPY", ...
    as_of: date  # when the DATA is from (not when we fetched it)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    url: str | None = None

    @classmethod
    def computed(cls, as_of: date) -> "Provenance":
        """For derived numbers. RSI is a formula, so its source is the code."""
        return cls(source="computed", as_of=as_of)


class Datum(BaseModel):
    """A number that knows where it came from. The atom of the whole system."""

    value: float
    prov: Provenance

    @classmethod
    def of(cls, value: float, prov: Provenance) -> "Datum":
        return cls(value=value, prov=prov)


# --------------------------------------------------------------------------
# Coverage — doc 5 §02: three states, never a blank section
# --------------------------------------------------------------------------


class Freshness(StrEnum):
    FRESH = "fresh"  # newer than threshold; full weight
    STALE = "stale"  # past threshold; shown with age badge, decayed weight
    MISSING = "missing"  # genuinely nothing on record; excluded from the sum


class SectionStatus(BaseModel):
    """What the report needs to render one section header honestly."""

    state: Freshness
    as_of: date | None = None  # None only when state is MISSING
    note: str | None = None  # e.g. "no analyst coverage found"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def age_days(self) -> int | None:
        if self.as_of is None:
            return None
        return (datetime.now(UTC).date() - self.as_of).days

    @classmethod
    def missing(cls, note: str | None = None) -> "SectionStatus":
        return cls(state=Freshness.MISSING, note=note)


# --------------------------------------------------------------------------
# The blocks
# --------------------------------------------------------------------------


class PriceBar(BaseModel):
    """One adjusted daily OHLCV bar. Provenance lives on the block, not here —
    a 1250-bar series shares one source and one as_of."""

    date: date
    open: float
    high: float
    low: float
    close: float
    volume: float


class PriceBlock(BaseModel):
    bars: list[PriceBar] = Field(default_factory=list)
    prov: Provenance

    @property
    def latest(self) -> PriceBar | None:
        return self.bars[-1] if self.bars else None

    @property
    def closes(self) -> list[float]:
        return [b.close for b in self.bars]


class PeerRow(BaseModel):
    """One row of the like-for-like table (doc 1 §03 agent 07)."""

    symbol: str
    name: str | None = None
    metrics: dict[str, float | None] = Field(default_factory=dict)
    percentiles: dict[str, float] = Field(default_factory=dict)
    is_target: bool = False


class ConsensusBlock(BaseModel):
    """Numbers only, never a broker's prose (doc 1 §07 copyright discipline)."""

    analyst_count: int | None = None
    target_mean: Datum | None = None
    target_median: Datum | None = None
    recommendation_mean: Datum | None = None  # 1=strong buy .. 5=sell (Yahoo scale)


class QuarterFacts(BaseModel):
    """Filled by the LLM results-reader in build-plan Step 4. Reserved now so
    the seam's shape does not change when that lands."""

    period: str  # "Q1 FY27"
    revenue: float | None = None
    margin_pct: float | None = None
    eps: float | None = None
    guidance: str | None = None


class NewsItem(BaseModel):
    """One stored article. Written by the Step 3 cron, read by the sentiment
    agent and the report.

    Headline + description only, which is what the NewsData free tier gives and
    all sentiment needs (doc 2 §05). Storing no article body is also the
    copyright-clean choice (doc 1 §07): we keep a pointer and a snippet, never a
    republished article.
    """

    headline: str
    url: str
    published_at: datetime
    source: str
    description: str | None = None
    is_official: bool = False


# --------------------------------------------------------------------------
# The store
# --------------------------------------------------------------------------

#: The dimension names used as keys in `coverage` and in scoring.yaml's
#: `weights` / `freshness_days`. Keeping one list means a typo in a section
#: name fails a test instead of silently rendering nothing.
DIMENSIONS: tuple[str, ...] = (
    "price",
    "technicals",
    "fundamentals",
    "valuation",
    "consensus",
    "peers",
    "results",
    "news",
    "ownership_flows",
)


class EvidenceStore(BaseModel):
    """One run's worth of facts. Fetch writes it, compute enriches it, the
    report reads it. Nothing in here is a model's opinion."""

    instrument: Instrument
    run_date: date

    price: PriceBlock | None = None
    technicals: dict[str, Datum] = Field(default_factory=dict)
    fundamentals: dict[str, Datum] = Field(default_factory=dict)
    consensus: ConsensusBlock | None = None
    peers: list[PeerRow] = Field(default_factory=list)

    # LLM plane — reserved, empty until Step 4
    quarters: list[QuarterFacts] = Field(default_factory=list)
    news: list[NewsItem] = Field(default_factory=list)

    #: doc 5 §06 — Status, not bool. Every DIMENSION gets an entry, always.
    coverage: dict[str, SectionStatus] = Field(default_factory=dict)

    #: Non-fatal degradations, e.g. "consensus: yfinance returned no targets".
    #: A failed dimension degrades the run; it never crashes it (doc 2 C2).
    degraded: list[str] = Field(default_factory=list)

    def status(self, dimension: str) -> SectionStatus:
        """Never raises: an unset dimension is MISSING, which is a real state."""
        return self.coverage.get(dimension, SectionStatus.missing())

    def to_jsonb(self) -> str:
        """Snapshot for `analysis_run.evidence` (doc 3 §04).

        The 5-year bar series is excluded: it already lives normalised in
        `prices_eod` keyed by (ticker, date), so keeping it here too would
        double ~100 KB per run for no replay benefit.
        """
        return self.model_dump_json(exclude={"price": {"bars"}})
