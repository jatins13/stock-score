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
from typing import Literal

from pydantic import BaseModel, Field, computed_field, field_validator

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
    """One quarter, read out of a results PDF by the cheap model (Step 4).

    This is the one place an LLM writes *numbers* into the store, and it is
    allowed only because it is transcription, not judgement: the model is
    copying a figure off a page it was given, and `guardrails.verify_numbers`
    checks every figure that reaches the prose against this record. Doubles as
    the extraction schema — `reason/results.py` asks the model for exactly this
    shape, so a malformed response fails at the pydantic boundary (doc 2 C7).
    """

    period: str  # "Q1 FY27"
    revenue: float | None = None
    margin_pct: float | None = None
    eps: float | None = None
    guidance: str | None = None


class ArticleSentiment(BaseModel):
    """One article, labelled. `url` ties the label back to a stored NewsItem so
    a sentiment score is never an unattributable vibe."""

    url: str
    sentiment: Literal["positive", "neutral", "negative"]
    theme: str


class NewsSummary(BaseModel):
    """Output of the cheap sentiment model over stored articles (Step 4).

    `score` is clamped to [-1, 1] on construction rather than trusted: JSON
    Schema numeric bounds are not enforced by structured outputs, so the range
    has to be a validator here or it is not a range at all.
    """

    score: float  # -1 (bearish) .. +1 (bullish)
    themes: list[str] = Field(default_factory=list)
    labels: list[ArticleSentiment] = Field(default_factory=list)
    summary: str = ""
    prov: Provenance

    @field_validator("score")
    @classmethod
    def _clamp(cls, value: float) -> float:
        return max(-1.0, min(1.0, value))


# --------------------------------------------------------------------------
# The reasoning plane's output — deliberately NOT part of EvidenceStore
# --------------------------------------------------------------------------


class Claim(BaseModel):
    """One sentence of model prose, plus the evidence keys it rests on.

    `cites` is what makes the fact-check mechanical instead of a regex fight
    (doc 2 C11). Verifying "every number in `text` appears somewhere in the
    store" flags every year and every percentage; verifying "every number in
    `text` matches a Datum under a key this claim cited" is the actual
    guarantee doc 1 promises — for any number on the page, which input it came
    from.
    """

    text: str
    cites: list[str] = Field(default_factory=list)


class Narrative(BaseModel):
    """The strong model's reading of evidence code already produced."""

    thesis: Claim
    bull: list[Claim] = Field(default_factory=list)
    bear: list[Claim] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    #: doc 2 C10 — the model may nudge the band by at most one, with a reason.
    #: Clamped here, not trusted: the rubric owns the score.
    adjustment: float = 0.0
    adjustment_reason: str = ""

    @field_validator("adjustment")
    @classmethod
    def _clamp(cls, value: float) -> float:
        return max(-1.0, min(1.0, value))


class Score(BaseModel):
    """A 1-10 band and every input that produced it (doc 2 C10).

    Auditable by construction: `subs` and `weights_used` are carried so the
    report can answer "why 7" without re-running anything, and `weights_used`
    is the *renormalised* set (doc 5 §04) so a missing dimension is visibly
    excluded rather than silently counted as zero.
    """

    band: int  # 1..10
    base: float  # 0..100, the weighted sum before banding
    subs: dict[str, float] = Field(default_factory=dict)
    weights_used: dict[str, float] = Field(default_factory=dict)
    confidence: float = 0.0
    adjustment: float = 0.0
    adjustment_reason: str | None = None
    overrides_applied: list[str] = Field(default_factory=list)


class Verdict(BaseModel):
    """What one run concluded — score, narrative, and the fact-check result.

    Lives outside `EvidenceStore` on purpose. The store holds facts; this holds
    a model's opinion about them, and keeping the two in separate objects is
    the data-plane / reasoning-plane split made structural rather than
    conventional (doc 1 §01). It is persisted in `analysis_run.verdict` as
    JSONB, which is exactly the typed slot doc 4 §05 reserved.
    """

    score: Score
    narrative: Narrative | None = None
    #: Numbers in the prose that did NOT trace to cited evidence. Non-empty
    #: means the report annotates rather than ships silently (doc 2 C11).
    flagged: list[str] = Field(default_factory=list)


class OwnershipBlock(BaseModel):
    """Who holds the stock, and how that moved.

    `holdings` is keyed by `compute.ownership.HOLDING_KEYS` — `insider_pct` and
    `institutional_pct`, named for what the provider measured rather than for
    the Indian concept they resemble. See that module's docstring: this is
    Yahoo's holding split, not a shareholding-pattern filing, and the difference
    is why `ownership_flows` carries weight in scoring.yaml but is still not in
    `scoring.SCORED`.

    `deltas` is empty until a second snapshot exists that is far enough back to
    mean something. Empty is the honest state, not zero — "no earlier reading"
    and "the holding did not move" are different facts.
    """

    holdings: dict[str, Datum] = Field(default_factory=dict)
    #: metric -> change in percentage points since `previous_as_of`
    deltas: dict[str, float] = Field(default_factory=dict)
    previous_as_of: date | None = None
    #: True when the source genuinely carries pledge data. Always False today;
    #: the flag exists so the report can distinguish "no pledge problem found"
    #: from "nobody looked", which is the whole point of the red-flag layer.
    pledge_checked: bool = False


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
    ownership: OwnershipBlock | None = None

    # LLM plane. Note what is and is not here: `quarters` is transcription and
    # `news_summary` is a labelled reading of stored articles, both traceable to
    # a source document. The narrative and the score are OPINIONS, and they live
    # in `Verdict` instead — the plane split, enforced by the type.
    quarters: list[QuarterFacts] = Field(default_factory=list)
    news: list[NewsItem] = Field(default_factory=list)
    news_summary: NewsSummary | None = None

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
