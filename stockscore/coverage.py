"""Freshness classification — doc 5 §02.

`now - as_of` against a per-section threshold from the config. That is the
whole mechanism. It is small enough to feel trivial and it is the reason the
report can never lie about how old a number is.

Trading-calendar subtlety worth knowing: a Friday close read on Sunday is 2
days old but perfectly fresh. That is why `price` gets a 5-day threshold in
scoring.yaml rather than 1 — we tune the threshold instead of teaching this
module about market holidays.
"""

from datetime import UTC, date, datetime

from stockscore.config import Profile
from stockscore.evidence import DIMENSIONS, EvidenceStore, Freshness, SectionStatus


def _today() -> date:
    return datetime.now(UTC).date()


def classify(
    as_of: date | None,
    dimension: str,
    profile: Profile,
    *,
    note: str | None = None,
    today: date | None = None,
) -> SectionStatus:
    """One as_of -> one of the three honest states."""
    if as_of is None:
        return SectionStatus(state=Freshness.MISSING, note=note)

    age = ((today or _today()) - as_of).days
    state = Freshness.FRESH if age <= profile.max_age(dimension) else Freshness.STALE
    return SectionStatus(state=state, as_of=as_of, note=note)


def fill_coverage(ev: EvidenceStore, profile: Profile, *, today: date | None = None) -> None:
    """Ensure EVERY dimension has a status. Mutates `ev.coverage` in place.

    Dimensions the fetchers already classified are left alone; everything else
    becomes an explicit MISSING. After this call the report can iterate
    `DIMENSIONS` and always render something — which is doc 5 §02's whole rule.
    """
    for dim in DIMENSIONS:
        if dim in ev.coverage:
            continue
        ev.coverage[dim] = SectionStatus.missing(note=_not_yet_built(dim))

    # Derived dimensions inherit the age of what they are derived from: a
    # technical indicator is exactly as stale as the last bar it was computed
    # over, never fresher.
    if ev.price is not None and ev.technicals:
        ev.coverage["technicals"] = classify(
            ev.price.prov.as_of, "technicals", profile, today=today
        )


_PLANNED = {
    "results": "no readable results PDFs — drop them in data/filings/",
    "news": "no stored articles — run stockscore.jobs.ingest_news",
    "ownership_flows": "the market source returned no holding percentages",
    "valuation": "needs fundamentals; scored from absolute bands in scoring.yaml",
}


def _not_yet_built(dimension: str) -> str:
    return _PLANNED.get(dimension, "no data available from the configured sources")


def confidence(ev: EvidenceStore, profile: Profile) -> float:
    """Coverage-weighted confidence in 0..1 (doc 2 C10, doc 5 §04).

    Not a score — a statement about how much of the rubric we could actually
    populate. Reported alongside any number so "insufficient data" stays a
    possible answer instead of a manufactured clean 7.
    """
    num = den = 0.0
    for dim, weight in profile.weights.items():
        den += weight
        match ev.status(dim).state:
            case Freshness.FRESH:
                num += weight
            case Freshness.STALE:
                num += weight * profile.staleness_decay
            case Freshness.MISSING:
                pass
    return round(num / den, 3) if den else 0.0
