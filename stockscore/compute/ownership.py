"""Ownership levels, and the change in them. Pure, like everything here.

**Read the naming before using these numbers.** The source is Yahoo's holding
split, not an Indian shareholding-pattern filing, and the two are not the same
thing. `heldPercentInsiders` is a US-shaped "directors and officers" figure; for
an Indian company with a promoter group it lands *near* promoter holding
(RELIANCE 51.8% against a ~50.3% promoter stake) and for one without a promoter
it means something else entirely (ICICIBANK 3.5%, which is not "the promoter
sold" — the bank has no promoter). So the keys here say `insider` and
`institutional`, which is what the provider actually measured. Calling the field
`promoter_holding` because it is usually close would be the exact quiet lie the
rest of this codebase is built to make impossible.

Two consequences, both deliberate:

* `ownership_flows` stays out of `scoring.SCORED`. Its 10 weight points were
  assigned for pledge and promoter-exit *deltas* from filings (see the overrides
  in scoring.yaml), and a holding level does not answer that question — nor does
  any single anchor pair, since a normal promoter stake is 50%+ for a family
  business and ~0% for a widely-held bank.
* Pledge data is absent entirely. Yahoo does not carry it, so
  `promoter_pledge_spike` remains inert and the report says so rather than
  implying the check ran and passed.

What this DOES give the reader is real, sourced ownership levels today, and a
genuine quarter-on-quarter change once the snapshot table has history.
"""

from datetime import date
from typing import Any

from stockscore.evidence import Datum, Provenance

#: our name -> the key in the provider's `info`. Percentages, stored as percent
#: (51.8) rather than the provider's fraction (0.518), so a delta between two
#: snapshots is already in percentage points and needs no unit conversion at the
#: one place it would be easy to forget.
HOLDING_KEYS: dict[str, str] = {
    "insider_pct": "heldPercentInsiders",
    "institutional_pct": "heldPercentInstitutions",
}


def extract(info: dict[str, Any], as_of: date, source: str = "yfinance") -> dict[str, Datum]:
    """Holding percentages out of a provider `info` dict.

    Same None discipline as `ratios.extract`: absent, null, or out-of-range
    arrives as MISSING rather than as a zero. Out-of-range matters here — a
    fraction outside 0..1 is the provider malfunctioning, and 0.0 or 340% would
    both sail through a naive float() into a percentage the report would print
    with a straight face.
    """
    out: dict[str, Datum] = {}
    prov = Provenance(source=source, as_of=as_of)
    for name, key in HOLDING_KEYS.items():
        raw = info.get(key)
        if raw is None:
            continue
        try:
            fraction = float(raw)
        except (TypeError, ValueError):
            continue
        if not 0.0 <= fraction <= 1.0:
            continue
        out[name] = Datum.of(round(fraction * 100, 3), prov)
    return out


def deltas(current: dict[str, Datum], previous: dict[str, float]) -> dict[str, float]:
    """Change in percentage points, for the metrics present in both snapshots.

    A metric missing from either side is absent from the result rather than
    zero: "we have no earlier reading" and "the holding did not move" are
    different facts, and only one of them is a finding.
    """
    return {
        name: round(datum.value - previous[name], 3)
        for name, datum in current.items()
        if name in previous
    }
