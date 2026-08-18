"""The numeric fact-check — the one guardrail kept (doc 2 C11).

Everything else from the product-scale design was cut for a personal tool.
This stayed, because it is the single check that stops you half-trusting a
confident, wrong figure in your own report.

**How it differs from doc 2's sketch, and why.** The sketch verifies that every
number in the prose appears *somewhere* in the store. Run that over real
narrative and it flags the year, the quarter count, "three of four peers", and
every rounded percentage — you then loosen the tolerance until the guardrail is
decorative. So the check here is per-claim and citation-scoped: a number must
match a `Datum` under a key **that claim cited**. `Claim.cites` makes that
possible, and it upgrades the guarantee from "this number exists" to "this number
came from this input" — which is the promise doc 1 §07 actually makes.

A number that matches nothing anywhere in the store is flagged outright. A number
that matches a real value but under a key the claim did not cite is *also*
reported, separately: it is not a fabrication, but it is an unattributable figure,
and the distinction is worth keeping.

**Two deliberate exemptions**, because a guardrail with false positives gets
switched off:

* **Years** (1900-2100). "Since 2019" is prose, not a claim about a datum.
* **Bare integers up to 12.** Counts, quarters, band numbers, "three of four
  peers". Every figure this system actually computes either carries a decimal or
  exceeds 12 — valuation multiples, percentages, prices, market caps. The cost of
  the exemption is that a wrong bare "pe of 9" would slip through; the benefit is
  a guardrail whose output is short enough to read. Stated here rather than
  discovered later.
"""

import re

from stockscore.evidence import Claim, EvidenceStore, Narrative

#: Matches 1,234.56 / -3.2 / 42. Deliberately does not match percent signs or
#: currency symbols — those are prose around the number, not part of it.
#:
#: The two boundary guards are load-bearing, and both were added after watching
#: a real narrative get flagged. The model is *told* to cite evidence keys by
#: name, so it writes them into its prose — "sitting below the sma_200" and "a
#: week52_position of 17.5". Without the guards this regex scrapes `200` and
#: `52` out of those identifiers and reports two fabrications in a claim whose
#: every actual figure traced correctly. Prohibiting a `\w` or `.` immediately
#: before, and a `_` immediately after, excludes digits that are part of a name
#: while still matching "23.8x", "1,316.0 sitting" and "(-0.224)".
NUMBER_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?!_)")

#: Relative tolerance. A model writing "23.8x" for a stored 23.806 is rounding,
#: not hallucinating; 1% absorbs that without absorbing a genuinely wrong figure.
TOLERANCE = 0.01


def numbers_in(text: str, *, key_names: tuple[str, ...] = ()) -> list[float]:
    """Every number in `text`, exemptions already applied.

    `key_names`: the evidence keys a claim cites. A bare integer that is a
    digit-run inside one of them — "200" in `sma_200` — is the key's name, not
    a figure, and is exempt. That is how "beneath its 200-day moving average"
    stays unflagged while the actual sma_200 value it quotes is still checked.
    """
    names = {digits for key in key_names for digits in re.findall(r"\d+", key)}
    found: list[float] = []
    for raw in NUMBER_RE.findall(text):
        try:
            value = float(raw.replace(",", ""))
        except ValueError:  # pragma: no cover - regex cannot produce this
            continue
        if _exempt(raw, value):
            continue
        if "." not in raw and raw.lstrip("-") in names:
            continue
        found.append(value)
    return found


def _exempt(raw: str, value: float) -> bool:
    """Years and small bare integers are prose, not claims about data."""
    integral = "." not in raw
    if integral and 1900 <= value <= 2100:
        return True
    return integral and abs(value) <= 12


def collect_values(ev: EvidenceStore) -> dict[str, float]:
    """Every number the store holds, keyed the way the narrative is told to cite.

    This must stay in step with `reason/synthesis.evidence_brief` — the brief is
    the list of keys the model may cite, and this is the list of keys the check
    will honour. They are two views of one contract, and a key in one but not the
    other is a false positive waiting to happen.
    """
    values: dict[str, float] = {}

    if ev.price is not None and (latest := ev.price.latest) is not None:
        values["last_close"] = latest.close
        values["day_high"] = latest.high
        values["day_low"] = latest.low
        values["volume"] = latest.volume
        values["bars_available"] = float(len(ev.price.bars))

    for key, datum in ev.fundamentals.items():
        values[key] = datum.value
    for key, datum in ev.technicals.items():
        values[key] = datum.value

    if ev.consensus is not None:
        if ev.consensus.analyst_count is not None:
            values["analyst_count"] = float(ev.consensus.analyst_count)
        for key in ("target_mean", "target_median", "recommendation_mean"):
            datum = getattr(ev.consensus, key)
            if datum is not None:
                values[key] = datum.value

    for row in ev.peers:
        for metric, pct in row.percentiles.items():
            values[f"percentile_{metric}"] = pct
        # peer metric values are legitimate figures to quote; key them by symbol
        # so "ONGC trades at 6.9" cites `ONGC.NS.pe` rather than bare `pe`
        for metric, value in row.metrics.items():
            if value is not None:
                values[f"{row.symbol}.{metric}"] = value

    for quarter in ev.quarters:
        for field in ("revenue", "margin_pct", "eps"):
            value = getattr(quarter, field)
            if value is not None:
                values[f"{quarter.period}.{field}"] = value

    if ev.news_summary is not None:
        values["news_score"] = ev.news_summary.score

    return values


def matches(number: float, value: float, *, tol: float = TOLERANCE) -> bool:
    """Within relative tolerance — `max(1, |value|)` so a 0.066 margin is not
    compared on an absolute scale that makes every small ratio match."""
    return abs(number - value) <= tol * max(1.0, abs(value))


def verify_claim(
    claim: Claim, values: dict[str, float], *, tol: float = TOLERANCE
) -> tuple[list[str], list[str]]:
    """Check one claim. Returns (flagged, uncited).

    * `flagged` — the number matches nothing in the store. A fabrication.
    * `uncited` — it matches a real value, but not under any key this claim
      cited. Not a lie; not attributable either.
    """
    cited = [values[key] for key in claim.cites if key in values]
    flagged: list[str] = []
    uncited: list[str] = []

    for number in numbers_in(claim.text, key_names=tuple(claim.cites)):
        if any(matches(number, value, tol=tol) for value in cited):
            continue
        if any(matches(number, value, tol=tol) for value in values.values()):
            uncited.append(f"{number:g} in {claim.text!r} matches no cited key")
        else:
            flagged.append(f"{number:g} in {claim.text!r} traces to no evidence")

    return flagged, uncited


def verify_narrative(
    narrative: Narrative, ev: EvidenceStore, *, tol: float = TOLERANCE
) -> tuple[list[str], list[str]]:
    """Check every claim in a narrative. Returns (flagged, uncited).

    Non-empty `flagged` means the report annotates rather than shipping silently
    — doc 2 C11's "don't ship silently" is a rendering decision, so it lives in
    `report.py`, and this function's only job is to say what it found.
    """
    values = collect_values(ev)
    flagged: list[str] = []
    uncited: list[str] = []

    for claim in [narrative.thesis, *narrative.bull, *narrative.bear]:
        claim_flagged, claim_uncited = verify_claim(claim, values, tol=tol)
        flagged.extend(claim_flagged)
        uncited.extend(claim_uncited)

    # risks are plain strings with no cites, so they get the weaker check: a
    # number there still has to exist somewhere in the store
    for risk in narrative.risks:
        for number in numbers_in(risk):
            if not any(matches(number, value, tol=tol) for value in values.values()):
                flagged.append(f"{number:g} in risk {risk!r} traces to no evidence")

    return flagged, uncited


def unknown_citations(narrative: Narrative, ev: EvidenceStore) -> list[str]:
    """Keys the narrative cited that do not exist. A cite to a made-up key is a
    quieter failure than a made-up number and worth reporting separately."""
    values = collect_values(ev)
    return sorted(
        {
            key
            for claim in [narrative.thesis, *narrative.bull, *narrative.bear]
            for key in claim.cites
            if key not in values
        }
    )
