"""Synthesis — the strong model, and the only place one runs (doc 2 C8).

This is the module the whole architecture is built to make safe. Everything
upstream exists so that by the time a model writes a sentence, every number it
could possibly want is already computed, provenanced, and addressable by a key.

Three mechanisms do the work:

**1. The evidence brief is a key/value listing, not prose.** The model is handed
`pe = 23.806` and `rsi_14 = 52.55`, so "the stock trades at 23.8x" is a lookup,
not a recollection. Most finance hallucination is not creativity — it is a model
recalling a plausible P/E from training data. You remove that structurally.

**2. Every claim cites the keys it rests on.** `Claim.cites` turns the
fact-check from "does this number appear anywhere in the store?" — which flags
every year and every percentage — into "does this number match a Datum under a
key this claim actually cited?". That is the difference between a guardrail and
a false-positive generator, and it makes WEEK1.md's real deliverable ("for any
number on that page: which function computed it, from which input") true of the
prose too.

**3. The score is not the model's to write.** It may nudge the rubric's band by
at most ±1 with a stated reason (doc 2 C10), and `Narrative.adjustment` clamps
that on construction. A reader can always see which dimension moved the score
and by how much, because the rubric is arithmetic and the nudge is one number.
"""

from stockscore.evidence import EvidenceStore, Narrative
from stockscore.reason.base import Reasoner, Tier

SYSTEM = """\
You write the analyst narrative for an equity research report. Every figure in
the report has already been fetched or computed; your job is to arrange and
interpret them, never to supply them.

Hard rules:
1. Do not state any number that is not in the EVIDENCE block. Not a rounded
   version, not a derived version, not a figure you remember about this
   company. If a number would strengthen your point and it is not in the
   evidence, make the point without it.
2. Every claim carries `cites`: the exact evidence keys it rests on, copied
   character-for-character from the EVIDENCE block. A claim that states a
   number and cites no key will be rejected before it reaches the reader.
3. Claims with no numbers are allowed and often better. Cite the keys you
   reasoned from anyway.
4. Prefer the specific to the sweeping. "Trades below the peer median on
   ev_ebitda while carrying less debt than three of four peers" is worth more
   than "attractively valued".
5. Say what is missing. If a dimension is absent from the evidence, that is
   itself information about how much confidence the reader should have.
6. `adjustment` is a nudge to a rubric-computed band, between -1 and 1. Use 0
   unless you have a specific reason the arithmetic under-reads the situation,
   and state that reason in `adjustment_reason`. You cannot set the score; you
   can move it by one band at most.
7. This is not investment advice and must not read like a recommendation.
   Describe the position, the risks, and the disagreement between the numbers.
"""


def evidence_brief(ev: EvidenceStore) -> str:
    """Flatten the store into `key = value  (source, as_of)` lines.

    This function *is* the anti-hallucination mechanism, so it is deliberately
    exhaustive and deliberately boring: every key the model is allowed to cite
    appears here exactly once, spelled the way `guardrails` will look it up.
    """
    lines: list[str] = [f"symbol = {ev.instrument.symbol}", f"run_date = {ev.run_date}"]

    if ev.instrument.sector:
        lines.append(f"sector = {ev.instrument.sector}")

    if ev.price is not None and (latest := ev.price.latest) is not None:
        lines.append(f"last_close = {latest.close}  ({ev.price.prov.source}, {latest.date})")
        lines.append(f"bars_available = {len(ev.price.bars)}")

    for section, data in (("fundamentals", ev.fundamentals), ("technicals", ev.technicals)):
        for key, datum in sorted(data.items()):
            lines.append(f"{key} = {datum.value}  ({datum.prov.source}, {datum.prov.as_of})")
        if not data:
            lines.append(f"# {section}: no data")

    if ev.consensus is not None:
        for key in ("target_mean", "target_median", "recommendation_mean"):
            datum = getattr(ev.consensus, key)
            if datum is not None:
                lines.append(f"{key} = {datum.value}  ({datum.prov.source}, {datum.prov.as_of})")
        if ev.consensus.analyst_count is not None:
            lines.append(f"analyst_count = {ev.consensus.analyst_count}")

    for row in ev.peers:
        tag = "TARGET" if row.is_target else "peer"
        metrics = ", ".join(f"{k}={v}" for k, v in row.metrics.items() if v is not None)
        lines.append(f"# {tag} {row.symbol}: {metrics}")
        for metric, pct in sorted(row.percentiles.items()):
            lines.append(f"percentile_{metric} = {pct}")

    for quarter in ev.quarters:
        parts = [
            f"{field}={value}"
            for field, value in (
                ("revenue", quarter.revenue),
                ("margin_pct", quarter.margin_pct),
                ("eps", quarter.eps),
            )
            if value is not None
        ]
        lines.append(f"# quarter {quarter.period}: {', '.join(parts) or 'no figures extracted'}")
        if quarter.guidance:
            lines.append(f"#   guidance: {quarter.guidance}")

    if ev.news_summary is not None:
        lines.append(f"news_score = {ev.news_summary.score}  (llm, {ev.news_summary.prov.as_of})")
        lines.append(f"# news themes: {', '.join(ev.news_summary.themes)}")
        lines.append(f"# news summary: {ev.news_summary.summary}")

    lines.append("# coverage (dimension: state, as_of):")
    for dim, status in ev.coverage.items():
        lines.append(f"#   {dim}: {status.state}, {status.as_of}")

    return "\n".join(lines)


def write_narrative(reasoner: Reasoner, ev: EvidenceStore, *, band: int) -> Narrative | None:
    """The one strong-model call per run. None on any failure.

    `band` is passed in so the model knows what it is being asked to nudge —
    withholding it and then applying its adjustment to a number it never saw
    would make `adjustment_reason` unfalsifiable.
    """
    return reasoner.structured(
        system=SYSTEM,
        prompt=(
            f"The deterministic rubric scored this instrument {band}/10.\n"
            "Write the narrative over the evidence below. Cite keys exactly as "
            "they are spelled here.\n\n"
            "--- EVIDENCE ---\n"
            f"{evidence_brief(ev)}\n"
            "--- END EVIDENCE ---"
        ),
        schema=Narrative,
        tier=Tier.STRONG,
    )
