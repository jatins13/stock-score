"""The rubric — deterministic 1-10, plus a bounded nudge (doc 2 C10, doc 5 §04).

The score is arithmetic over numbers `compute/` produced. That is the whole
design: a reader can always see which dimension moved the band and by how much,
and re-running the same evidence produces the same number forever.

Four rules make it honest rather than merely reproducible:

**Absence is excluded, not zeroed.** Every rule returns `None` when it cannot be
computed, and the weighted sum renormalises over the dimensions that actually
scored (doc 5 §04). A missing analyst consensus must not read as "analysts hate
it" — the same `return None` discipline as `compute/ratios.py`, one layer up.

**Stale counts less.** A dimension whose evidence is past its freshness
threshold contributes at `staleness_decay` of its weight. Old data is worth
something; it is not worth full price.

**Opinions live in scoring.yaml.** Every threshold is an anchor pair in the
config, and `Score.subs` carries what each rule produced, so "why 7" is
answerable from the report alone without reading this file.

**The model gets ±1.** `Narrative.adjustment` is clamped on construction and
applied here, after banding, with its reason recorded. The rubric owns the
score; the model may disagree by one band and must say why.

The one thing here that isn't wired to real data is the override layer. The
mechanism is complete and tested; the promoter-pledge and promoter-exit signals
that would fire it come from shareholding-pattern filings, which are a post-v1
agent (doc 5 §01). It ships now because retrofitting a red-flag layer *around*
an existing weighted sum is exactly the kind of change that goes wrong.
"""

import math

from stockscore.config import Profile
from stockscore.evidence import EvidenceStore, Freshness, Narrative, Score

#: Dimensions this module can score. `ownership_flows` is deliberately absent —
#: it has weight in scoring.yaml but no producer until the SHP agent lands, so it
#: renormalises out and caps achievable confidence below 100%. That is the
#: honest reading of a system that does not look at promoter holdings yet.
SCORED: tuple[str, ...] = (
    "fundamentals",
    "valuation",
    "technicals",
    "consensus",
    "peers",
    "news",
    "results",
)


# --------------------------------------------------------------------------
# the one primitive every rule is built from
# --------------------------------------------------------------------------


def linear(value: float, worst: float, best: float) -> float:
    """Map `value` onto 0..100 between two anchors, clamped.

    Direction falls out of the anchors: `linear(x, 60, 8)` scores a low P/E
    highly because `best < worst`. That is why no rule below needs a
    `higher_is_better` flag — the config carries it.
    """
    if worst == best:
        return 50.0
    return max(0.0, min(100.0, (value - worst) / (best - worst) * 100))


def _anchored(profile: Profile, metric: str, value: float | None) -> float | None:
    """Score one metric against its configured anchor, or None if either is
    missing. A metric with no anchor is not scored at 0 — it is not scored."""
    if value is None:
        return None
    pair = profile.anchor(metric)
    if pair is None:
        return None
    return linear(value, *pair)


def _mean(parts: list[float | None]) -> float | None:
    """Average over the parts that exist. None if none do.

    This is doc 5 §04's renormalisation in miniature: three metrics present out
    of seven gives the average of three, never a sum divided by seven.
    """
    present = [p for p in parts if p is not None]
    return sum(present) / len(present) if present else None


def _value(ev: EvidenceStore, section: str, key: str) -> float | None:
    datum = getattr(ev, section).get(key)
    return datum.value if datum is not None else None


# --------------------------------------------------------------------------
# the rules — one per dimension, each 0..100 or None
# --------------------------------------------------------------------------


def score_fundamentals(ev: EvidenceStore, profile: Profile) -> float | None:
    """Quality of the business: returns, margins, growth, balance sheet."""
    return _mean(
        [
            _anchored(profile, metric, _value(ev, "fundamentals", metric))
            for metric in (
                "roe",
                "profit_margin",
                "operating_margin",
                "revenue_growth",
                "earnings_growth",
                "debt_to_equity",
                "current_ratio",
            )
        ]
    )


def score_valuation(ev: EvidenceStore, profile: Profile) -> float | None:
    """Price of the business, against absolute bands.

    Absolute and not peer-relative on purpose. `score_peers` already measures
    standing within the peer set; if valuation did too, one percentile
    computation would carry 25 of the rubric's 100 points under two names.
    Absolute bands are a genuinely different signal — a whole sector can be
    expensive at once, and a peer-relative score cannot see that.
    """
    return _mean(
        [
            _anchored(profile, metric, _value(ev, "fundamentals", metric))
            for metric in ("pe", "pb", "ev_ebitda")
        ]
    )


def score_technicals(ev: EvidenceStore, profile: Profile) -> float | None:
    """Trend, momentum, position in range, and participation.

    Each part is one idea, and the awkward one is RSI: it is not
    higher-is-better, because 85 means overbought and 15 means falling knife. So
    it is scored on distance from neutral, `100 - |rsi - 50| * 2`, which reads a
    calm tape as healthy. That is an opinion, and it is stated here rather than
    buried in an anchor pair that could not express it.
    """
    close = ev.price.latest.close if ev.price and ev.price.latest else None
    parts: list[float | None] = []

    sma_200 = _value(ev, "technicals", "sma_200")
    if close is not None and sma_200:
        parts.append(_anchored(profile, "price_vs_sma200", close / sma_200))

    macd_hist = _value(ev, "technicals", "macd_hist")
    if macd_hist is not None and close:
        # normalised by price so a 3000-rupee stock and a 30-rupee stock are
        # comparable; a raw histogram value is meaningless across tickers
        parts.append(_anchored(profile, "macd_hist_pct", macd_hist / close * 100))

    rsi = _value(ev, "technicals", "rsi_14")
    if rsi is not None:
        parts.append(max(0.0, 100.0 - abs(rsi - 50.0) * 2))

    position = _value(ev, "technicals", "week52_position")
    if position is not None:
        parts.append(max(0.0, min(100.0, position)))

    volume_trend = _value(ev, "technicals", "volume_trend")
    if volume_trend is not None:
        parts.append(_anchored(profile, "volume_trend", volume_trend))

    return _mean(parts)


def score_consensus(ev: EvidenceStore, profile: Profile) -> float | None:
    """Analyst targets and ratings. India coverage is patchy — degrade (doc 2 C6)."""
    if ev.consensus is None:
        return None
    close = ev.price.latest.close if ev.price and ev.price.latest else None
    parts: list[float | None] = []

    target = ev.consensus.target_mean or ev.consensus.target_median
    if target is not None and close:
        parts.append(_anchored(profile, "target_upside_pct", (target.value / close - 1) * 100))

    if ev.consensus.recommendation_mean is not None:
        parts.append(
            _anchored(profile, "recommendation_mean", ev.consensus.recommendation_mean.value)
        )

    return _mean(parts)


def score_peers(ev: EvidenceStore, profile: Profile) -> float | None:
    """Standing within the peer set — the target row's percentiles, averaged.

    `percentile_rank` already encodes direction per metric, so this is a plain
    mean: every percentile in that dict is already "higher is better".
    """
    for row in ev.peers:
        if row.is_target and row.percentiles:
            return sum(row.percentiles.values()) / len(row.percentiles)
    return None


def score_news(ev: EvidenceStore, profile: Profile) -> float | None:
    """Sentiment, mapped from [-1, 1] onto 0..100."""
    if ev.news_summary is None:
        return None
    return linear(ev.news_summary.score, -1.0, 1.0)


def score_results(ev: EvidenceStore, profile: Profile) -> float | None:
    """Quarterly trajectory: margin level, plus revenue growth if we have two.

    `ev.quarters` arrives oldest-first from `find_filings`, so the growth
    comparison is last-vs-first. One quarter still scores on margin alone rather
    than returning None — a single data point is less information, not none.
    """
    if not ev.quarters:
        return None
    parts: list[float | None] = []

    margins = [q.margin_pct for q in ev.quarters if q.margin_pct is not None]
    if margins:
        parts.append(_anchored(profile, "quarter_margin_pct", margins[-1]))

    revenues = [q.revenue for q in ev.quarters if q.revenue is not None]
    if len(revenues) >= 2 and revenues[0]:
        growth = (revenues[-1] / revenues[0] - 1) * 100
        parts.append(_anchored(profile, "quarter_revenue_growth_pct", growth))

    return _mean(parts)


#: dimension -> rule. Adding a dimension is a row here and a weight in
#: scoring.yaml; there is no dispatch to edit.
RUBRIC = {
    "fundamentals": score_fundamentals,
    "valuation": score_valuation,
    "technicals": score_technicals,
    "consensus": score_consensus,
    "peers": score_peers,
    "news": score_news,
    "results": score_results,
}


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def to_band(base: float) -> int:
    """0..100 -> 1..10. 0-10 is a 1, 90-100 is a 10, monotone in between."""
    return max(1, min(10, math.floor(base / 10) + 1))


def apply_overrides(
    band: int, signals: dict[str, float], profile: Profile
) -> tuple[int, list[str]]:
    """The red-flag layer, applied OUTSIDE the weighted sum (doc 5 §04).

    Outside, because a promoter dumping stock is not a dimension to average
    against good margins — it is a reason to cap the answer regardless of how
    the rest of the arithmetic came out. A `cap` cannot raise a band and a
    `penalty` cannot push it below 1.

    `signals` is `{override_name: observed_delta_pp}`. Nothing populates it in
    v1: the shareholding-pattern agent that would is post-v1 (doc 5 §01). The
    mechanism ships anyway because bolting a cap layer onto a finished weighted
    sum later is how a rubric quietly stops meaning what it says.
    """
    applied: list[str] = []
    for name, rule in profile.overrides.items():
        delta = signals.get(name)
        if delta is None:
            continue
        # A positive trigger fires when the observed delta is at or above it; a
        # negative trigger (an exit) fires when the delta is at or below it.
        fired = (
            delta >= rule.trigger_delta_pp
            if rule.trigger_delta_pp >= 0
            else delta <= rule.trigger_delta_pp
        )
        if not fired:
            continue
        if rule.action == "cap" and rule.ceiling is not None:
            if band > rule.ceiling:
                band = rule.ceiling
                applied.append(f"{name}: capped at {rule.ceiling}")
        elif rule.action == "penalty" and rule.points is not None:
            band = max(1, min(10, band + round(rule.points)))
            applied.append(f"{name}: {rule.points:+g} band")
    return band, applied


def rubric_confidence(weights_used: dict[str, float], profile: Profile) -> float:
    """How much of the rubric actually scored, 0..1.

    Sharper than `coverage.confidence`, and it supersedes it once a score exists.
    Coverage answers "does this section have data to render?" — which is the
    right question for doc 5 §02's badges, and the wrong one here: stored news
    articles with no sentiment label make the news *section* fresh while
    contributing nothing to the *score*. Reporting coverage-confidence in that
    state overstates how much of the rubric was populated by exactly the weight
    of the unscored dimension.

    Staleness is already folded into `weights_used`, so a stale dimension counts
    here at its decayed weight without any extra arithmetic.
    """
    total = sum(profile.weights.values())
    return round(sum(weights_used.values()) / total, 3) if total else 0.0


def score(
    ev: EvidenceStore,
    profile: Profile,
    *,
    narrative: Narrative | None = None,
    signals: dict[str, float] | None = None,
) -> Score:
    """Evidence in, an auditable band out.

    Order matters and is the order doc 5 §04 specifies: sub-scores, then
    staleness decay, then renormalisation over what scored, then the band, then
    the overrides, then the model's ±1 nudge. Every intermediate is kept on the
    returned `Score` so the report can show its working.
    """
    subs: dict[str, float] = {}
    weights_used: dict[str, float] = {}

    for dimension, rule in RUBRIC.items():
        weight = profile.weights.get(dimension)
        if not weight:  # not in this asset class's rubric at all
            continue
        value = rule(ev, profile)
        if value is None:
            continue  # excluded, NOT zeroed — the whole point
        subs[dimension] = round(value, 1)
        state = ev.status(dimension).state
        weights_used[dimension] = round(
            weight * (profile.staleness_decay if state is Freshness.STALE else 1.0), 3
        )

    total_weight = sum(weights_used.values())
    base = sum(subs[d] * weights_used[d] for d in subs) / total_weight if total_weight else 0.0

    # Band the ROUNDED base, which is the figure the report prints. Banding the
    # full-precision value instead lets the page show "base 60.0, band 6" while
    # `to_band(60.0)` is 7 — a one-band discrepancy nobody can reproduce from
    # what they can see, which is the one thing an auditable score cannot have.
    base = round(base, 1)
    band = to_band(base)
    band, applied = apply_overrides(band, signals or {}, profile)

    adjustment = narrative.adjustment if narrative is not None else 0.0
    if adjustment:
        # clamped at the type boundary already; clamped again here because a
        # band outside 1..10 is not renderable and this is the last chance
        band = max(1, min(10, band + round(adjustment)))

    return Score(
        band=band,
        base=base,
        subs=subs,
        weights_used=weights_used,
        confidence=rubric_confidence(weights_used, profile),
        adjustment=adjustment,
        adjustment_reason=(narrative.adjustment_reason or None) if narrative else None,
        overrides_applied=applied,
    )
