"""Spec for `scoring.py` — build-plan Step 5's rubric.

The expected values here are hand-derived from `scoring.yaml`'s anchors, so a
config change that alters the score fails a test instead of silently rescoring
every stock. Where a test pins a *rule* rather than a number it says so.
"""

from datetime import date

import pytest

from stockscore import scoring
from stockscore.config import Override, Profile
from stockscore.evidence import (
    Claim,
    ConsensusBlock,
    Datum,
    EvidenceStore,
    Freshness,
    Narrative,
    Provenance,
    QuarterFacts,
    SectionStatus,
)
from stockscore.instrument import equity

PROV = Provenance(source="yfinance", as_of=date(2026, 8, 7))


def _empty() -> EvidenceStore:
    """A store with nothing in it — the "we could not fetch anything" case."""
    return EvidenceStore(instrument=equity("X.NS"), run_date=date(2026, 8, 7))


# --------------------------------------------------------------------------
# linear — the primitive every rule is built from
# --------------------------------------------------------------------------


def test_linear_maps_anchors_to_the_ends():
    assert scoring.linear(0.0, 0.0, 100.0) == pytest.approx(0.0)
    assert scoring.linear(100.0, 0.0, 100.0) == pytest.approx(100.0)
    assert scoring.linear(50.0, 0.0, 100.0) == pytest.approx(50.0)


def test_linear_inverts_when_best_is_below_worst():
    # pe anchor is [60, 8]: cheap is good, so 8 scores 100 and 60 scores 0
    assert scoring.linear(8.0, 60.0, 8.0) == pytest.approx(100.0)
    assert scoring.linear(60.0, 60.0, 8.0) == pytest.approx(0.0)
    # midpoint of 60..8 is 34
    assert scoring.linear(34.0, 60.0, 8.0) == pytest.approx(50.0)


def test_linear_clamps_outside_the_anchors():
    # a P/E of 3 is not 130/100 good, and a P/E of 400 is not negative
    assert scoring.linear(3.0, 60.0, 8.0) == pytest.approx(100.0)
    assert scoring.linear(400.0, 60.0, 8.0) == pytest.approx(0.0)


# --------------------------------------------------------------------------
# the rules — absence is excluded, never zeroed
# --------------------------------------------------------------------------


def test_valuation_is_the_mean_of_the_multiples_present(full_evidence, equity_profile):
    # anchors: pe [60,8] -> 24 scores (24-60)/(8-60) = 69.23
    #          pb [8,0.8] -> 2.0 scores (2-8)/(0.8-8) = 83.33
    #          ev_ebitda [25,4] -> 11.6 scores (11.6-25)/(4-25) = 63.81
    # mean = 72.126
    assert scoring.score_valuation(full_evidence, equity_profile) == pytest.approx(72.126, abs=1e-2)


def test_valuation_of_a_store_with_no_ratios_is_none(sample_evidence, equity_profile):
    # None, not 0. A stock we know nothing about is not "expensive".
    assert scoring.score_valuation(sample_evidence, equity_profile) is None


def test_a_missing_metric_shrinks_the_denominator_not_the_score(full_evidence, equity_profile):
    before = scoring.score_valuation(full_evidence, equity_profile)
    del full_evidence.fundamentals["ev_ebitda"]
    after = scoring.score_valuation(full_evidence, equity_profile)
    # mean of pe (69.23) and pb (83.33) = 76.28 — HIGHER than with the third
    # metric, because the third was dragging it down. If absence were scored as
    # zero, removing a 63.8 could only ever lower the result.
    assert after == pytest.approx(76.28, abs=1e-2)
    assert after > before


def test_metrics_without_an_anchor_are_not_scored(full_evidence):
    bare = Profile(weights={"valuation": 100}, freshness_days={}, anchors={})
    assert scoring.score_valuation(full_evidence, bare) is None


def test_rsi_is_scored_on_distance_from_neutral_not_higher_is_better(equity_profile):
    def tech_only(rsi: float) -> float | None:
        ev = EvidenceStore(
            instrument=equity("X.NS"),
            run_date=date(2026, 8, 7),
            technicals={"rsi_14": Datum.of(rsi, PROV)},
        )
        return scoring.score_technicals(ev, equity_profile)

    assert tech_only(50.0) == pytest.approx(100.0)  # neutral tape is healthy
    assert tech_only(85.0) == pytest.approx(30.0)  # overbought
    assert tech_only(15.0) == pytest.approx(30.0)  # oversold scores the SAME
    assert tech_only(100.0) == pytest.approx(0.0)


def test_consensus_scores_upside_against_the_last_close(full_evidence, equity_profile):
    # target 1560 vs close 1300 = +20% upside; anchor [-20, 40] -> 66.67
    # recommendation_mean 2.0; anchor [5, 1] -> (2-5)/(1-5) = 75.0
    # mean = 70.83
    assert scoring.score_consensus(full_evidence, equity_profile) == pytest.approx(70.83, abs=1e-2)


def test_consensus_with_no_analyst_block_is_none(full_evidence, equity_profile):
    full_evidence.consensus = None
    assert scoring.score_consensus(full_evidence, equity_profile) is None


def test_consensus_with_an_empty_analyst_block_is_still_none(full_evidence, equity_profile):
    # the block exists but carries no figures — "we asked and got nothing" is
    # the same information as "we did not ask", and neither is a score
    full_evidence.consensus = ConsensusBlock(analyst_count=0)
    assert scoring.score_consensus(full_evidence, equity_profile) is None


def test_peers_averages_the_target_percentiles(full_evidence, equity_profile):
    # pe 25th + profit_margin 75th -> 50.0
    assert scoring.score_peers(full_evidence, equity_profile) == pytest.approx(50.0)


def test_news_maps_sentiment_onto_zero_to_one_hundred(full_evidence, equity_profile):
    # score 0.3 on [-1, 1] -> 65
    assert scoring.score_news(full_evidence, equity_profile) == pytest.approx(65.0)
    full_evidence.news_summary = None
    assert scoring.score_news(full_evidence, equity_profile) is None


def test_results_uses_margin_level_and_revenue_growth(full_evidence, equity_profile):
    # margin_pct 8.4 on [0, 20] -> 42.0
    # revenue 240000 -> 252000 = +5%; anchor [-10, 15] -> 60.0
    # mean = 51.0
    assert scoring.score_results(full_evidence, equity_profile) == pytest.approx(51.0, abs=1e-2)


def test_results_with_one_quarter_still_scores_on_margin(full_evidence, equity_profile):
    full_evidence.quarters = [QuarterFacts(period="Q1 FY27", margin_pct=8.4)]
    # one data point is less information, not none
    assert scoring.score_results(full_evidence, equity_profile) == pytest.approx(42.0, abs=1e-2)


def test_results_with_no_quarters_is_none(full_evidence, equity_profile):
    full_evidence.quarters = []
    assert scoring.score_results(full_evidence, equity_profile) is None


# --------------------------------------------------------------------------
# banding
# --------------------------------------------------------------------------


def test_bands_span_one_to_ten():
    assert scoring.to_band(0.0) == 1
    assert scoring.to_band(9.9) == 1
    assert scoring.to_band(10.0) == 2
    assert scoring.to_band(55.0) == 6
    assert scoring.to_band(100.0) == 10


def test_bands_never_escape_the_scale():
    # a base outside 0..100 should be impossible, but a band of 11 would render
    assert scoring.to_band(-50.0) == 1
    assert scoring.to_band(500.0) == 10


# --------------------------------------------------------------------------
# the weighted sum
# --------------------------------------------------------------------------


def test_score_excludes_dimensions_with_no_producer(full_evidence, equity_profile):
    result = scoring.score(full_evidence, equity_profile)
    # ownership_flows has weight 10 in scoring.yaml and no rule at all
    assert "ownership_flows" not in result.subs
    assert "ownership_flows" not in result.weights_used
    # ... and its weight is genuinely gone from the denominator, not counted as 0
    assert sum(result.weights_used.values()) == pytest.approx(90.0)


def test_score_is_the_weighted_mean_of_what_scored(full_evidence, equity_profile):
    result = scoring.score(full_evidence, equity_profile)
    expected = sum(result.subs[d] * result.weights_used[d] for d in result.subs) / sum(
        result.weights_used.values()
    )
    assert result.base == pytest.approx(round(expected, 1))
    assert result.band == scoring.to_band(result.base)


def test_a_stale_dimension_counts_at_the_decayed_weight(full_evidence, equity_profile):
    fresh = scoring.score(full_evidence, equity_profile)
    full_evidence.coverage["consensus"] = SectionStatus(
        state=Freshness.STALE, as_of=date(2026, 1, 1)
    )
    stale = scoring.score(full_evidence, equity_profile)
    # weight 11 -> 5.5 at the configured 0.5 decay
    assert fresh.weights_used["consensus"] == pytest.approx(11.0)
    assert stale.weights_used["consensus"] == pytest.approx(5.5)
    # the sub-score itself is unchanged — staleness discounts weight, not value
    assert stale.subs["consensus"] == fresh.subs["consensus"]


def test_the_reported_base_and_the_band_always_agree(full_evidence, equity_profile):
    # The report prints `base`; a reader must be able to derive `band` from it.
    # Banding a full-precision base while printing a rounded one produces a
    # one-band discrepancy nobody can reproduce from the page.
    result = scoring.score(full_evidence, equity_profile)
    assert result.band == scoring.to_band(result.base)


def test_score_of_an_empty_store_does_not_divide_by_zero(equity_profile):
    result = scoring.score(_empty(), equity_profile)
    assert result.base == 0.0
    assert result.band == 1
    assert result.subs == {}
    assert result.weights_used == {}


def test_confidence_measures_what_the_rubric_actually_scored(full_evidence, equity_profile):
    """The figure the report prints, and it must not overstate.

    Every dimension in `full_evidence` scores except `ownership_flows` (weight
    10, no producer), so 90 of 100 weight points were populated. Coverage-based
    confidence would say more, because coverage answers "can this section
    render?" rather than "did this dimension score?".
    """
    result = scoring.score(full_evidence, equity_profile)
    assert result.confidence == pytest.approx(0.90)


def test_confidence_falls_when_a_dimension_has_data_to_show_but_nothing_to_score(
    full_evidence, equity_profile
):
    # stored articles with no sentiment label: the news SECTION still renders
    # headlines (coverage stays fresh), but the news dimension scores nothing
    full_evidence.news_summary = None
    result = scoring.score(full_evidence, equity_profile)
    assert "news" not in result.subs
    assert result.confidence == pytest.approx(0.83)  # 90 - 7 (news weight)


def test_confidence_of_an_empty_store_is_zero(equity_profile):
    assert scoring.score(_empty(), equity_profile).confidence == 0.0


def test_a_stale_dimension_lowers_confidence_without_removing_it(full_evidence, equity_profile):
    full_evidence.coverage["consensus"] = SectionStatus(
        state=Freshness.STALE, as_of=date(2026, 1, 1)
    )
    # consensus weight 11 -> 5.5, so 90 - 5.5 = 84.5
    assert scoring.score(full_evidence, equity_profile).confidence == pytest.approx(0.845)


# --------------------------------------------------------------------------
# the LLM's bounded nudge — doc 2 C10
# --------------------------------------------------------------------------


def _narrative(adjustment: float) -> Narrative:
    return Narrative(
        thesis=Claim(text="Fairly valued."),
        adjustment=adjustment,
        adjustment_reason="testing",
    )


def test_the_model_can_move_the_band_by_one(full_evidence, equity_profile):
    plain = scoring.score(full_evidence, equity_profile)
    nudged = scoring.score(full_evidence, equity_profile, narrative=_narrative(1.0))
    assert nudged.band == plain.band + 1
    assert nudged.adjustment == pytest.approx(1.0)
    assert nudged.adjustment_reason == "testing"


def test_the_model_cannot_move_the_band_by_more_than_one(full_evidence, equity_profile):
    plain = scoring.score(full_evidence, equity_profile)
    # the model asked for +5; Narrative clamps it at construction
    for asked in (5.0, 99.0):
        nudged = scoring.score(full_evidence, equity_profile, narrative=_narrative(asked))
        assert nudged.band == plain.band + 1, f"a {asked} nudge escaped the clamp"


def test_a_nudge_cannot_push_the_band_off_the_scale(equity_profile):
    # base 0 -> band 1; a -1 nudge must not produce 0
    assert scoring.score(_empty(), equity_profile, narrative=_narrative(-1.0)).band == 1


def test_a_nudge_cannot_exceed_ten(full_evidence, equity_profile):
    for row in full_evidence.peers:
        if row.is_target:
            row.percentiles = {"pe": 100.0, "profit_margin": 100.0}
    full_evidence.fundamentals["pe"] = Datum.of(8.0, PROV)
    full_evidence.fundamentals["pb"] = Datum.of(0.8, PROV)
    full_evidence.fundamentals["ev_ebitda"] = Datum.of(4.0, PROV)
    high = scoring.score(full_evidence, equity_profile, narrative=_narrative(1.0))
    assert high.band <= 10


def test_no_narrative_means_no_adjustment(full_evidence, equity_profile):
    result = scoring.score(full_evidence, equity_profile)
    assert result.adjustment == 0.0
    assert result.adjustment_reason is None


# --------------------------------------------------------------------------
# overrides — the red-flag layer, applied outside the weighted sum
# --------------------------------------------------------------------------


CAP = Profile(
    weights={"technicals": 100},
    freshness_days={},
    overrides={
        "promoter_pledge_spike": Override(trigger_delta_pp=5, action="cap", ceiling=4),
        "promoter_exit": Override(trigger_delta_pp=-2, action="penalty", points=-1.5),
    },
)


def test_a_cap_lowers_a_high_band():
    band, applied = scoring.apply_overrides(9, {"promoter_pledge_spike": 7.0}, CAP)
    assert band == 4
    assert applied == ["promoter_pledge_spike: capped at 4"]


def test_a_cap_never_raises_a_low_band():
    # a pledge spike is bad news; it must not promote a 2 to a 4
    band, applied = scoring.apply_overrides(2, {"promoter_pledge_spike": 7.0}, CAP)
    assert band == 2
    assert applied == []


def test_a_cap_does_not_fire_below_its_trigger():
    assert scoring.apply_overrides(9, {"promoter_pledge_spike": 3.0}, CAP) == (9, [])


def test_a_negative_trigger_fires_on_a_drop_not_a_rise():
    # promoter_exit triggers at -2pp: -3 fires, +3 must not
    assert scoring.apply_overrides(7, {"promoter_exit": -3.0}, CAP)[0] == 5
    assert scoring.apply_overrides(7, {"promoter_exit": 3.0}, CAP) == (7, [])


def test_a_penalty_cannot_push_below_one():
    band, _ = scoring.apply_overrides(1, {"promoter_exit": -9.0}, CAP)
    assert band == 1


def test_no_signals_means_no_overrides(full_evidence, equity_profile):
    # nothing populates `signals` in v1 — the mechanism must be inert, not
    # accidentally firing on an empty dict
    assert scoring.score(full_evidence, equity_profile).overrides_applied == []
