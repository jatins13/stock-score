"""Tests for the scaffolding — these pass out of the box.

Read them before you start implementing. They are the executable version of
"what does the seam actually guarantee", and they show the pydantic idioms
you'll be using in `compute/`.
"""

from datetime import date

import pytest
from pydantic import ValidationError

from stockscore.config import Profile, load_profiles
from stockscore.coverage import classify, confidence, fill_coverage
from stockscore.evidence import (
    DIMENSIONS,
    Datum,
    EvidenceStore,
    Freshness,
    Provenance,
    SectionStatus,
)
from stockscore.instrument import AssetClass, Instrument, equity

TODAY = date(2026, 8, 7)


# --------------------------------------------------------------------------
# provenance is not optional — the guarantee, enforced by the type system
# --------------------------------------------------------------------------


def test_a_datum_cannot_exist_without_provenance():
    with pytest.raises(ValidationError):
        Datum(value=42.0)  # type: ignore[call-arg]


def test_provenance_distinguishes_as_of_from_fetched_at():
    # a Friday close pulled on Monday is a FRIDAY number
    prov = Provenance(source="yfinance", as_of=date(2026, 8, 7))
    assert prov.as_of == date(2026, 8, 7)
    assert prov.fetched_at.date() >= prov.as_of


def test_computed_provenance_marks_derived_numbers():
    assert Provenance.computed(TODAY).source == "computed"


# --------------------------------------------------------------------------
# coverage is a status, not a boolean (doc 5 §06)
# --------------------------------------------------------------------------


def test_classify_fresh_stale_missing():
    profile = Profile(weights={"a": 100}, freshness_days={"news": 30})

    fresh = classify(date(2026, 8, 1), "news", profile, today=TODAY)
    stale = classify(date(2026, 1, 1), "news", profile, today=TODAY)
    missing = classify(None, "news", profile, today=TODAY)

    assert fresh.state is Freshness.FRESH
    assert stale.state is Freshness.STALE
    assert missing.state is Freshness.MISSING
    assert missing.as_of is None


def test_stale_status_carries_the_age_the_badge_renders():
    status = SectionStatus(state=Freshness.STALE, as_of=date(2026, 1, 1))
    assert status.age_days is not None and status.age_days > 180


def test_a_weekend_does_not_make_friday_prices_stale():
    # price threshold is 5 days precisely so this cannot happen
    profile = Profile(weights={"a": 100}, freshness_days={"price": 5})
    friday, monday = date(2026, 8, 7), date(2026, 8, 10)
    assert classify(friday, "price", profile, today=monday).state is Freshness.FRESH


def test_every_dimension_gets_a_status(sample_evidence):
    profile = load_profiles()["equity"]
    fill_coverage(sample_evidence, profile, today=TODAY)
    assert set(sample_evidence.coverage) >= set(DIMENSIONS)
    # and none of them is silently absent — the report can always render
    assert all(sample_evidence.status(dim) is not None for dim in DIMENSIONS)


def test_missing_dimensions_explain_themselves(sample_evidence):
    profile = load_profiles()["equity"]
    fill_coverage(sample_evidence, profile, today=TODAY)
    news = sample_evidence.status("news")
    assert news.state is Freshness.MISSING
    assert news.note  # "no data" is a section, and it says why


def test_technicals_inherit_the_staleness_of_their_price_data(sample_evidence):
    profile = load_profiles()["equity"]
    fill_coverage(sample_evidence, profile, today=TODAY)
    assert sample_evidence.status("technicals").as_of == sample_evidence.price.prov.as_of


def test_unknown_dimension_is_missing_not_a_keyerror(sample_evidence):
    assert sample_evidence.status("ownership_flows").state is Freshness.MISSING


def test_confidence_falls_as_coverage_falls(sample_evidence):
    profile = load_profiles()["equity"]
    fill_coverage(sample_evidence, profile, today=TODAY)
    partial = confidence(sample_evidence, profile)
    assert 0.0 < partial < 0.5, "price + technicals only is a low-confidence run"

    for dim in profile.weights:
        sample_evidence.coverage[dim] = SectionStatus(state=Freshness.FRESH, as_of=TODAY)
    assert confidence(sample_evidence, profile) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# config validates loudly (doc 5 §03)
# --------------------------------------------------------------------------


def test_shipped_scoring_yaml_is_valid():
    profiles = load_profiles()
    assert "equity" in profiles
    assert sum(profiles["equity"].weights.values()) == pytest.approx(100.0)


def test_weights_that_do_not_sum_to_100_fail_on_load():
    with pytest.raises(ValidationError):
        Profile(weights={"fundamentals": 50, "technicals": 30}, freshness_days={})


def test_every_weighted_dimension_is_a_known_dimension():
    # catches a typo in scoring.yaml at test time rather than as a silently
    # skipped sub-score at run time
    unknown = set(load_profiles()["equity"].weights) - set(DIMENSIONS)
    assert unknown == set()


# --------------------------------------------------------------------------
# the multi-asset down-payment (doc 4 §06)
# --------------------------------------------------------------------------


def test_instrument_defaults_to_indian_equity():
    inst = equity("RELIANCE.NS", sector="Energy")
    assert inst.asset_class is AssetClass.EQUITY
    assert inst.underlying_id is None
    assert inst.sector == "Energy"


def test_asset_class_is_a_plain_string_when_serialised():
    inst = equity("RELIANCE.NS")
    assert inst.asset_class == "EQUITY"
    assert '"asset_class":"EQUITY"' in inst.model_dump_json()


def test_a_derivative_can_point_at_its_underlying():
    option = Instrument(
        symbol="RELIANCE26DEC1400CE",
        asset_class=AssetClass.OPTION,
        underlying_id=1,
        meta={"strike": 1400, "expiry": "2026-12-31", "opt_type": "CE"},
    )
    assert option.underlying_id == 1
    assert option.meta["strike"] == 1400


# --------------------------------------------------------------------------
# the snapshot
# --------------------------------------------------------------------------


def test_evidence_round_trips_through_json(sample_evidence):
    restored = EvidenceStore.model_validate_json(sample_evidence.model_dump_json())
    assert restored.instrument.symbol == "RELIANCE.NS"
    assert restored.technicals["rsi_14"].value == pytest.approx(55.0)
    assert restored.price is not None and len(restored.price.bars) == 5


def test_jsonb_snapshot_drops_the_bar_series(sample_evidence):
    # bars live normalised in prices_eod; duplicating ~1250 of them per run
    # buys no replay ability
    snapshot = sample_evidence.to_jsonb()
    assert '"rsi_14"' in snapshot
    assert '"bars"' not in snapshot
    # the block itself survives, so provenance is still in the snapshot
    assert '"yfinance"' in snapshot
