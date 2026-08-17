"""Ownership levels and flows.

The naming discipline is the thing under test as much as the arithmetic: the
provider measures "insiders", which is near but not equal to an Indian promoter
stake, and every downstream consumer has to keep saying so.
"""

from datetime import date

from stockscore.compute import ownership
from stockscore.evidence import Datum, Provenance

AS_OF = date(2026, 8, 17)
PROV = Provenance(source="yfinance", as_of=AS_OF)


def d(value: float) -> Datum:
    return Datum.of(value, PROV)


# -- extract ---------------------------------------------------------------


def test_fractions_become_percentages():
    """Stored as percent so a delta between snapshots is already in percentage
    points — the one conversion easy to forget is the one not needed."""
    got = ownership.extract({"heldPercentInsiders": 0.51798}, AS_OF)

    assert got["insider_pct"].value == 51.798


def test_both_holding_classes_are_read():
    got = ownership.extract(
        {"heldPercentInsiders": 0.53424, "heldPercentInstitutions": 0.28938}, AS_OF
    )

    assert set(got) == {"insider_pct", "institutional_pct"}
    assert got["institutional_pct"].value == 28.938


def test_a_company_with_no_promoter_reports_a_small_number_not_nothing():
    """ICICIBANK's 3.5% is a real reading of a widely-held bank, not a gap. If
    this ever became MISSING the report would imply nobody looked."""
    got = ownership.extract({"heldPercentInsiders": 0.03531}, AS_OF)

    assert got["insider_pct"].value == 3.531


def test_an_absent_key_is_absent_not_zero():
    assert ownership.extract({}, AS_OF) == {}
    assert ownership.extract({"heldPercentInsiders": None}, AS_OF) == {}


def test_an_out_of_range_fraction_is_rejected():
    """A fraction outside 0..1 is the provider malfunctioning. 3.4 would render
    as 340% with a straight face."""
    assert ownership.extract({"heldPercentInsiders": 3.4}, AS_OF) == {}
    assert ownership.extract({"heldPercentInsiders": -0.2}, AS_OF) == {}


def test_a_non_numeric_value_is_rejected_rather_than_raising():
    assert ownership.extract({"heldPercentInsiders": "n/a"}, AS_OF) == {}


def test_zero_holding_survives():
    """0% insider holding is a fact, and the one value a truthy check eats."""
    assert ownership.extract({"heldPercentInsiders": 0.0}, AS_OF)["insider_pct"].value == 0.0


def test_every_reading_carries_provenance():
    got = ownership.extract({"heldPercentInsiders": 0.5}, AS_OF, source="kite")

    assert got["insider_pct"].prov.source == "kite"
    assert got["insider_pct"].prov.as_of == AS_OF


# -- deltas ----------------------------------------------------------------


def test_a_delta_is_in_percentage_points():
    got = ownership.deltas({"insider_pct": d(49.8)}, {"insider_pct": 51.8})

    assert got == {"insider_pct": -2.0}


def test_a_metric_with_no_earlier_reading_is_absent_not_zero():
    """"We have no earlier reading" and "the holding did not move" are
    different facts, and only one of them is a finding."""
    got = ownership.deltas(
        {"insider_pct": d(49.8), "institutional_pct": d(30.0)}, {"insider_pct": 51.8}
    )

    assert got == {"insider_pct": -2.0}


def test_no_history_means_no_deltas():
    assert ownership.deltas({"insider_pct": d(51.8)}, {}) == {}


def test_an_unchanged_holding_reports_zero_rather_than_vanishing():
    """The opposite case to the one above: here we DID look and it did not
    move, which the report should be able to say."""
    assert ownership.deltas({"insider_pct": d(51.8)}, {"insider_pct": 51.8}) == {"insider_pct": 0.0}
