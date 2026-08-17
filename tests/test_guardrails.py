"""Spec for `guardrails.py` — the numeric fact-check (doc 2 C11).

A guardrail nobody has watched fire is not a verified guardrail, so most of this
file is about making it fire: on a fabricated figure, on a real figure quoted
under the wrong citation, and on a citation to a key that does not exist. The
false-positive cases matter just as much — a check that flags the year in every
sentence gets switched off within a week.
"""

import pytest

from stockscore import guardrails
from stockscore.evidence import Claim, Narrative


def _narrative(*claims: Claim, risks: list[str] | None = None) -> Narrative:
    return Narrative(thesis=claims[0], bull=list(claims[1:]), risks=risks or [])


# --------------------------------------------------------------------------
# numbers_in — and the two deliberate exemptions
# --------------------------------------------------------------------------


def test_finds_plain_and_grouped_numbers():
    assert guardrails.numbers_in("trades at 23.8x on 1,300.50 with -0.224 growth") == [
        pytest.approx(23.8),
        pytest.approx(1300.50),
        pytest.approx(-0.224),
    ]


def test_years_are_exempt():
    # "since 2019" is prose. Checking it against the evidence store would flag
    # every sentence that mentions a date.
    assert guardrails.numbers_in("margins have compressed since 2019") == []


def test_small_bare_integers_are_exempt():
    # counts and comparisons: "three of four peers", "4 quarters", "band 7"
    assert guardrails.numbers_in("cheaper than 3 of 4 peers across 4 quarters") == []


def test_the_exemption_stops_at_twelve():
    assert guardrails.numbers_in("a P/E of 13") == [pytest.approx(13.0)]
    # ... and a decimal is never exempt, however small
    assert guardrails.numbers_in("a margin of 6.6") == [pytest.approx(6.6)]


def test_digits_inside_evidence_key_names_are_not_scraped():
    # The model is told to cite evidence keys by name, so it writes them into
    # prose — "below the sma_200", "a week52_position of 17.5". The 200 and 52
    # are part of the key, not figures, and must not be reported as
    # fabrications.
    assert guardrails.numbers_in("sitting below the sma_200") == []
    assert guardrails.numbers_in("a week52_position of 17.5") == [pytest.approx(17.5)]


def test_a_number_immediately_after_a_name_is_still_found():
    # the lookbehind excludes digits glued to an identifier, but a number that
    # follows prose normally is untouched
    assert guardrails.numbers_in("trades at 23.8x with 1,316.0 sitting") == [
        pytest.approx(23.8),
        pytest.approx(1316.0),
    ]
    assert guardrails.numbers_in("a margin of (-0.224)") == [pytest.approx(-0.224)]


# --------------------------------------------------------------------------
# collect_values — the keys a claim is allowed to cite
# --------------------------------------------------------------------------


def test_collects_every_dimension_the_narrative_can_cite(full_evidence):
    values = guardrails.collect_values(full_evidence)
    assert values["pe"] == pytest.approx(24.0)
    assert values["rsi_14"] == pytest.approx(55.0)
    assert values["last_close"] == pytest.approx(1300.0)
    assert values["target_mean"] == pytest.approx(1560.0)
    assert values["percentile_pe"] == pytest.approx(25.0)
    assert values["news_score"] == pytest.approx(0.3)
    assert values["Q1 FY27.revenue"] == pytest.approx(252_000.0)
    # peer figures are keyed by symbol so quoting a peer is attributable too
    assert values["ONGC.NS.pe"] == pytest.approx(6.9)


def test_absent_values_never_appear_as_zero(full_evidence):
    values = guardrails.collect_values(full_evidence)
    # the target row has roe=None; a 0.0 here would make "zero return on
    # equity" a verifiable claim
    assert "RELIANCE.NS.roe" not in values
    assert "roe" not in values


# --------------------------------------------------------------------------
# matches — rounding is fine, being wrong is not
# --------------------------------------------------------------------------


def test_rounding_is_within_tolerance():
    # the model writing "23.8x" for a stored 23.806 is rounding
    assert guardrails.matches(23.8, 23.806) is True


def test_a_wrong_figure_is_not_within_tolerance():
    assert guardrails.matches(31.0, 23.806) is False


def test_small_ratios_are_compared_relatively_not_absolutely():
    # without the max(1, |value|) floor, 0.066 and 0.05 would "match" at 1%
    assert guardrails.matches(0.05, 0.066) is False
    assert guardrails.matches(0.066, 0.0661) is True


# --------------------------------------------------------------------------
# verify_claim — the guardrail firing
# --------------------------------------------------------------------------


def test_a_correctly_cited_number_passes(full_evidence):
    values = guardrails.collect_values(full_evidence)
    claim = Claim(text="Trades on 24.0x trailing earnings.", cites=["pe"])
    assert guardrails.verify_claim(claim, values) == ([], [])


def test_a_fabricated_number_is_flagged(full_evidence):
    values = guardrails.collect_values(full_evidence)
    # 31.4 is not in the store at all — this is the case the whole module exists
    # for, and it must fire
    claim = Claim(text="Trades on 31.4x trailing earnings.", cites=["pe"])
    flagged, uncited = guardrails.verify_claim(claim, values)
    assert len(flagged) == 1
    assert "31.4" in flagged[0]
    assert uncited == []


def test_a_real_number_under_the_wrong_citation_is_reported_separately(full_evidence):
    values = guardrails.collect_values(full_evidence)
    # 55 IS in the store (rsi_14) but this claim cited pe. Not a lie; not
    # attributable either, so it is `uncited` rather than `flagged`.
    claim = Claim(text="RSI sits at 55.0.", cites=["pe"])
    flagged, uncited = guardrails.verify_claim(claim, values)
    assert flagged == []
    assert len(uncited) == 1
    assert "no cited key" in uncited[0]


def test_the_parameter_of_a_cited_key_is_not_a_figure(full_evidence):
    """"200" in "its 200-day moving average of 1250.0" is the `sma_200` key's
    name, not a claimed figure. The actual value (1250.0, matching the stored
    sma_200) must still be checked and pass — and the 200 must not be flagged as
    a fabrication on its own.
    """
    values = guardrails.collect_values(full_evidence)
    claim = Claim(
        text="trades beneath its 200-day moving average of 1250.0",
        cites=["sma_200"],
    )
    assert guardrails.verify_claim(claim, values) == ([], [])


def test_a_claim_with_no_numbers_always_passes(full_evidence):
    values = guardrails.collect_values(full_evidence)
    claim = Claim(text="The refining cycle is the swing factor here.", cites=["ev_ebitda"])
    assert guardrails.verify_claim(claim, values) == ([], [])


def test_a_number_with_no_cites_at_all_is_caught(full_evidence):
    values = guardrails.collect_values(full_evidence)
    claim = Claim(text="Return on equity is 18.5%.", cites=[])
    flagged, _ = guardrails.verify_claim(claim, values)
    assert len(flagged) == 1


def test_a_citation_to_a_nonexistent_key_does_not_launder_a_number(full_evidence):
    values = guardrails.collect_values(full_evidence)
    # citing a key that isn't in the store must not make the number verified
    claim = Claim(text="Free cash flow yield is 9.7%.", cites=["fcf_yield"])
    flagged, _ = guardrails.verify_claim(claim, values)
    assert len(flagged) == 1


# --------------------------------------------------------------------------
# verify_narrative and unknown_citations
# --------------------------------------------------------------------------


def test_every_section_of_the_narrative_is_checked(full_evidence):
    narrative = _narrative(
        Claim(text="Fairly valued at 24.0x.", cites=["pe"]),
        Claim(text="Peers trade at 6.9x.", cites=["ONGC.NS.pe"]),
        Claim(text="Margins reached 99.9%.", cites=["profit_margin"]),
    )
    flagged, uncited = guardrails.verify_narrative(narrative, full_evidence)
    assert len(flagged) == 1
    assert "99.9" in flagged[0]
    assert uncited == []


def test_risks_get_the_weaker_check(full_evidence):
    # risks carry no cites, so a number there only has to exist somewhere
    narrative = _narrative(
        Claim(text="Fairly valued.", cites=["pe"]),
        risks=["A slip to 24.0x would matter", "A collapse to 0.99 would not"],
    )
    flagged, _ = guardrails.verify_narrative(narrative, full_evidence)
    assert len(flagged) == 1
    assert "0.99" in flagged[0]


def test_a_clean_narrative_flags_nothing(full_evidence):
    narrative = _narrative(
        Claim(text="At 24.0x with an RSI of 55.0, the tape is calm.", cites=["pe", "rsi_14"]),
        Claim(text="Analysts see 1560.0 as fair.", cites=["target_mean"]),
    )
    assert guardrails.verify_narrative(narrative, full_evidence) == ([], [])


def test_made_up_citation_keys_are_reported(full_evidence):
    narrative = _narrative(
        Claim(text="Cheap.", cites=["pe", "gross_margin", "roic"]),
    )
    assert guardrails.unknown_citations(narrative, full_evidence) == ["gross_margin", "roic"]


def test_the_brief_and_the_check_agree_on_key_spelling(full_evidence):
    """The one test that keeps two files in step.

    `synthesis.evidence_brief` lists the keys the model may cite;
    `guardrails.collect_values` lists the keys the check will honour. A key in
    the brief but not the check is a guaranteed false positive on a figure the
    model was invited to quote.
    """
    from stockscore.reason.synthesis import evidence_brief

    brief_keys = {
        line.split(" = ")[0]
        for line in evidence_brief(full_evidence).splitlines()
        if " = " in line and not line.startswith("#")
    }
    checkable = set(guardrails.collect_values(full_evidence))
    # symbol/run_date/sector are strings, not figures, so they are exempt
    numeric_brief_keys = brief_keys - {"symbol", "run_date", "sector"}
    assert numeric_brief_keys <= checkable, numeric_brief_keys - checkable
