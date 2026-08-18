"""Spec for `compute/ratios.py`.

Almost every test here is about a value that ISN'T there. That ratio is
deliberate: week 1's fundamentals work is not arithmetic, it is refusing to
turn absence into a number.
"""

import math
from datetime import date

import pytest

from stockscore.compute import ratios as r
from stockscore.evidence import Datum

AS_OF = date(2026, 8, 7)


# --------------------------------------------------------------------------
# is_usable — the four rules, one at a time
# --------------------------------------------------------------------------


def test_usable_accepts_an_ordinary_positive_ratio():
    assert r.is_usable("pe", 24.154905) is True


def test_usable_rejects_none():
    assert r.is_usable("pe", None) is False


def test_usable_rejects_non_positive_valuation_multiples():
    # negative P/E means the company is loss-making. That is real information,
    # but it is not a valuation multiple and must not be scored as one.
    assert r.is_usable("pe", -12.0) is False
    assert r.is_usable("pe", 0.0) is False
    assert r.is_usable("pb", -1.0) is False
    assert r.is_usable("ev_ebitda", 0.0) is False


def test_usable_allows_negative_values_where_they_are_meaningful():
    # a negative ROE, margin or growth rate is a fact about the business,
    # not a broken input — POSITIVE_ONLY must not over-reach
    assert r.is_usable("roe", -0.10) is True
    assert r.is_usable("earnings_growth", -0.224) is True
    assert r.is_usable("profit_margin", -0.05) is True


def test_usable_rejects_infinity():
    # float("inf") is a valid float, so a type check alone lets it through
    assert r.is_usable("pe", float("inf")) is False
    assert r.is_usable("roe", float("nan")) is False


def test_usable_rejects_strings():
    assert r.is_usable("pe", "24.15") is False


def test_usable_rejects_booleans():
    # Python gotcha with no Java equivalent: bool subclasses int, so
    # isinstance(True, int) is True and True would become the number 1.0
    assert r.is_usable("roe", True) is False


# --------------------------------------------------------------------------
# extract
# --------------------------------------------------------------------------


def test_extract_keeps_the_ratios_that_are_present(reliance_info):
    out = r.extract(reliance_info, as_of=AS_OF)
    assert out["pe"].value == pytest.approx(24.154905)
    assert out["pb"].value == pytest.approx(1.9980692)
    assert out["debt_to_equity"].value == pytest.approx(36.653)
    assert out["earnings_growth"].value == pytest.approx(-0.224)


def test_extract_omits_ratios_the_provider_returned_as_none(reliance_info):
    # this is the whole point of the module. RELIANCE.NS really does return
    # None for both of these, and a 0.0 here would read as "no debt cover" and
    # "no return on equity" — two confident lies.
    out = r.extract(reliance_info, as_of=AS_OF)
    assert "roe" not in out
    assert "current_ratio" not in out


def test_extract_emits_only_finite_numbers(reliance_info):
    dirty = {**reliance_info, "trailingPE": float("inf"), "priceToBook": float("nan")}
    out = r.extract(dirty, as_of=AS_OF)
    assert "pe" not in out
    assert "pb" not in out
    assert all(math.isfinite(d.value) for d in out.values())


def test_extract_ignores_keys_it_does_not_know(reliance_info):
    noisy = {**reliance_info, "someYahooFieldWeDoNotTrack": 99.0}
    out = r.extract(noisy, as_of=AS_OF)
    assert "someYahooFieldWeDoNotTrack" not in out
    assert set(out) <= set(r.RATIO_KEYS)


def test_extract_stamps_provenance_on_every_datum(reliance_info):
    out = r.extract(reliance_info, as_of=AS_OF, source="yfinance")
    assert out
    for datum in out.values():
        assert isinstance(datum, Datum)
        assert datum.prov.source == "yfinance"
        assert datum.prov.as_of == AS_OF


def test_extract_of_an_empty_info_is_empty_not_an_error():
    # a dead provider degrades the fundamentals dimension; it does not crash
    assert r.extract({}, as_of=AS_OF) == {}


def test_extract_returns_floats_not_provider_types(reliance_info):
    out = r.extract(reliance_info, as_of=AS_OF)
    # marketCap arrives as a very large int
    assert isinstance(out["market_cap"].value, float)


# --------------------------------------------------------------------------
# median
# --------------------------------------------------------------------------


def test_median_odd_and_even():
    assert r.median([1.0, 2.0, 3.0]) == pytest.approx(2.0)
    assert r.median([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.5)


def test_median_sorts_first():
    assert r.median([5.0, 1.0, 3.0]) == pytest.approx(3.0)


def test_median_of_empty_is_none():
    assert r.median([]) is None


def test_median_resists_a_single_outlier():
    # the reason doc 5 §05 says median and not mean: one peer on a silly
    # multiple must not move the anchor
    assert r.median([10.0, 11.0, 12.0, 1000.0]) == pytest.approx(11.5)
