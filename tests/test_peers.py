"""Spec for `compute/peers.py`."""

from datetime import date

import pytest

from stockscore.compute import peers as p
from stockscore.evidence import Datum, Provenance

AS_OF = date(2026, 8, 7)
PROV = Provenance(source="yfinance", as_of=AS_OF)


def d(value: float) -> Datum:
    return Datum.of(value, PROV)


# --------------------------------------------------------------------------
# percentile_rank
# --------------------------------------------------------------------------


def test_percentile_rank_best_and_worst():
    assert p.percentile_rank(5.0, [1.0, 2.0, 3.0, 4.0]) == pytest.approx(100.0)
    assert p.percentile_rank(1.0, [2.0, 3.0, 4.0]) == pytest.approx(0.0)


def test_percentile_rank_midpoint():
    # beats 1 and 2, loses to 4 and 5 -> 2/4 = 50
    assert p.percentile_rank(3.0, [1.0, 2.0, 4.0, 5.0]) == pytest.approx(50.0)


def test_percentile_rank_inverts_when_lower_is_better():
    # same numbers, but now "better" means smaller: 3 beats 4 and 5 -> still 50
    assert p.percentile_rank(3.0, [1.0, 2.0, 4.0, 5.0], higher_is_better=False) == pytest.approx(
        50.0
    )
    # and the cheapest P/E in the set is the best one
    assert p.percentile_rank(1.0, [2.0, 3.0, 4.0], higher_is_better=False) == pytest.approx(100.0)


def test_percentile_rank_direction_actually_matters():
    high = p.percentile_rank(4.0, [1.0, 2.0, 3.0], higher_is_better=True)
    low = p.percentile_rank(4.0, [1.0, 2.0, 3.0], higher_is_better=False)
    assert high == pytest.approx(100.0)
    assert low == pytest.approx(0.0)


def test_percentile_rank_ties_do_not_count_as_beaten():
    # "better than" is strict. Against three identical peers, matching them
    # beats none of them.
    assert p.percentile_rank(2.0, [2.0, 2.0, 2.0]) == pytest.approx(0.0)


def test_percentile_rank_with_no_peers_is_neutral():
    # absence of comparison is not evidence of mediocrity, but 50 is the only
    # honest thing to render
    assert p.percentile_rank(10.0, []) == pytest.approx(50.0)


# --------------------------------------------------------------------------
# build_table
# --------------------------------------------------------------------------


@pytest.fixture
def table() -> list[p.PeerRow]:
    target = {"pe": d(20.0), "roe": d(0.15)}
    peers = {
        "A.NS": {"pe": d(10.0), "roe": d(0.20)},
        "B.NS": {"pe": d(30.0)},  # no ROE — must not disqualify B entirely
    }
    return p.build_table("T.NS", target, peers, names={"A.NS": "Alpha Ltd"})


def test_target_is_first_and_flagged(table):
    assert table[0].symbol == "T.NS"
    assert table[0].is_target is True
    assert all(row.is_target is False for row in table[1:])


def test_peers_follow_in_order(table):
    assert [row.symbol for row in table[1:]] == ["A.NS", "B.NS"]


def test_names_are_carried_when_supplied(table):
    assert table[1].name == "Alpha Ltd"


def test_metrics_are_unwrapped_to_plain_values(table):
    assert table[0].metrics["pe"] == pytest.approx(20.0)
    assert table[1].metrics["pe"] == pytest.approx(10.0)


def test_missing_metric_is_none_not_absent(table):
    # B has no ROE. The key must still exist so the table's columns stay
    # aligned — the report renders "—" for it.
    b = table[2]
    assert "roe" in b.metrics
    assert b.metrics["roe"] is None


def test_percentiles_are_computed_only_for_the_target(table):
    assert table[0].percentiles
    assert table[1].percentiles == {}
    assert table[2].percentiles == {}


def test_target_percentile_uses_lower_is_better_for_pe(table):
    # target PE 20 vs peers [10, 30]; cheaper is better, so it beats only 30
    assert table[0].percentiles["pe"] == pytest.approx(50.0)


def test_target_percentile_skips_peers_missing_that_metric(table):
    # ROE peers = [0.20] only (B has none). 0.15 beats none of them -> 0.0.
    # If B were counted as a 0.0 ROE, the target would score 50 instead.
    assert table[0].percentiles["roe"] == pytest.approx(0.0)


def test_build_table_with_no_peers_still_returns_the_target():
    rows = p.build_table("T.NS", {"pe": d(20.0)}, {})
    assert len(rows) == 1
    assert rows[0].is_target is True
    assert rows[0].percentiles["pe"] == pytest.approx(50.0)
