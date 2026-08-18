"""Peer positioning — YOUR CODE GOES HERE.

The point of a peer table (doc 1 §03 agent 07) is that the score becomes
*relative*, not absolute. A P/E of 24 means nothing on its own; a P/E of 24
against a peer median of 35 means something.

`tests/test_peers.py` specifies both functions with exact values.
"""

from stockscore.evidence import Datum, PeerRow

#: Metrics compared across the peer set, and whether a HIGHER value is better.
#: This table is the whole reason `percentile_rank` needs a direction argument:
#: being in the 90th percentile on debt is bad and on ROE is good, and a
#: percentile that does not know the difference is worse than no percentile.
HIGHER_IS_BETTER: dict[str, bool] = {
    "pe": False,  # cheaper is better
    "pb": False,
    "ev_ebitda": False,
    "debt_to_equity": False,
    "roe": True,
    "profit_margin": True,
    "operating_margin": True,
    "revenue_growth": True,
    "earnings_growth": True,
    "current_ratio": True,
}


# --------------------------------------------------------------------------
# --- implement these ---
# --------------------------------------------------------------------------


def percentile_rank(value: float, peers: list[float], *, higher_is_better: bool = True) -> float:
    """Where `value` ranks within `peers`, 0..100. `peers` excludes `value`.

    Definition the tests use — the fraction of peers this value BEATS:

        beaten = count of peers that `value` is better than
        rank   = beaten / len(peers) * 100

    "Better than" means strictly greater when `higher_is_better`, strictly less
    otherwise. So:
        percentile_rank(5, [1,2,3,4])                      -> 100.0
        percentile_rank(1, [2,3,4])                        -> 0.0
        percentile_rank(3, [1,2,4,5])                      -> 50.0
        percentile_rank(3, [1,2,4,5], higher_is_better=False) -> 50.0
        percentile_rank(10, [], ...)                       -> 50.0  (no peers,
                                                             so no information)

    Empty `peers` returning 50.0 rather than 0, 100, or NaN is the same
    graceful-degradation rule as everywhere else: absence of comparison is not
    evidence of mediocrity, but 50 is the only honest neutral to render.
    """
    if not peers:
        return 50.0
    # strict comparison: matching a peer does not beat it
    beats = (lambda peer: value > peer) if higher_is_better else (lambda peer: value < peer)
    return sum(1 for peer in peers if beats(peer)) / len(peers) * 100


def build_table(
    target_symbol: str,
    target_ratios: dict[str, Datum],
    peer_ratios: dict[str, dict[str, Datum]],
    *,
    names: dict[str, str] | None = None,
) -> list[PeerRow]:
    """Assemble the like-for-like table.

    Args:
        target_symbol: e.g. "RELIANCE.NS"
        target_ratios: the target's ratios, as returned by `ratios.extract`
        peer_ratios:   {peer_symbol: that peer's ratios}
        names:         optional {symbol: long name} for display

    Returns one `PeerRow` per symbol — the target FIRST with `is_target=True`,
    then the peers in the order they appear in `peer_ratios`.

    For every metric in `HIGHER_IS_BETTER`:
      * `row.metrics[metric]` is that symbol's value, or None if it has none.
        Keep the None. The report renders "—" and that is honest; omitting the
        key entirely would make the table columns ragged.
      * `row.percentiles[metric]` is set ONLY for the target row, ranked against
        the peers that actually have a value for that metric. A peer missing a
        metric is skipped for that metric alone — it does not disqualify the
        peer from the rest of the table.

    That last rule is the subtle one, and it is the same shape as doc 5 §04's
    "renormalise over what is actually present": each metric gets ranked against
    whoever has data, so one peer with a missing ROE does not silently shrink
    every other comparison.
    """
    names = names or {}

    def row(symbol: str, ratios: dict[str, Datum], *, is_target: bool = False) -> PeerRow:
        # every metric gets a key, present or not: a None renders as "—" and
        # keeps the columns aligned, whereas an absent key makes them ragged
        return PeerRow(
            symbol=symbol,
            name=names.get(symbol),
            metrics={m: (ratios[m].value if m in ratios else None) for m in HIGHER_IS_BETTER},
            is_target=is_target,
        )

    target = row(target_symbol, target_ratios, is_target=True)
    peer_rows = [row(symbol, ratios) for symbol, ratios in peer_ratios.items()]

    # Ranked per metric against whoever actually has that metric — a peer with
    # no ROE sits out the ROE comparison and stays in every other one.
    target.percentiles = {
        metric: percentile_rank(
            value,
            [p.metrics[metric] for p in peer_rows if p.metrics[metric] is not None],
            higher_is_better=HIGHER_IS_BETTER[metric],
        )
        for metric, value in target.metrics.items()
        if value is not None
    }
    return [target, *peer_rows]
