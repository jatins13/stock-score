"""The one cron (doc 2 §02, §07 Step 3).

    ./venv/bin/python -m stockscore.jobs.ingest_news
    ./venv/bin/python -m stockscore.jobs.ingest_news RELIANCE.NS --days 3

Append-only, and safe to run as often as you like: `UNIQUE (url)` on
`news_article` means the second run of the day inserts nothing. That is why the
output is "N new, M already stored" and not a total — a cron whose log cannot
distinguish "nothing published" from "nothing worked" is a cron you will stop
reading.

Why this lands before the agent that reads it: the corpus is the only part of
the system that compounds. Start it now and by the time the sentiment agent
exists it has a month of history to reason over.

Suggested crontab entry (21:30 IST, after the Indian market has closed and the
day's coverage is written):

    30 21 * * * cd /path/to/stock-score && ./venv/bin/python -m stockscore.jobs.ingest_news
"""

import argparse
import sys

from stockscore import db
from stockscore.config import settings
from stockscore.instrument import equity
from stockscore.sources import make_news_source


def ingest(symbols: list[str], *, days: int = 7) -> dict[str, tuple[int, int]]:
    """Fetch and store news for each symbol. Returns {symbol: (new, seen)}.

    Never raises for one bad symbol: the adapters return empty lists rather than
    throwing, and a symbol that yields nothing is reported as (0, 0) so the
    caller can tell "no coverage" from "stored already".
    """
    cfg = settings()
    source = make_news_source(cfg)
    print(f"news source: {source.name}", file=sys.stderr)

    out: dict[str, tuple[int, int]] = {}
    for symbol in symbols:
        instrument_id = db.upsert_instrument(equity(symbol))
        items = source.search(cfg.news_query_for(symbol), days=days)
        out[symbol] = db.upsert_news(instrument_id, items)
    return out


def main(argv: list[str] | None = None) -> int:
    cfg = settings()
    parser = argparse.ArgumentParser(
        prog="ingest_news", description="Append today's news to the store."
    )
    parser.add_argument(
        "symbols",
        nargs="*",
        help="tickers to fetch (default: every symbol in Settings.news_queries)",
    )
    parser.add_argument("--days", type=int, default=7, help="how far back to accept articles")
    args = parser.parse_args(argv)

    symbols = args.symbols or sorted(cfg.news_queries)
    if not symbols:
        print("nothing to ingest: no symbols given and news_queries is empty", file=sys.stderr)
        return 1

    db.init_schema()  # idempotent
    for symbol, (new, seen) in ingest(symbols, days=args.days).items():
        print(f"{symbol}: {new} new, {seen} already stored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
