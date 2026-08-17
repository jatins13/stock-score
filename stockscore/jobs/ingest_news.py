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
day's coverage is written). The default drains the top-1000-by-market-cap
universe a batch a day (190 < the 200-credit free-tier quota), resuming where
the previous run left off:

    30 21 * * * cd /path/to/stock-score && ./venv/bin/python \\
            -m stockscore.jobs.ingest_news --universe data/news_universe.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

from stockscore import db
from stockscore.config import PROJECT_ROOT, settings
from stockscore.instrument import equity
from stockscore.sources import make_news_source

UNIVERSE_FILE = PROJECT_ROOT / "data" / "news_universe.csv"
PROGRESS_FILE = PROJECT_ROOT / "data" / "news_universe_progress.tsv"
MAX_WINDOW_WAITS = 2  # retry a 429 once across a window; then treat it as the daily cap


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


def load_universe(path: Path) -> list[tuple[str, str, str]]:
    """[(symbol, company_name, market_cap_cr)] sorted by market cap desc.

    From the top-1000-by-market-cap snapshot (data/news_universe.csv), produced
    by a one-off fetch of the screener.in screen. The company name is the news
    query; the bare symbol stem would be a poor search term for most tickers.
    """
    rows: list[tuple[str, str, str]] = []
    with path.open(newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or not row:
                continue
            symbol = row[0].strip()
            name = ",".join(row[1:-1]).strip()
            mcap = row[-1].strip()
            if symbol and name:
                rows.append((symbol, name, mcap))
    return rows


def load_progress(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        line.split("\t", 1)[0].strip()
        for line in path.read_text().splitlines()
        if line.strip()
    }


def mark_progress(path: Path, symbol: str, query: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{symbol}\t{query}\n")


class WindowPacer:
    """NewsData free tier: 30 credits per rolling 15-minute window.

    The docs promise 10 credits/second but only 30 per rolling 15 minutes, so
    the only sustainable pace is one request every `window/burst` seconds. That
    keeps a nightly cron under 30 requests per any 15-minute slice — which a
    wall-clock-aligned pacer cannot guarantee. Inject `clock`/`sleep` so the
    interval math is testable offline.
    """

    WINDOW = 15 * 60

    def __init__(
        self,
        *,
        burst: int = 28,
        window: int = WINDOW,
        clock=time.time,
        sleep=time.sleep,
    ) -> None:
        #: kept as an instance attribute, not read off the class, because the
        #: 429 recovery sleeps a full window and must sleep the CONFIGURED one —
        #: otherwise a test injecting `window=6` would wait the real 900s.
        self.window = window
        self.interval = window / burst
        self._clock = clock
        self._sleep = sleep
        self._last = -1.0  # sentinel: the first request is immediate

    def wait(self) -> None:
        now = self._clock()
        if self._last >= 0:
            delta = self._last + self.interval - now
            if delta > 0:
                self._sleep(delta)
        self._last = self._clock()

    def sleep_window(self) -> None:
        """Recovery after a 429: one whole window, plus a margin for clock skew
        between us and the provider.

        Goes through the injected `sleep` for the same reason `wait` does — a
        recovery path that calls `time.sleep` directly is a path no test can
        afford to enter, which is exactly how it came to be broken.
        """
        self._sleep(self.window + 2)


def ingest_universe(
    universe: list[tuple[str, str, str]],
    *,
    days: int,
    batch: int,
    progress_file: Path = PROGRESS_FILE,
    pacer: "WindowPacer | None" = None,
) -> tuple[dict[str, tuple[int, int]], bool]:
    """Ingest up to `batch` tickers not yet attempted, top-down by market cap.

    Quota-shaped: the NewsData free tier allows 200 credits/day in 15-minute
    windows of 30, so a 1000-ticker universe drains over several daily crons and
    one cron paces itself across windows with `WindowPacer`. Progress is
    append-only; a symbol is marked attempted even when the adapter returns
    nothing (0 new, 0 stored), so quota is never re-spent on dead tickers.
    Returns (results, quota_exhausted) — the flag is set when a 429 ended the
    run before `batch` symbols, and the failing symbol is left un-marked.
    """
    cfg = settings()
    source = make_news_source(cfg)
    print(f"news source: {source.name}", file=sys.stderr)

    done = load_progress(progress_file)
    todo = [r for r in universe if r[0] not in done][:batch]

    pacer = pacer or WindowPacer()
    out: dict[str, tuple[int, int]] = {}
    for symbol, name, _mcap in todo:
        pacer.wait()
        query = name
        instrument_id = db.upsert_instrument(equity(f"{symbol}.NS"))
        items = source.search(query, days=days)
        waits = 0
        while getattr(source, "quota_exhausted", False) and waits < MAX_WINDOW_WAITS:
            # The pacer already stays under the rolling 30/15-min window, so a
            # 429 here means the 200/day cap is spent or a foreign consumer ate
            # the window. Wait a full window, retry the same symbol, and never
            # mark it attempted until a request actually succeeds.
            waits += 1
            print(
                f"{symbol}: rate-limited; sleeping {pacer.window + 2}s "
                f"(retry {waits}/{MAX_WINDOW_WAITS})",
                file=sys.stderr,
            )
            pacer.sleep_window()
            source.quota_exhausted = False
            items = source.search(query, days=days)
        if getattr(source, "quota_exhausted", False):
            print(
                f"{symbol}: still rate-limited after {MAX_WINDOW_WAITS} windows "
                f"(likely the 200/day cap); stopping (symbol not marked)",
                file=sys.stderr,
            )
            return out, True
        out[symbol] = db.upsert_news(instrument_id, items)
        mark_progress(progress_file, symbol, query)
    return out, False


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
    parser.add_argument(
        "--universe",
        default=None,
        help="CSV of symbol,name,market_cap_cr (e.g. data/news_universe.csv); "
        "drains the next `--batch` tickers by market cap, resuming from "
        "data/news_universe_progress.tsv",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=190,
        help="max symbols to fetch in one run (NewsData free tier: 200 credits/day)",
    )
    args = parser.parse_args(argv)

    db.init_schema()  # idempotent

    if args.universe:
        universe = load_universe(Path(args.universe))
        if not universe:
            print(f"empty universe file: {args.universe}", file=sys.stderr)
            return 1
        out, quota_hit = ingest_universe(universe, days=args.days, batch=args.batch)
        for symbol, (new, seen) in out.items():
            print(f"{symbol}: {new} new, {seen} already stored")
        remaining = len(universe) - len(load_progress(PROGRESS_FILE))
        if not quota_hit and remaining == 0:
            print("universe drained", file=sys.stderr)
        else:
            print(
                f"{remaining} symbols remain (drained by the nightly cron)",
                file=sys.stderr,
            )
        return 0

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
