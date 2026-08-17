# News universe drain — findings (2026-08-17)

A one-off job to seed the news corpus for the top 1000 NSE stocks by market cap,
and the operational realities it surfaced. The corpus is the only part of the
system that compounds, so this matters more than it looks.

## What exists now

- `data/news_universe.csv` — top 1000 by market cap, from the screener.in screen
  `599148/companies-by-market-cap/` (25 rows/page, 55 pages for 1027 rows; kept
  the top 1000). Columns: `symbol,name,market_cap_cr`. 1000th is SHALBY at
  ₹1,647 cr. **The company name is the news query** — a bare symbol stem is a
  poor search term ("INFY" → "Infy"), which is why the drain uses the CSV name.
- `data/news_universe_progress.tsv` — append-only `symbol\tquery`; a symbol is
  marked attempted even when the adapter returns zero articles, so daily quota
  is never re-spent on dead tickers.
- Drain mode in `stockscore/jobs/ingest_news.py`: `--universe FILE --batch N`
  ingests the next un-attempted tickers top-down by market cap, resuming from
  the progress file.
- Cron updated to `--universe data/news_universe.csv` at 21:30 IST (~190/day).
- Store state: 232 articles, 391 mentions across 52 instruments (82 of 1000
  tickers marked attempted so far).

## Findings

### 1. NSE's own market-cap list is bot-blocked
`https://www.nseindia.com/api/equity-stockIndices?index=NIFTY TOTAL MARKET`
returns a JS-challenge 404 (`allIndices` works, the constituents endpoint does
not). So the ranking came from a third-party scrape (screener.in). Snapshot —
it goes stale and should be re-fetched occasionally, not trusted forever.

### 2. NewsData.io free tier is tighter than the marketing
Verified empirically, not from docs:

- **200 credits/day**, 10 articles per credit, articles delayed ~12h.
- **30 credits per rolling 15-minute window** — and it is *rolling*, not
  wall-clock aligned. Proof: at 23:01 (right after an aligned `:00` boundary)
  a probe still got `429 Rate limit exceeded`; at 23:06 (15 min after the
  burst that exhausted it started) the same request got `200`.
- A burst of ~60 requests at 3 s spacing blows the window.
- A `429` is byte-identical for "window full" and "daily cap spent"
  (`Rate limit exceeded`), so the two are indistinguishable without a probe.

### 3. The sustainable pace is one request per ~32 s
30 credits / 900 s → `interval = window/burst = 32 s`. The `WindowPacer` in
`ingest_news.py` sleeps that long between requests, which keeps a nightly cron
under 30 requests per any 15-minute slice without ever seeing a 429. On the
rare 429 anyway (daily cap, or a foreign consumer), the drain waits one full
window, retries the *same* symbol un-marked, and gives up after 2 retries.

### 4. A 429 is a real failure, not "no coverage"
`NewsDataSource` previously swallowed every exception and returned `[]`, so a
quota-stopped symbol would have been marked attempted and its coverage lost for
good. It now sets `quota_exhausted` on HTTP 429 (a distinguishable problem),
and the drain stops before marking. Covered by tests.

## Status

- 82 / 1000 drained in the manual run (stopped mid-run by request, otherwise it
  would have finished today's ~135 remaining credits within the daily cap).
- Nightly cron drains ~190/day; the remaining ~918 clear in ~5 days.
- 235 tests pass, `ruff` clean. New tests: 429 → `quota_exhausted` flag,
  non-429 failures don't set it, universe/progress file parsing, pacer interval
  math.

## Caveats

- Query quality is the company name from the scrape; a few are awkward
  ("B H E L", "Prem. Explosives"). Acceptable for a corpus; revisit if a symbol
  persistently returns nothing.
- Some screener slugs are not clean NSE tickers; harmless for a news corpus
  (symbols are stored as given, prices are a separate concern).
- The daily 200 cap resets at 05:30 IST (UTC midnight), so a run started
  ~21:30 never crosses it.