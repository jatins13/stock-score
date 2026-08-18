# StockScore

Multi-agent stock analysis for NSE/BSE equities, built so it can't quietly lie:
code owns the numbers, a language model only ever arranges numbers code already
produced.

**Status: MVP — build-plan Steps 1–5 complete.** Fetch → compute → score →
narrate → fact-check → one self-contained HTML report.

- Design docs: [`docs/StockScore_Design/0_Index.html`](docs/StockScore_Design/0_Index.html)
- Week-1 notes (the deterministic slice, and what to read): [`WEEK1.md`](WEEK1.md)

```bash
docker compose up -d                                  # Postgres on :5433
cp .env.example .env                                  # optional: add API keys
./venv/bin/python -m stockscore.run RELIANCE.NS       # writes out/*.html
./venv/bin/python -m stockscore.jobs.ingest_news      # the one cron
./venv/bin/pytest                                     # 312 tests, ~5s, offline
```

Prefer a browser? `pip install -e ".[web]"` once, then:

```bash
./venv/bin/python -m stockscore.web                   # http://127.0.0.1:8000
```

Type or pick a ticker, press Analyse, and the report renders in the page. It is
a shell over the same entry point, not a second pipeline — see
[The UI is a caller, not a layer](#the-ui-is-a-caller-not-a-layer).

## How it stays honest

Five mechanisms, each one structural rather than a matter of discipline:

**Every number carries provenance.** `Datum` cannot be constructed without a
`Provenance`, so "where did this come from?" is always answerable. There is no
code path that puts a bare float into the store.

**Absence never becomes a number.** A ratio the provider does not have arrives
as MISSING, not `0.0`. A dimension that cannot be scored is excluded from the
weighted sum and the remaining weights renormalise — a missing analyst
consensus must not read as "analysts hate it".

**A section is never blank.** Every dimension renders as fresh,
stale-with-an-age-badge, or an explicit no-data naming the command that would
fill it. The state is itself information.

**The score is arithmetic.** A weighted rubric over `scoring.yaml`, with every
sub-score and every renormalised weight printed on the page. The language model
may move the band by at most ±1, with a stated reason. It cannot write the
score.

**Every figure in the prose is verified.** The model is handed a key/value
listing of the evidence and must cite the keys each claim rests on. After
synthesis, every number in the prose is checked against a `Datum` under a cited
key; anything that doesn't trace is flagged in red and the model's nudge is
withheld.

## Shape

```
stockscore/
├── run.py          CLI: parse args, call run_analysis, print
├── web.py          the same three things over HTTP. No pipeline logic.
├── analyzer.py     BaseAnalyzer → EquityAnalyzer; asyncio fan-out, no framework
├── evidence.py     THE seam. Facts in, facts out. Verdict lives outside it.
├── db.py           Postgres. UNIQUE(instrument_id, trading_date) is the cache,
│                   the idempotency guard and the rate-limit shield at once.
├── config.py       Settings (env) + Profile (scoring.yaml), validated on load
├── coverage.py     freshness → SectionStatus
├── sources/        the outside world, behind one Protocol each
│   ├── market.py   yfinance    news.py   NewsData.io + an offline corpus
│   └── kite.py     official Indian feed, same seam
├── compute/        pure functions. No I/O, no model, no hidden state.
│   └── technicals.py · ratios.py · peers.py · candles.py · ownership.py
├── reason/         every module that touches an LLM, and only these
│   ├── base.py     Reasoner protocol; anthropic + offline adapters, two tiers
│   ├── results.py  results PDFs → typed quarters (cheap model)
│   ├── news.py     stored articles → per-article sentiment (cheap model)
│   └── synthesis.py evidence → cited narrative (strong model)
├── scoring.py      the rubric: 1–10 + a bounded ±1 nudge
├── guardrails.py   the numeric fact-check
├── report.py       one self-contained HTML file; selectable range and candle
│                   period, with the static PNG left in for the no-JS path
└── jobs/
    └── ingest_news.py  the only always-on piece. Append-only.
```

## The UI is a caller, not a layer

`run.py` says "no services and no daemon", and that is still the design. `web.py`
does not contradict it, because it adds nothing: it validates a ticker, calls
`run_analysis`, and serves files out of `out/`. The seam it calls is
`run_analysis(inst, force=...)` — a signature that never mentions HTTP, which is
exactly what its docstring promised. A second caller was therefore free, and
`tests/test_web.py` asserts the module never imports `compute/`, `scoring` or
`reason/` so it stays that way.

Two consequences worth knowing:

- **A run blocks its request.** A cold run is tens of seconds; the browser holds
  the connection and shows a spinner. No queue and no job table, because
  `analysis_run` is already where run state lives and a second home for it would
  be a bug waiting to happen.
- **The run endpoint is `def`, not `async def`.** The fan-out uses `asyncio.run`,
  which raises inside a running loop, so the handler must land in Starlette's
  worker threadpool. A test exercises that path deliberately rather than
  trusting a comment.

The web extra is optional (`pip install -e ".[web]"`): a machine that only runs
the cron never installs a web server.

## Running without keys

Nothing here requires an API key. Each one buys a dimension:

| Key | Buys | Without it |
|---|---|---|
| none | price, technicals, fundamentals, valuation, consensus, peers | — |
| `NEWSDATA_API_KEY` | the news corpus | the cron reads `data/news/*.json` instead |
| `ANTHROPIC_API_KEY` | results, sentiment, the narrative | those render as explicit no-data and confidence drops |

The reasoning plane with no key produces **nothing** rather than plausible stub
output — a fabricated number nobody labelled as fabricated is the failure this
whole design exists to prevent.

## Cron

One scheduled job, and it only appends rows. `UNIQUE (url)` makes it safe to run
as often as you like:

```cron
30 21 * * * cd /path/to/stock-score && ./venv/bin/python -m stockscore.jobs.ingest_news
```

## What is deliberately not built

`ownership_flows` now **shows** data and is still not **scored**, and the gap
between those is deliberate. The report carries the market provider's insider
and institutional holding percentages, with a quarter-on-quarter change once
`ownership_snapshot` has history. But the dimension's 10 weight points were
assigned for promoter-pledge and promoter-exit movements read from
shareholding-pattern filings, and a holding level does not answer that: the
provider's "insider" figure is a US-shaped directors-and-officers number that
lands *near* a promoter stake for a family business and legitimately near zero
for a widely-held bank, so no single anchor pair scores it fairly. Pledge data
is absent entirely. So the weight still renormalises out, confidence is still
capped at 90%, and the red-flag override layer is still inert — the reader
simply gets real ownership numbers on the way. Scoring it would mean the rubric
answering a question with a number about something else.

RAG, cross-source validation, an orchestration framework, and audit-trail
infrastructure are all deferred on purpose (doc 2 §08); `asyncio.gather` is the
orchestrator and a SQL `WHERE` is the retrieval.

Informational only — not investment advice.
