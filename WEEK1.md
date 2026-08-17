# Week 1 — the deterministic slice

> **Superseded, kept for the reasoning.** Week 1 is done: the compute plane is
> implemented, the scaffolding is deleted, and Steps 3–5 have landed on top
> (see [`README.md`](README.md)). The sections below still hold as the *why* —
> the five load-bearing ideas in §1 and the two Java habits in §2 are the
> permanent part. §3's "yours to build" and §5's done-when are historical.
>
> The compute plane was implemented in a single revertable commit
> (`git log --oneline --grep "Implement the compute plane"`): revert it to get
> the stubs back and redo the exercise with the tests still as the spec.

**What week 1 is, in the docs' own terms:** learning-plan Stage 0 (`docs/6`) and
build-plan Steps 1–2 (`docs/2`) are the same week. Skeleton + evidence store +
store, then a numbers-only report end to end.

> "Start with Step 2 — a trustworthy numbers-only report — before touching an LLM."
> — doc 2, closing line

The bar to clear, from doc 6 §04: *"you write typed, tested Python without
mentally translating from Java."*

---

## 1. Essential context — five ideas everything else hangs off

Read these five before you write a line. They are the whole design, and each one
is a decision you could get wrong in week 1 in a way that costs a rewrite later.

**① The data plane / reasoning plane split** (doc 1 §01, doc 2 §01)
Code owns numbers; an LLM only ever arranges numbers code already produced. Most
finance hallucination isn't creativity — it's the model recalling a plausible
P/E from training data instead of the real one. You remove that failure mode
structurally, not with prompting. Week 1 is *entirely* data plane, which is why
it needs no model and is already trustworthy on its own.

**② Mandatory provenance** (doc 1 §07)
Every figure carries `{source, as_of, fetched_at}`. No provenance ⇒ not eligible
for the report. In this codebase that is a type, not a discipline: `Datum` cannot
be constructed without a `Provenance`, so there is no way to get a bare float
into the store. `tests/test_seam.py::test_a_datum_cannot_exist_without_provenance`
is that guarantee made executable.

**③ The EvidenceStore is the one seam** (doc 2 C4, doc 3 S2)
One typed object every module writes into and the report reads from. It decouples
fetch from compute from render, and it is what makes the pipeline testable
offline — snapshot one evidence object, replay everything, no network. Get it
right and everything else is swappable around it. It is also the reason the whole
test suite runs in 0.4 seconds with no Postgres and no internet.

**④ Never render a blank section** (doc 5 §02)
A section is *fresh*, *stale-but-shown-with-an-age-badge*, or *explicit no-data*.
The state itself is honest information. This is why `coverage` is
`dict[str, SectionStatus]` and not `dict[str, bool]` — doc 5 §06 explicitly
supersedes doc 2 here, and the status has to carry `as_of` or the badge can't be
rendered. Look at the generated report: seven of nine sections are empty today
and every one of them says why.

**⑤ Absence must never become a number**
The most important line of code you write this week is a `return None`. yfinance
genuinely has no ROE for RELIANCE.NS. A `0.0` there reads as "no return on
equity" to any weighted sum downstream — a confident lie, produced without any
LLM involved. Doc 5 §05: absent inputs return `None` so freshness and coverage
stay in charge.

### Two supersessions to know about
The docs are in reading order = change order. Two later docs override doc 2, and
this repo follows the later ones:

| doc 2 said | now (and why) |
|---|---|
| SQLite (C3) | **Postgres from the first commit** — doc 3 §01 calls this the one genuinely painful reversal (query dialect, concurrency, migration all bite at once) |
| `coverage: dict[str, bool]` | **`dict[str, SectionStatus]`** with `as_of` — doc 5 §06 |

---

## 2. Topics to read — and what to deliberately skip

Calibrated to doc 6's depth map. The **exclusions matter as much as the list**:
doc 6's three Deep areas are prompt/context engineering, structured output, and
evaluation — and *none of them is week 1*. Reading them now is exactly the
"studying in the abstract" doc 6 warns against. They land in Stage 1–2, on the
week you build the agents that need them.

### Read this week

| Topic | Depth | Why now | Where it shows up |
|---|---|---|---|
| **Typing + pydantic** | **Deep** | Your Java contract instinct transfers directly. It's the backbone of every reliable LLM boundary later, and you get to learn it on data you can verify. | `evidence.py`, `config.py` |
| Python idioms (the Java delta) | Working | Comprehensions, EAFP, `None`-handling, functions-over-classes. Not a "learn Python" course — you can already program. | everywhere |
| pandas Series/rolling/ewm | Working | Enough to wrangle and compute. You are not becoming a data scientist. | `compute/technicals.py` |
| asyncio (`gather`, `to_thread`) | Working | Maps onto Vert.x/reactive — a familiar idea in new syntax. The one trap: `to_thread` is mandatory for sync libraries or `gather` runs in series. | `analyzer.build_evidence` |
| pytest + ruff | Working | `@fixture` is `@Before` + DI. `ruff` is checkstyle+formatter+import-sorter in one binary. | `tests/` |

Concretely, that's: the pydantic docs' *Concepts → Models / Fields / Validators*
pages; *10 minutes to pandas* plus the `rolling`/`ewm` API pages; the stdlib
`asyncio` **task** page (skip event-loop internals — you will never write one);
and, if you want one book, *Fluent Python* (Ramalho) chapters on data structures,
functions and typing. Skip the first third of any beginner Python course.

### Do NOT read this week

Transformer internals · training/backprop · fine-tuning · RAG, embeddings,
pgvector · prompt & context engineering · structured output & tool use ·
eval harnesses · agent frameworks (LangGraph/LangChain).

The last three are genuinely your highest-leverage skills — that is precisely why
they deserve the week you're building the thing that uses them, not this one.

### Two Java habits that will actively hurt you here

1. **Reaching for a class.** `compute/` is functions in modules. A class only
   when state demands it — none of these do.
2. **Writing a loop over an index.** Every stub in `technicals.py` is 1–4 lines
   of vectorised pandas. If you're writing `for i in range(len(...))`, that's the
   JVM instinct, and the vectorised form is both shorter and what the tests were
   written against.

---

## 3. What's already built vs. what you build

**Built and passing** (`pytest tests/test_seam.py` → 19 green):
`evidence.py` (the seam) · `instrument.py` (doc 4's `asset_class` +
`underlying_id` down-payment) · `db.py` (Postgres schema, the
`UNIQUE(instrument_id, trading_date)` cache) · `config.py` + `scoring.yaml` ·
`coverage.py` (freshness) · `sources/market.py` (yfinance adapter) ·
`report.py` · `analyzer.py` (`BaseAnalyzer` → `EquityAnalyzer`, dispatch) ·
`run.py`.

**Yours** — three files of pure functions, ~65 failing tests that fully specify
them:

| File | Functions | Spec |
|---|---|---|
| `compute/technicals.py` | `sma` `ema` `rsi` `macd` `bollinger` `atr` `week52_position` `volume_trend` | `tests/test_technicals.py` |
| `compute/ratios.py` | `is_usable` `extract` `median` | `tests/test_ratios.py` |
| `compute/peers.py` | `percentile_rank` `build_table` | `tests/test_peers.py` |

Every expected value in those tests is analytically exact or hand-derived in a
comment — none came from running an implementation, so nothing is circular. Where
a number pins a specific choice (Wilder smoothing vs a rolling mean; sample vs
population stddev) the comment shows both answers so a wrong choice fails loudly
instead of looking plausible.

**Suggested order** — `ratios.py` first (pure Python, no pandas, and it teaches
the `None` discipline that is the real lesson), then `peers.py`, then
`technicals.py` (the pandas one).

---

## 4. Running it

```bash
docker compose up -d                                  # Postgres on :5433
./venv/bin/python -m pip install "psycopg[binary]" matplotlib pyyaml pydantic-settings
./venv/bin/python -m stockscore.run RELIANCE.NS       # writes out/*.html
./venv/bin/pytest                                     # 19 pass, 65 stubs fail
./venv/bin/ruff check . --exclude venv                # lint
```

Those four deps are already installed in `./venv`. Nothing needs an editable
install — `python -m stockscore.run` from the project root finds the package on
its own. (`pip install -e ".[dev]"` also works now that `pyproject.toml` names
its packages explicitly, but it buys you nothing this week.)

Re-running the same ticker the same day is served from `analysis_run` and never
touches yfinance — the CLI says `(cached — pass --force to recompute)`. That one
UNIQUE constraint is your cache, your idempotency guard and your rate-limit
shield at once (doc 3 §04). Note a cache hit is deliberately *not* a
`degraded:` line; degradation means a dimension actually failed.

**Verified working end to end today:** 1,239 bars of 5-year adjusted history
persisted to `prices_eod`, all nine sections rendered with correct freshness
badges, 155 KB self-contained HTML with the price+volume chart embedded as
base64. Confidence reports 11% — correctly, because only consensus is populated
while the compute stubs are unimplemented. That number should climb as you fill
them in; it's a live progress bar for your week.

**PDF is optional on purpose.** WeasyPrint needs system libraries
(`brew install pango gdk-pixbuf libffi`); `report.save()` writes the PDF if the
import succeeds and silently doesn't if it doesn't. The HTML is self-contained
either way, so a missing brew formula never blocks a run.

---

## 5. Done when

- `./venv/bin/pytest` is fully green — all 84.
- `python -m stockscore.run RELIANCE.NS --force` prints no `degraded:` lines.
  (Use `--force`; without it you get today's cached run, which is a cache hit,
  not a degradation.)
- The report shows populated technicals, fundamentals and a peer table with
  percentile ranks, and confidence has climbed well above 11%.
- You can answer, for any number on that page: which function computed it, from
  which fetched input, as of what date.

**Then delete the scaffolding.** `analyzer._assemble` wraps each `compute/` call
in `except NotImplementedError` so the pipeline runs end to end while the stubs
are stubs. Once they're green those handlers have no legitimate job left, and
leaving them in means a genuine `NotImplementedError` later gets swallowed into a
degraded note instead of failing loudly. Removing them is the last commit of the
week.

That last one is the actual deliverable. Everything after week 1 — the LLM
agents, the rubric, the fact-check — is built on being able to answer it.
