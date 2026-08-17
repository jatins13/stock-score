"""Postgres access — doc 3 §01 (the one irreversible choice) and §04.

Two kinds of table, and the distinction matters:

* **Normalised**, for data you query ACROSS tickers: `instrument`, `prices_eod`.
* **Snapshot**, for replay: `analysis_run` holds the whole EvidenceStore as
  JSONB alongside the verdict. Resist shredding the evidence into columns —
  its shape will keep changing as agents land, and JSONB survives that.

`UNIQUE (instrument_id, trading_date)` on `analysis_run` does triple duty
(doc 3 §04): cache, idempotency guard, and rate-limit shield. That one
constraint is the C9 fetch-once cache.

Deliberately raw SQL, no ORM. The queries are few and the schema is the design
document — an ORM would hide exactly the parts worth reading.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Any

import psycopg
from psycopg.rows import dict_row

from stockscore.config import settings
from stockscore.evidence import NewsItem, PriceBar
from stockscore.instrument import AssetClass, Instrument

SCHEMA = """
CREATE TABLE IF NOT EXISTS instrument (
    id            bigserial PRIMARY KEY,
    symbol        text    NOT NULL,
    asset_class   text    NOT NULL,
    market        text    NOT NULL,
    currency      text    NOT NULL,
    underlying_id bigint  REFERENCES instrument(id),
    meta          jsonb   NOT NULL DEFAULT '{}',
    UNIQUE (symbol, market)
);

CREATE TABLE IF NOT EXISTS prices_eod (
    instrument_id bigint  NOT NULL REFERENCES instrument(id),
    date          date    NOT NULL,
    open          double precision,
    high          double precision,
    low           double precision,
    close         double precision,
    volume        double precision,
    source        text    NOT NULL,
    PRIMARY KEY (instrument_id, date)
);

-- The one table that COMPOUNDS (doc 2 §07 Step 3). A price series can be
-- backfilled five years at any time; a headline nobody stored on the day it
-- was published is gone. UNIQUE(url) is what makes the nightly cron safe to
-- run twice, or fifty times — same discipline as analysis_run's UNIQUE.
CREATE TABLE IF NOT EXISTS news_article (
    id           bigserial   PRIMARY KEY,
    url          text        NOT NULL UNIQUE,
    headline     text        NOT NULL,
    description  text,
    published_at timestamptz NOT NULL,
    source       text        NOT NULL,
    is_official  boolean     NOT NULL DEFAULT false,
    fetched_at   timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS news_article_published_idx
    ON news_article (published_at DESC);

-- Many-to-many on purpose: one article about the refining margin outlook is
-- genuinely news for RELIANCE and for BPCL, and storing it twice would make
-- the sentiment agent read it twice.
CREATE TABLE IF NOT EXISTS news_mention (
    article_id    bigint NOT NULL REFERENCES news_article(id) ON DELETE CASCADE,
    instrument_id bigint NOT NULL REFERENCES instrument(id),
    PRIMARY KEY (article_id, instrument_id)
);

-- Long and narrow (metric, value) rather than a column per holding class.
-- Ownership metrics are the ones most likely to grow — pledge percentage the
-- day a shareholding-pattern source lands, promoter/FII/DII splits after that —
-- and a new metric here is a new row, never a migration.
CREATE TABLE IF NOT EXISTS ownership_snapshot (
    instrument_id bigint      NOT NULL REFERENCES instrument(id),
    as_of         date        NOT NULL,
    metric        text        NOT NULL,
    value         real        NOT NULL,
    source        text        NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (instrument_id, as_of, metric)
);

CREATE TABLE IF NOT EXISTS analysis_run (
    id            bigserial PRIMARY KEY,
    instrument_id bigint      NOT NULL REFERENCES instrument(id),
    trading_date  date        NOT NULL,
    status        text        NOT NULL DEFAULT 'ok',
    verdict       jsonb,                 -- typed JSONB, not a score column (doc 4 §05)
    confidence    real,
    evidence      jsonb       NOT NULL,
    artifact_path text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (instrument_id, trading_date)
);
"""


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    """One short-lived connection per unit of work. A pool is a Redis-era
    problem (doc 3 §02), not a week-1 one.

    Python note: `with` is try-with-resources; psycopg commits on clean exit
    and rolls back on exception.
    """
    with psycopg.connect(settings().db_url, row_factory=dict_row) as conn:
        yield conn


def init_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)


# --------------------------------------------------------------------------
# instrument
# --------------------------------------------------------------------------


def upsert_instrument(inst: Instrument) -> int:
    """Idempotent by (symbol, market). Returns the id."""
    with connect() as conn:
        row = conn.execute(
            """
            INSERT INTO instrument (symbol, asset_class, market, currency, underlying_id, meta)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (symbol, market) DO UPDATE
               SET meta = instrument.meta || EXCLUDED.meta,
                   currency = EXCLUDED.currency
            RETURNING id
            """,
            (
                inst.symbol,
                str(inst.asset_class),
                inst.market,
                inst.currency,
                inst.underlying_id,
                json.dumps(inst.meta),
            ),
        ).fetchone()
    assert row is not None
    return row["id"]


def load_instrument(instrument_id: int) -> Instrument | None:
    """Needed by FnOAnalyzer to resolve `underlying_id` (doc 4 §04). Unused in
    week 1 — present because the self-reference is the point."""
    with connect() as conn:
        row = conn.execute("SELECT * FROM instrument WHERE id = %s", (instrument_id,)).fetchone()
    if row is None:
        return None
    return Instrument(
        id=row["id"],
        symbol=row["symbol"],
        asset_class=AssetClass(row["asset_class"]),
        market=row["market"],
        currency=row["currency"],
        underlying_id=row["underlying_id"],
        meta=row["meta"],
    )


# --------------------------------------------------------------------------
# prices_eod — the C9 fetch-once cache
# --------------------------------------------------------------------------


def upsert_bars(instrument_id: int, bars: list[PriceBar], source: str) -> int:
    """Append-or-replace. Re-running today's fetch overwrites today's bar and
    leaves five years of history untouched."""
    if not bars:
        return 0
    rows = [(instrument_id, b.date, b.open, b.high, b.low, b.close, b.volume, source) for b in bars]
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO prices_eod
                (instrument_id, date, open, high, low, close, volume, source)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (instrument_id, date) DO UPDATE
               SET open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low,
                   close = EXCLUDED.close, volume = EXCLUDED.volume,
                   source = EXCLUDED.source
            """,
            rows,
        )
    return len(rows)


def load_bars(instrument_id: int, since: date | None = None) -> list[PriceBar]:
    sql = "SELECT date, open, high, low, close, volume FROM prices_eod WHERE instrument_id = %s"
    params: list[Any] = [instrument_id]
    if since is not None:
        sql += " AND date >= %s"
        params.append(since)
    sql += " ORDER BY date"
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [PriceBar(**row) for row in rows]


def latest_bar_date(instrument_id: int) -> date | None:
    """Lets the fetcher decide between a full backfill and an incremental
    append — the difference between one API call and a rate-limit ban."""
    with connect() as conn:
        row = conn.execute(
            "SELECT max(date) AS d FROM prices_eod WHERE instrument_id = %s", (instrument_id,)
        ).fetchone()
    return row["d"] if row else None


# --------------------------------------------------------------------------
# news_article / news_mention — the compounding corpus
# --------------------------------------------------------------------------

#: Insert-or-find in one round trip, and report which of the two happened.
#:
#: `ON CONFLICT DO NOTHING` returns no row when the url is already stored, so
#: the CTE alone cannot give us the id we need for the mention. The UNION ALL
#: arm looks it up, guarded by `NOT EXISTS (SELECT 1 FROM ins)` so it only runs
#: on the conflict path. `inserted` is what lets the cron print an honest
#: "3 new, 17 already stored" instead of a meaningless total.
_UPSERT_ARTICLE = """
WITH ins AS (
    INSERT INTO news_article (url, headline, description, published_at, source, is_official)
    VALUES (%(url)s, %(headline)s, %(description)s, %(published_at)s, %(source)s, %(is_official)s)
    ON CONFLICT (url) DO NOTHING
    RETURNING id
)
SELECT id, true AS inserted FROM ins
UNION ALL
SELECT id, false AS inserted FROM news_article
 WHERE url = %(url)s AND NOT EXISTS (SELECT 1 FROM ins)
"""


def upsert_news(instrument_id: int, items: list[NewsItem]) -> tuple[int, int]:
    """Append articles and link them to one instrument. Returns (new, seen).

    Idempotent by `UNIQUE (url)`: running the cron twice in one day inserts the
    first batch and zero the second. The mention link is upserted separately
    because an article already stored under another ticker still needs linking
    to this one.
    """
    if not items:
        return 0, 0
    new = seen = 0
    with connect() as conn:
        for item in items:
            row = conn.execute(
                _UPSERT_ARTICLE,
                {
                    "url": item.url,
                    "headline": item.headline,
                    "description": item.description,
                    "published_at": item.published_at,
                    "source": item.source,
                    "is_official": item.is_official,
                },
            ).fetchone()
            if row is None:  # cannot happen; a NULL here would corrupt the link
                continue
            if row["inserted"]:
                new += 1
            else:
                seen += 1
            conn.execute(
                """
                INSERT INTO news_mention (article_id, instrument_id)
                VALUES (%s, %s) ON CONFLICT DO NOTHING
                """,
                (row["id"], instrument_id),
            )
    return new, seen


def load_news(instrument_id: int, *, days: int = 30, limit: int = 40) -> list[NewsItem]:
    """The read path: this instrument's articles inside a window, newest first.

    "A SQL WHERE already scopes news per ticker+window" (doc 2 §08) — this is
    that sentence, and it is why v1 needs no vector store.
    """
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT a.headline, a.url, a.description, a.published_at, a.source, a.is_official
              FROM news_article a
              JOIN news_mention m ON m.article_id = a.id
             WHERE m.instrument_id = %s
               AND a.published_at >= now() - make_interval(days => %s)
             ORDER BY a.published_at DESC
             LIMIT %s
            """,
            (instrument_id, days, limit),
        ).fetchall()
    return [
        NewsItem(
            headline=row["headline"],
            url=row["url"],
            description=row["description"],
            published_at=row["published_at"],
            source=row["source"],
            is_official=row["is_official"],
        )
        for row in rows
    ]


# --------------------------------------------------------------------------
# analysis_run — snapshot, cache, idempotency
# --------------------------------------------------------------------------


def find_run(instrument_id: int, trading_date: date) -> dict[str, Any] | None:
    """The cache read. A fresh run for today? Serve it, don't recompute."""
    with connect() as conn:
        return conn.execute(
            "SELECT * FROM analysis_run WHERE instrument_id = %s AND trading_date = %s",
            (instrument_id, trading_date),
        ).fetchone()


# --------------------------------------------------------------------------
# ownership_snapshot — the history that makes a delta possible
# --------------------------------------------------------------------------


def upsert_ownership(
    instrument_id: int, as_of: date, values: dict[str, float], source: str
) -> int:
    """Record today's holding percentages. Idempotent per (instrument, day,
    metric), so re-running a symbol does not fork its history."""
    if not values:
        return 0
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO ownership_snapshot (instrument_id, as_of, metric, value, source)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (instrument_id, as_of, metric) DO UPDATE
               SET value = EXCLUDED.value, source = EXCLUDED.source
            """,
            [(instrument_id, as_of, metric, value, source) for metric, value in values.items()],
        )
    return len(values)


def previous_ownership(
    instrument_id: int, before: date, *, min_gap_days: int = 25
) -> tuple[date, dict[str, float]] | None:
    """The most recent snapshot at least `min_gap_days` older than `before`.

    The gap is the point. Shareholding moves on a quarterly filing cadence, so
    the difference between today and yesterday is provider noise, not a flow —
    and a red-flag layer that fires on noise is worse than one that never fires.
    A month is the shortest window over which a real change is legible.

    Returns None until such a snapshot exists, which on a fresh install means
    the first month of runs shows levels and no deltas. That is the correct
    output, not a gap to paper over.
    """
    cutoff = before - timedelta(days=min_gap_days)
    with connect() as conn:
        row = conn.execute(
            "SELECT max(as_of) AS as_of FROM ownership_snapshot "
            "WHERE instrument_id = %s AND as_of <= %s",
            (instrument_id, cutoff),
        ).fetchone()
        if row is None or row["as_of"] is None:
            return None
        as_of = row["as_of"]
        rows = conn.execute(
            "SELECT metric, value FROM ownership_snapshot "
            "WHERE instrument_id = %s AND as_of = %s",
            (instrument_id, as_of),
        ).fetchall()
    return as_of, {r["metric"]: float(r["value"]) for r in rows}


# --------------------------------------------------------------------------
# analysis_run — reads for the web index
# --------------------------------------------------------------------------


def recent_runs(limit: int = 25) -> list[dict[str, Any]]:
    """Newest runs across every instrument, for the web index.

    Selects columns rather than `*` on purpose: `evidence` is the whole store as
    JSONB and a list page has no use for it — pulling twenty of those over the
    wire to render twenty table rows would be the one query in this file worth
    being ashamed of.
    """
    with connect() as conn:
        return conn.execute(
            """
            SELECT i.symbol, i.market, i.meta ->> 'longName' AS name,
                   r.trading_date, r.confidence, r.status,
                   r.verdict -> 'score' ->> 'band' AS band
              FROM analysis_run r
              JOIN instrument i ON i.id = r.instrument_id
             ORDER BY r.created_at DESC
             LIMIT %s
            """,
            (limit,),
        ).fetchall()


def known_symbols() -> list[str]:
    """Every instrument ever analysed. The web form's autocomplete, which is why
    it returns bare symbols and not `Instrument`s."""
    with connect() as conn:
        rows = conn.execute("SELECT symbol FROM instrument ORDER BY symbol").fetchall()
    return [row["symbol"] for row in rows]


def save_run(
    instrument_id: int,
    trading_date: date,
    evidence_json: str,
    *,
    confidence: float | None = None,
    verdict: dict[str, Any] | None = None,
    artifact_path: str | None = None,
    status: str = "ok",
) -> int:
    with connect() as conn:
        row = conn.execute(
            """
            INSERT INTO analysis_run (instrument_id, trading_date, status, verdict,
                                      confidence, evidence, artifact_path)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (instrument_id, trading_date) DO UPDATE
               SET status = EXCLUDED.status, verdict = EXCLUDED.verdict,
                   confidence = EXCLUDED.confidence, evidence = EXCLUDED.evidence,
                   artifact_path = EXCLUDED.artifact_path, created_at = now()
            RETURNING id
            """,
            (
                instrument_id,
                trading_date,
                status,
                json.dumps(verdict) if verdict is not None else None,
                confidence,
                evidence_json,
                artifact_path,
            ),
        ).fetchone()
    assert row is not None
    return row["id"]
