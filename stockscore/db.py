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
from datetime import date
from typing import Any

import psycopg
from psycopg.rows import dict_row

from stockscore.config import settings
from stockscore.evidence import PriceBar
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
# analysis_run — snapshot, cache, idempotency
# --------------------------------------------------------------------------


def find_run(instrument_id: int, trading_date: date) -> dict[str, Any] | None:
    """The cache read. A fresh run for today? Serve it, don't recompute."""
    with connect() as conn:
        return conn.execute(
            "SELECT * FROM analysis_run WHERE instrument_id = %s AND trading_date = %s",
            (instrument_id, trading_date),
        ).fetchone()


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
